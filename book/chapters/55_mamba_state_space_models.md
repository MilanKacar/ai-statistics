# Chapter 55: Mamba and Selective State Space Models Explained

## ELI5 (the one-minute version)

Imagine you are listening to a very long story, but you are only allowed to keep one small notebook. Every time the storyteller says a new sentence, you may rewrite your notes. You cannot go back and re-read the story.

A **simple note-taker** follows a fixed rule: "every minute, cross out a fixed fraction of my old notes and add a fixed amount of the new sentence." The rule never changes. So if the storyteller says something important and then talks for twenty minutes about the weather, the important note has faded away by the end, because the rule treated the weather just like the important part.

A **smart note-taker** looks at each sentence first. "Important name! Write it down in ink and protect it." "Weather chatter? Ignore it, leave my notes alone." The rule now depends on what was said. The notebook stays the same small size, yet the right things survive.

Mamba is the smart note-taker. Attention (the Transformer way) is a person who keeps the whole story on the desk and rereads it for every new word: very accurate, but the desk grows and the rereading takes longer and longer. Mamba keeps a small notebook that is updated in one pass, so the cost grows in a straight line with the length of the story.

**What problem did the authors have?** Cheaper-than-attention models existed, but their note-taking rule was fixed, so they could not decide *by content* what to remember or ignore - and that is exactly what language needs.

## Where the analogy breaks

The notebook picture is right that the model has a bounded memory and must decide what to keep. It hides three things. First, the "notebook" is not text: it is a vector of $N$ numbers per channel, updated by multiplication and addition, so "ink" and "crossing out" are really multiplying by numbers between 0 and 1. Second, a real Mamba layer runs many such notebooks side by side (one per channel of the expanded width), each with its own decay speed. Third, the notebook rule is learned, not read from a rulebook: nobody tells the model which words are chatter. The smart note-taker is only as smart as the training made it.

## What you need first

- **Matrices, diagonal matrices and the exponential of a number** (Chapter 19, linear algebra): $\exp(\Delta A)$ for diagonal $A$ is just $e^{\Delta a_i}$ entry by entry.
- **Recurrences and hidden states** (Chapter 36, time series and sequence models): $h_t$ depends on $h_{t-1}$, the same shape as an autoregressive or hidden-state model.
- **Attention and its quadratic cost** (Chapter 29): the baseline Mamba is trying to avoid.
- **Gates, activation functions and backprop in networks** (Chapter 25): sigmoid, SiLU and the gated update $h_t=(1-g)h_{t-1}+gx_t$ all appear.
- **Why memory traffic dominates GPU speed** (Chapter 54): the selective scan reuses the same fused-kernel and recomputation ideas.

## The backstory

Chapter 54 showed how to make attention run faster without changing its maths. Attention still stores every token (the "KV cache") and still does quadratic work to train. Mamba (arXiv 2312.00752) [1] comes at it from the other side. In the paper's words, a fundamental problem of sequence modelling is **compressing context into a smaller state**: "attention is both effective and inefficient because it explicitly does not compress context at all", whereas "recurrent models are efficient because they have a finite state, implying constant-time inference and linear-time training" [1], but they are only as good as how well that state has compressed the past.

Many sub-quadratic architectures existed (linear attention, gated convolutions, recurrent models and structured state space models), but the paper says they "have not performed as well as attention on important modalities such as language" [1]. The authors identify the reason as an inability to do **content-based reasoning** [1].

The line of work that Mamba builds on is **S4**, "Efficiently Modeling Long Sequences with Structured State Spaces" (arXiv 2111.00396) [2]. Its abstract describes starting from the classical state space model, noting that a prior approach was too expensive to use in general, and proposing a new parameterisation of $A$ (a low-rank correction that lets it be diagonalised stably, reducing computation to a Cauchy kernel). It reports 91% on sequential CIFAR-10, and solving the Path-X task of length 16k that all prior work failed on. S4 and its descendants are all **time-invariant** (the same rule at every step), which is what allowed their efficient convolution trick. Mamba keeps the SSM but gives up time-invariance, and then needs a new way to compute it fast.

## The core idea in plain words

An SSM is a tiny dynamical system with a hidden state $h$ (the notebook). Three pictures of the same thing:

```
continuous time:   input x(t) --> [ h'(t) = A h(t) + B x(t) ] --> y(t) = C h(t)

discretise (step size Delta):    h_t = Abar h_{t-1} + Bbar x_t ,   y_t = C h_t       (recurrence)

unroll it:                       y = x * K ,  K = (C Bbar, C Abar Bbar, C Abar^2 Bbar, ...)   (convolution)
```

- The **recurrence** reads one token at a time with a fixed-size state: cheap to generate with.
- The **convolution** sees the whole input at once, and can be done for all positions in parallel (good for training). It works only because the rule $(\bar A,\bar B,C)$ never changes.
- **Selection** makes $\Delta$, $B$ and $C$ depend on the current token. The notebook rule now changes with content, which kills the convolution form (the kernel would no longer be fixed). The authors restore speed with a hardware-aware **parallel scan**, keeping the large expanded state in fast on-chip memory (the same SRAM idea as Chapter 54).

## The architecture, as two diagrams

The first diagram is the whole Mamba block: how a token tensor enters, splits into two branches, passes through the selective SSM, and leaves. The second shows what happens inside the SSM over time. Click any block for shapes, formulas and a numeric example.

{{diagram:55_mamba_block|One Mamba block: normalise, expand into two branches, causal conv + SiLU + selective SSM on one, SiLU gate on the other, multiply, project back, add the residual.}}

### Walking through the block diagram, layer by layer

1. **Block input $(B,L,D)$.** A batch of $B$ sequences of $L$ token vectors of width $D$. It goes two ways: through the block, and along the dashed path to the residual add.
2. **Normalisation.** Rescales each token vector so the numbers stay in a sane range; the paper says the blocks are stacked with standard normalisation and residual connections.
3. **Expanding projection.** Two linear maps widen $D$ to $ED$ (the paper fixes $E=2$) and produce the main-branch input $x$ and the gate-branch input $z$. These two projections hold $2ED^2$ parameters, most of the block's $3ED^2$.
4. **Causal conv1d (main branch).** A short convolution looking only at current and earlier tokens, for each channel. I could not check its exact width in the paper's Figure 3 (image only), so treat details as unverified; the paper notes that H3, the block it builds on, uses a local convolution before the SSM [1].
5. **SiLU.** A smooth non-linearity, $\mathrm{SiLU}(u)=u\sigma(u)$.
6. **Selection.** Linear layers read $x_t$ and produce $\Delta_t$, $B_t$, $C_t$. This is the new idea of the paper. A dashed side path also passes $x$ itself, unchanged, to the scan.
7. **Selective scan.** Runs $h_t=\bar A_th_{t-1}+\bar B_tx_t$, $y_t=C_th_t$ over the sequence. The expanded state of size $N$ per channel is only formed in fast on-chip memory.
8. **Gate branch.** The $z$ branch goes through SiLU.
9. **Product.** The SSM output is multiplied elementwise by the gate, channel by channel: the gate can silence a whole channel for a token.
10. **Output projection.** Maps $ED$ back to $D$ ($ED^2$ parameters).
11. **Residual add.** The output is added to the block input.
12. **Next block.** The same block is repeated (the paper's model has no separate MLP or attention block).

**How the pieces fit together.** Follow the token "cat" through one block. After the norm it becomes a wider vector (twice the width). One copy goes down the left branch, gets a bit of local context from the convolution and SiLU, and meets the selection layers, which look at it and decide: "this token matters, $\Delta$ large" or "chatter, $\Delta$ tiny". The scan folds this token, scaled by that decision, into a fixed-size memory $h$ and reads back an output that depends on everything the memory kept. The other copy produces a gate that decides per channel how much of that output is allowed through. After projection back to width $D$ the result is added to what came in, so the block only has to learn a correction.

{{diagram:55_ssm_unrolled|The SSM recurrence unrolled over three steps: selection (purple) sets the parameters per token; the state h_t is carried forward; the parallel scan computes all steps without a sequential loop.}}

### Walking through the unrolled diagram, layer by layer

1. **Selection.** Per token, small projections produce $\Delta_t,B_t,C_t$ (dashed line on the right: $C_t$ is used at every readout).
2. **Discretisation.** $\bar A_t=\exp(\Delta_tA)$ and $\bar B_t$ for that token. With $A=-1$: $\Delta=0.1$ gives $\bar A=0.9048$ (half-life 6.9 steps), $\Delta=6$ gives $\bar A=0.0025$.
3. **Initial state $h_0=0$.**
4. **Step 1.** $h_1=\bar A_1h_0+\bar B_1x_1$ and $y_1=C_1h_1$.
5. **Step 2.** The state from step 1 is shrunk by $\bar A_2$ and the new token is written in.
6. **Step 3.** Same again; the chain continues for all $L$ tokens.
7. **Parallel scan.** Rather than running steps 1..L one after another, step maps are composed in a tree, in about $\log_2L$ rounds.
8. **Outputs.** $y_1\dots y_L$ go on to the gate and the output projection.


## The math, simplified

### The continuous system

Paper version (Mamba's Eq. 1 [1]; S4's abstract [2] writes the same system with $x,u$ in place of $h,x$ and an extra skip term $Du$):

$$\begin{aligned}
h'(t) &= \mathbf{A}\,h(t) + \mathbf{B}\,x(t), \\
y(t) &= \mathbf{C}\,h(t).
\end{aligned}$$

**Reading it like a sentence:**

- $x(t)$ is the input signal, a single number at each time; $y(t)$ the output; $h(t)\in\mathbb{R}^N$ the hidden state (the notebook), where $N$ is the state size.
- $h'(t)$ is the rate of change of the state: the notebook changes because of its own current contents ($\mathbf{A}h$) plus new input ($\mathbf{B}x$).
- $\mathbf{A}$ controls how the old contents evolve (with negative entries, they decay). $\mathbf{B}$ controls how input enters. $\mathbf{C}$ controls how the state is read out. Set $\mathbf{B}=0$ and the system ignores input; set $\mathbf{C}=0$ and it outputs nothing.
- In the paper [1] the model is applied independently to each of the $D$ channels of the input, with a diagonal $\mathbf{A}$ so that it is represented by $N$ numbers per channel.

**In numbers.** Toy: $A=-1$, $B=1$, $C=1$, and a constant input $x=1$ starting from $h=0$. The equation $h'=-h+1$ has the solution $h(t)=1-e^{-t}$, so $h(1)=0.632$ and $h$ creeps towards 1 (the state fills up and then saturates). Real structure (paper [1]): $A$ is diagonal, so each channel needs only $N$ numbers for $A$, and the paper says the effective state expansion is "$N$ ($\approx10$-$100$)" per channel with no efficiency penalty in the time-invariant case.

### Discretisation (zero-order hold)

Computers see tokens, not continuous time. The paper's Eq. 4 [1] turns $(\Delta,\mathbf{A},\mathbf{B})$ into $(\bar{\mathbf{A}},\bar{\mathbf{B}})$:

$$\begin{aligned}
\bar{\mathbf{A}} &= \exp(\Delta\mathbf{A}), \\
\bar{\mathbf{B}} &= (\Delta\mathbf{A})^{-1}\big(\exp(\Delta\mathbf{A})-\mathbf{I}\big)\cdot\Delta\mathbf{B}.
\end{aligned}$$

Where this comes from (my own short derivation, not copied from the paper): hold the input constant, $x(s)=x_t$, for a time $\Delta$. Solving $h'=Ah+Bx_t$ over that interval gives $h(\Delta)=e^{\Delta A}h(0)+A^{-1}(e^{\Delta A}-I)B\,x_t$, which is the formula above, since $(\Delta A)^{-1}(\cdot)\,\Delta B=A^{-1}(\cdot)B$.

**Reading it like a sentence:**

- $\Delta$ is the **step size**: how long the system "lives" on each token. Large $\Delta$ means the token gets a long time to act on the state; small $\Delta$ means a fleeting glance.
- $\bar{\mathbf{A}}=e^{\Delta A}$ is the **forgetting factor** per step. With $A<0$ and small $\Delta$ it is close to 1 (remember everything); with large $\Delta$ it is close to 0 (reset).
- $\bar{\mathbf{B}}$ is how much of the new token is written in. In the scalar case $N=1$, $A=-1$, $B=1$ it equals $1-e^{-\Delta}=1-\bar A$: the amount forgotten is exactly the amount written. This detail is the key to the gating connection below.
- Take away the $\mathbf{I}$ or the inverse and the discrete system would no longer match the continuous one; the paper notes other discretisation rules exist and that mechanically this is just "the first step of the computation graph".

**In numbers.** Scalar $A=-1$, $B=1$. Step $\Delta=0.5$: $\bar A=e^{-0.5}=0.6065$ and $\bar B=1-e^{-0.5}=0.3935$. Step $\Delta=0.01$: $\bar A=0.99005$, so after 100 steps the weight is $0.99005^{100}=0.3679=e^{-1}$: a slow step size remembers for about 100 steps. Step $\Delta=6$: $\bar A=0.0025$, so the old state is nearly erased in one step. The half-life of a stored note is $\ln2/\Delta$ steps: 69.3 steps at $\Delta=0.01$, 6.9 at $0.1$, 1.4 at $0.5$, 0.12 at $6$. Plain meaning: $\Delta$ is a dial from "long memory" to "forget now".

The resulting recurrence (Eq. 2) and kernel (Eq. 3):

$$\begin{aligned}
h_t &= \bar{\mathbf{A}}\,h_{t-1} + \bar{\mathbf{B}}\,x_t, \\
y_t &= \mathbf{C}\,h_t, \\
\bar{\mathbf{K}} &= \big(\mathbf{C}\bar{\mathbf{B}},\ \mathbf{C}\bar{\mathbf{A}}\bar{\mathbf{B}},\ \dots,\ \mathbf{C}\bar{\mathbf{A}}^{k}\bar{\mathbf{B}},\ \dots\big), \\
y &= x \ast \bar{\mathbf{K}}.
\end{aligned}$$

**Reading it like a sentence:**

- Recurrence: the new state is the old state, shrunk by $\bar A$, plus the new token written in via $\bar B$. Only $h$ is carried, a fixed-size summary no matter how long the sequence.
- Unroll the recurrence: $y_t=\sum_{k\ge0}\mathbf{C}\bar{\mathbf{A}}^k\bar{\mathbf{B}}\,x_{t-k}$. The coefficient of the token $k$ steps in the past is $K_k=\mathbf{C}\bar{\mathbf{A}}^k\bar{\mathbf{B}}$, which depends only on the *lag* $k$, not on what was said. That is exactly a convolution with kernel $\bar{\mathbf K}$.
- This equivalence needs **linear time invariance (LTI)**: $(\Delta,A,B,C)$ the same at every step. Commonly, as the paper puts it, convolution mode is used for parallelisable training and recurrent mode for efficient autoregressive inference.

**In numbers.** The hand example below uses $\bar A=\mathrm{diag}(0.6065,0.3679)$, $\bar B=(0.3935,0.3161)$, inputs $(1,0,2)$ and produces $y=(0.7095,0.3549,1.6066)$ by either route. Scalar version: $\bar A=0.5$, $\bar B=1$, $C=1$ gives kernel $(1,0.5,0.25,\dots)$ - a token 3 steps back counts $0.125$ of a fresh one.

### Costs: recurrence vs attention vs convolution

- **Attention**: scores between all pairs, $O(L^2)$ time during training, and $O(L)$ memory for the KV cache at inference (each new token looks at all stored ones).
- **SSM recurrence**: one fixed-size update per token. The paper counts $O(BLDN)$ FLOPs for the naive recurrence [1] ($B$ batch, $L$ length, $D$ channels, $N$ state size), linear in $L$; inference needs only the current state.
- **SSM convolution** (LTI case): $O(BLD\log L)$ FLOPs via the FFT, and it avoids materialising the state of shape $(B,L,D,N)$, which is a factor $N$ larger than the input.
- The paper observes [1] that for long sequences and modest $N$ the recurrent mode can use *fewer* FLOPs than the convolution, though it has the sequential-dependency and memory problems discussed below.

**In numbers (real-scale, our illustrative sizes).** Take $L=100{,}000$ tokens, width $D=2048$, expansion $E=2$ (paper) so $ED=4096$ channels, state $N=16$. Attention's KV cache for one layer (keys and values, $D=2048$, 16-bit) is $100{,}000\cdot2\cdot2048\cdot2$ bytes $=781$ MiB and grows with every new token. The SSM state is $ED\cdot N\cdot2=4096\cdot16\cdot2=128$ KiB and stays that size: 6,250 times smaller at this length. Training-time scores: $L^2=10^{10}$ per channel versus $L\cdot N=1.6\cdot10^6$ for the recurrence. And if the expanded state were written to HBM it would hold $L\cdot ED\cdot N=6.55\cdot10^9$ numbers (12.2 GiB in 16-bit), 16 times the size of the input - the reason the paper keeps it in SRAM.

### What "selective" means

Paper's Algorithm 2 (S6) changes three things from Algorithm 1 (S4) [1]:

$$\begin{aligned}
\mathbf{B}_t &= s_B(x_t) = \mathsf{Linear}_N(x_t), \\
\mathbf{C}_t &= s_C(x_t) = \mathsf{Linear}_N(x_t), \\
\Delta_t &= \tau_\Delta\big(\text{Parameter} + s_\Delta(x_t)\big), \quad s_\Delta(x)=\mathsf{Broadcast}_D(\mathsf{Linear}_1(x)),\ \ \tau_\Delta=\mathsf{softplus}.
\end{aligned}$$

(The matrix $\mathbf{A}$ stays a plain parameter; the paper explains it acts only through $\bar A=\exp(\Delta A)$, so making $\Delta$ selective is enough.)

**Reading it like a sentence:**

- Each of $\mathbf{B},\mathbf{C},\Delta$ is now computed *from the current token* by a small linear layer. They gain a length dimension $L$: the model has gone from time-invariant to **time-varying**.
- $\Delta_t$ is the gate on forgetting and writing. The paper [1]: large $\Delta$ resets the state and focuses on the current input; small $\Delta$ keeps the state and ignores the current input.
- $\mathbf{B}_t$ decides whether the token is let into the state; $\mathbf{C}_t$ decides whether the state is let into the output.
- Softplus keeps $\Delta>0$. Making all three constant again gives back S4.

**In numbers.** One channel, three tokens whose projections give $\Delta=0.0025$ (chatter), $6.0$ (important), $0.0025$ (chatter), and $A=-1$. Then $\bar A=(0.9975,\,0.0025,\,0.9975)$ and $g=1-\bar A=(0.0025,\,0.9975,\,0.0025)$: the first token barely enters the state, the second overwrites almost everything, the third barely disturbs what the second left. $B_t$ and $C_t$ do the same for "let this in" and "let this out", per state dimension.

**The link to RNN gates (the paper's Theorem 1 [1]).** When $N=1$, $A=-1$, $B=1$, $s_\Delta=\mathsf{Linear}(x)$, $\tau_\Delta=\mathsf{softplus}$:

$$\begin{aligned}
g_t &= \sigma\big(\mathsf{Linear}(x_t)\big), \\
h_t &= (1-g_t)\,h_{t-1} + g_t\,x_t .
\end{aligned}$$

**Reading it like a sentence:**

- This is the classical gated recurrent update: keep a fraction $1-g_t$ of the old state and write a fraction $g_t$ of the new input.
- Why: $\bar A=e^{-\Delta}=e^{-\mathrm{softplus}(z)}=1-\sigma(z)$, and $\bar B=1-\bar A=\sigma(z)$. The script verifies this identity numerically.
- If $g_t\to0$ the token is ignored (filtering noise tokens); if $g_t\to1$ the state is reset to the current token (the paper's "boundary resetting").
- Remove the dependence on $x_t$ and $g$ is a constant: a fixed leaky average that cannot tell tokens apart.

**In numbers.** $\mathsf{Linear}(x_t)=-3,0,3$ gives $g=\sigma=0.0474,\ 0.5,\ 0.9526$. Plain meaning: from "keep 95% of what I had" to "keep 5%". In the script's toy ($\Delta=6.0025$ for a flagged token, $0.00248$ otherwise) a flagged 5 followed by 100 noise tokens of value 1 is still $4.11$ in the state, while a fixed gate $g=0.5$ is back to 1.0000 after 40.

### Why selectivity breaks the convolution, and how the scan rescues it

With a time-varying rule, unrolling gives $h_t=\sum_{s\le t}\Big(\prod_{k=s+1}^{t}\bar A_k\Big)\bar B_s x_s$. The weight on $x_s$ is now a product of factors from the tokens *in between*, so it depends on content, not just on the lag $t-s$. There is no single kernel $\bar K$, so the convolution form (and its FFT shortcut) disappears: the paper says the model "loses the equivalence to convolutions" [1] and is computed only as a recurrence (scan).

Two difficulties follow, as the paper states them: the recurrence is sequential, and materialising the state of shape $(B,L,D,N)$ costs a lot of memory traffic. The paper's answer uses three classical techniques - **kernel fusion, parallel scan and recomputation**:

- *Kernel fusion (the Chapter 54 idea).* Load $(\Delta,A,B,C)$ from slow HBM to fast SRAM, discretise and run the recurrence in SRAM, and write only the output of size $(B,L,D)$ back.
- *Parallel scan.* The paper says the recurrence can be parallelised with a work-efficient parallel scan (citing Blelloch, 1990; Martin and Cundy, 2018; Smith et al., 2023) [1]. Why this is possible (my own illustration, not the paper's derivation): the update $h\mapsto a_t h+b_t$ is a linear map, and composing two such maps gives another of the same form:

$$(a_2,b_2)\circ(a_1,b_1) = (a_2a_1,\ a_2b_1+b_2).$$

Composition is associative, so the prefix compositions for all $t$ can be computed in a tree with $O(\log L)$ parallel rounds instead of $L$ sequential steps. The script checks this against the sequential loop.
- *Recomputation (the Chapter 54 idea again).* Do not store the intermediate states for backpropagation; recompute them in the backward pass. The paper says the fused layer then has the same memory requirements as an optimised Transformer with FlashAttention [1, 3].

**In numbers (the scan).** Composing $(0.5,1)$ then $(0.8,2)$ gives $(0.4,2.8)$: check with $h=1$: $0.5\cdot1+1=1.5$, then $0.8\cdot1.5+2=3.2$; and $0.4\cdot1+2.8=3.2$. Real scale: $L=100{,}000$ steps would take 100,000 sequential updates, but a balanced tree needs $\lceil\log_2100000\rceil=17$ rounds (each round doing parallel work). The paper reports its scan implementation is up to 3 times faster than previous methods on A100 GPUs (paper-reported [1]).

## Derive it step by step

### (a) Where zero-order hold comes from

Hold the input constant at $x_t$ for a duration $\Delta$ and solve $h'(s)=Ah(s)+Bx_t$ for $0\le s\le\Delta$.

1. Multiply both sides by $e^{-As}$: $e^{-As}h'(s)-e^{-As}Ah(s)=e^{-As}Bx_t$.
2. The left side is the derivative of a product: $\frac{d}{ds}\big(e^{-As}h(s)\big)=e^{-As}Bx_t$.
3. Integrate from 0 to $\Delta$: $e^{-A\Delta}h(\Delta)-h(0)=\Big(\int_0^\Delta e^{-As}ds\Big)Bx_t$.
4. The integral is $A^{-1}(I-e^{-A\Delta})$, so $e^{-A\Delta}h(\Delta)=h(0)+A^{-1}(I-e^{-A\Delta})Bx_t$.
5. Multiply by $e^{A\Delta}$: $h(\Delta)=e^{A\Delta}h(0)+A^{-1}\big(e^{A\Delta}-I\big)Bx_t$.
6. Compare with the paper: $\bar A=e^{\Delta A}$ and $\bar B=(\Delta A)^{-1}(e^{\Delta A}-I)\Delta B=A^{-1}(e^{\Delta A}-I)B$. Same thing.

Numbers: $A=-2$, $B=1$, $\Delta=0.5$: $\bar A=e^{-1}=0.3679$, $\bar B=(-0.5)(-0.6321)=0.3161$ (the script checks the general case against an ODE solver).

### (b) Why softplus makes $\Delta$ a gate (Theorem 1's identity)

With $A=-1$, $B=1$: $\bar A=e^{-\Delta}$ and $\bar B=(-\Delta)^{-1}(e^{-\Delta}-1)\Delta=1-e^{-\Delta}$. Put $\Delta=\mathrm{softplus}(z)=\ln(1+e^z)$.

1. $\bar A=e^{-\ln(1+e^z)}=\dfrac{1}{1+e^z}$.
2. $\dfrac{1}{1+e^z}=1-\dfrac{e^z}{1+e^z}=1-\sigma(z)$.
3. So $\bar B=1-\bar A=\sigma(z)=g$, and $h_t=(1-g)h_{t-1}+gx_t$.

Numbers: $z=0$: $\bar A=1/2=0.5=1-\sigma(0)$. $z=3$: $1/(1+e^3)=0.0474=1-0.9526$.

**Try to reconstruct it yourself.** Unroll a time-varying scalar recurrence $h_t=a_th_{t-1}+b_tx_t$ from $h_0=0$ for three steps. (a) Write $h_3$ in terms of $x_1,x_2,x_3$. (b) What is the weight of $x_1$? (c) With $a_2=0.5$, $a_3=0.8$, $b_1=0.4$, what number is it, and why is this not a function of the lag $3-1=2$ alone?

<details><summary>Show solution</summary>

(a) $h_1=b_1x_1$; $h_2=a_2b_1x_1+b_2x_2$; $h_3=a_3a_2b_1x_1+a_3b_2x_2+b_3x_3$. (b) $a_3a_2b_1$. (c) $0.8\cdot0.5\cdot0.4=0.16$. If $a_2$ were a different value, the weight changes while the lag stays 2, so there is no single kernel indexed by lag.

</details>

## A tiny worked example by hand

Time-invariant SSM with $N=2$, diagonal $A=\mathrm{diag}(-1,-2)$, $B=(1,1)^\top$, $C=(1,1)$, step $\Delta=0.5$. Discretise:

$$\bar A=\mathrm{diag}(e^{-0.5},e^{-1})=\mathrm{diag}(0.606531,\,0.367879),\qquad \bar B=\Big(\tfrac{e^{-0.5}-1}{-1},\ \tfrac{e^{-1}-1}{-2}\Big)=(0.393469,\ 0.316060).$$

(The script confirms this by integrating the differential equation numerically with a held-constant input.) Inputs $x=(1,0,2)$, state starts at 0:

| step | state $h_t=\bar A h_{t-1}+\bar B x_t$ | output $y_t=C h_t$ |
|---|---|---|
| 1 | $(0.393469,\ 0.316060)$ | $0.709530$ |
| 2 | $(0.238651,\ 0.116272)$ | $0.354923$ |
| 3 | $(0.931688,\ 0.674895)$ | $1.606583$ |

**Convolution view.** Kernel $K_k=C\bar A^k\bar B$: $K_0=0.709530$, $K_1=0.354923$, $K_2=0.187523$. Then $y_3=K_0x_3+K_1x_2+K_2x_1=0.709530\cdot2+0.354923\cdot0+0.187523\cdot1=1.606583$, identical to the recurrence. 

**Selective toy.** Scalar state ($N=1$, $A=-1$, $B=1$), $\Delta_t=\mathrm{softplus}(12\cdot\text{flag}_t-6)$. A "flagged" token has $\Delta=6.0025$, giving write-fraction $g=0.9975$; an unflagged token has $\Delta=0.00248$, giving $g=0.00247$. Sequence: one flagged token with value 5, followed by noise tokens of value 1. After 40 noise tokens, the selective state is 4.6117 and after 100 it is 4.1131, so the 5 is still essentially remembered. A fixed-$\Delta$ (LTI) model with $\Delta=\ln2$ ($g=0.5$) is already at $1.0015$ after 10 noise tokens: the 5 is gone. The weight of the early token on the final state, after 3 in-between tokens, is $0.987698$ if they are all noise and $0.002448$ if one of them is a reset token. Same distance, different weight: no fixed kernel.

All numbers are produced by `book/code/ch55_mamba_ssm.py`. The toy is an illustration of the mechanism, not a reproduction of the paper's experiments.

## What actually changed vs. before

| | Attention (Transformer) | LTI SSM (S4) | Selective SSM (Mamba) |
|---|---|---|---|
| State | all past tokens (KV cache) | fixed-size state | fixed-size state |
| Training compute | quadratic in $L$ | convolution, about $O(L\log L)$ | recurrence/scan, linear in $L$ (paper: $O(BLDN)$) |
| Per-token inference | grows with context length | constant | constant |
| Rule depends on content? | yes (attention weights) | no | yes ($\Delta,B,C$) |
| Convolution form | not applicable | yes | no (scan only) |

Paper-reported results (reported by the authors [1], not independently reproduced here): Mamba "enjoys fast inference (5x higher throughput than Transformers) and linear scaling in sequence length, and its performance improves on real data up to million-length sequences"; on language modelling "our Mamba-3B model outperforms Transformers of the same size and matches Transformers twice its size, both in pretraining and downstream evaluation". The architecture simplifies the H3-plus-MLP design into one homogeneous block repeated; with expansion factor $E=2$ the paper uses two stacks of the block to match the $12D^2$ parameters of a Transformer's attention-plus-MLP pair [1], and most block parameters ($3ED^2$) sit in the linear projections rather than in the SSM itself.

## Run it yourself

```
python3 book/code/ch55_mamba_ssm.py
```

It runs in about a second (numpy and scipy only) and prints:

1. ZOH formulas versus a numerical ODE solution.
2. The hand example above (recurrence, kernel, convolution), plus a long random check of recurrence versus FFT convolution.
3. Theorem 1's identity ($e^{-\mathrm{softplus}(z)}=1-\sigma(z)$) and the content-dependent forgetting table.
4. The influence of an early token depending on what lies in between (why a fixed kernel cannot exist).
5. The associative-pair parallel scan in $\lceil\log_2L\rceil$ rounds versus the sequential loop.
6. Rough operation counts for $L^2$ versus $L\cdot N$ (a counting exercise, not a speed benchmark).

## Why it matters / what to remember

- A state space model is a **fixed-size notebook** updated token by token; the update rule is the discretisation of a differential equation.
- For a **time-invariant** SSM the recurrence and a convolution are the same function: recurrence for inference, convolution for parallel training.
- **Selectivity** (making $\Delta$, $B$, $C$ functions of the token) lets the model decide by content what to keep or forget; $\Delta$ generalises the gate of a gated RNN (Theorem 1).
- Selectivity costs the convolution trick, so the paper computes a **parallel scan** with kernel fusion and recomputation in fast memory.
- Fixed-size state means compression: the efficiency-versus-effectiveness trade-off is about how well the state compresses the past, which is why selection matters.

## Common misunderstandings

- "Mamba is just an RNN." It has a recurrent form, but it is a discretised continuous system with structured $A$, a parallel scan for training, and (unlike classical RNNs) the state expansion by $N$ is kept off slow memory.
- "SSM means any hidden-state model." The paper uses the term for structured SSMs (S4 and relatives); Kalman filters and HMMs share the name but not the exact design.
- "Linear time means Mamba always beats attention." The cost per token is lower, but the fixed-size state must compress the past; the paper's claims are about its specific experiments, not a general guarantee.
- "Selective means sparse or hard-masked." The gate is a smooth function in $(0,1)$; filtering is the limit $g_t\to0$.
- "The convolution is gone because it is slow." It is gone because selection makes the kernel input-dependent, so it cannot be a single fixed filter.

## Check your understanding

**1. Discretise by hand.** Scalar SSM, $A=-2$, $B=1$, $\Delta=0.5$. Compute $\bar A$ and $\bar B$ by ZOH.

<details><summary>Show solution</summary>

$\Delta A=-1$. $\bar A=e^{-1}=0.367879$. $\bar B=(\Delta A)^{-1}(e^{\Delta A}-1)\Delta B=(-1)^{-1}(0.367879-1)(0.5)=0.632121\cdot0.5=0.316060$. Cross-check with $A^{-1}(e^{\Delta A}-1)B=(-0.5)(-0.632121)=0.316060$.

</details>

**2. Recurrence and kernel.** Using $\bar A=0.5$, $\bar B=1$, $C=1$ (scalar), inputs $x=(2,0,4)$. Compute $y_1,y_2,y_3$ with the recurrence, then the kernel $K_0,K_1,K_2$ and check $y_3$ by convolution.

<details><summary>Show solution</summary>

$h_1=2$, $y_1=2$; $h_2=0.5\cdot2+0=1$, $y_2=1$; $h_3=0.5\cdot1+4=4.5$, $y_3=4.5$. Kernel $K_k=0.5^k$: $(1,0.5,0.25)$. $y_3=K_0x_3+K_1x_2+K_2x_1=4+0+0.5=4.5$. Same.

</details>

**3. Gate form.** For $N=1$, $A=-1$, $B=1$, suppose $\mathsf{Linear}(x_t)=0$ at some step. What is $\Delta_t$, $\bar A$, $g_t$? What fraction of the old state is kept?

<details><summary>Show solution</summary>

$\Delta_t=\mathrm{softplus}(0)=\ln2=0.6931$. $\bar A=e^{-\ln2}=0.5$, and $g_t=\sigma(0)=0.5=1-\bar A$. So half of the old state is kept and half of the new input is written: $h_t=0.5h_{t-1}+0.5x_t$.

</details>

**4. Why can't a selective SSM use one kernel?** Explain in terms of the weight of $x_s$ in $h_t$.

<details><summary>Show solution</summary>

Unrolling gives the weight $\big(\prod_{k=s+1}^{t}\bar A_k\big)\bar B_s$. In an LTI model every $\bar A_k$ is the same, so the weight depends only on $t-s$ and is a kernel. In a selective model each $\bar A_k$ depends on token $k$, so two pairs $(s,t)$ with equal lag can have different weights, and a fixed filter cannot reproduce them. The script shows weights $0.987698$ versus $0.002448$ at equal distance.

</details>

**5. Compose two steps.** Two updates $h\mapsto a_1h+b_1$ then $h\mapsto a_2h+b_2$. Write the combined map as one pair, and compute it for $(a_1,b_1)=(0.5,1)$, $(a_2,b_2)=(0.8,2)$. Why does this associativity help on GPUs?

<details><summary>Show solution</summary>

Applying the second after the first: $a_2(a_1h+b_1)+b_2=a_2a_1h+(a_2b_1+b_2)$, so the pair is $(a_2a_1,\ a_2b_1+b_2)=(0.4,\ 2.8)$. Because composing is associative, prefixes can be combined in a balanced tree: about $\log_2L$ rounds of parallel work instead of $L$ strictly sequential steps.

</details>

**6. Counting.** One channel, state size $N=16$. How many more multiply-adds does an $L^2$ score matrix need than an $L\cdot N$ recurrence at $L=100{,}000$? Why is this a crude comparison?

<details><summary>Show solution</summary>

$L^2/(LN)=L/N=100000/16=6250$ times. It ignores constants, the per-channel multiplicity $D$ of the SSM, the projections, and that real speed depends on memory traffic as much as FLOPs (the lesson of Chapter 54).

</details>

## Source papers

- arXiv 2312.00752, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", Albert Gu and Tri Dao (Carnegie Mellon University and Princeton University). Submitted 1 Dec 2023; text read here is v2 (31 May 2024). Equations quoted from Section 2 (Eqs. 1-4), Section 3.2 (Algorithm 2), Section 3.3 and Theorem 1 (Section 3.5.1).
- arXiv 2111.00396, "Efficiently Modeling Long Sequences with Structured State Spaces", Albert Gu, Karan Goel, Christopher Re. Submitted 31 Oct 2021; abstract read for v3 (5 Aug 2022). Used only as backstory.

Reading order: Mamba's abstract and Figure 1, Section 2 (the four equations), Section 3.1 (selection as compression), Algorithm 1 versus Algorithm 2, Section 3.5.1 (the gating theorem), and only then 3.3 (the scan). Read S4 afterwards if you want to see how $A$ is parameterised.

## What's next

Chapter 36, **Time Series and Sequence Models**, is the statistical home of state space models (hidden states, recurrences); Chapter 54 explains the hardware ideas the Mamba scan borrows. To see attention itself, revisit Chapter 29.

## References

[1] Gu, A., Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv preprint arXiv:2312.00752 (version 2, 31 May 2024, the version read). <https://arxiv.org/abs/2312.00752>

[2] Gu, A., Goel, K., Ré, C. (2022). Efficiently Modeling Long Sequences with Structured State Spaces. *International Conference on Learning Representations (ICLR 2022)*. <https://arxiv.org/abs/2111.00396>

[3] Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. <https://arxiv.org/abs/2205.14135>
