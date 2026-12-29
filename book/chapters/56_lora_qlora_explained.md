# Chapter 56: LoRA and QLoRA Explained - Fine-Tuning With a Tiny Sticky Note

## ELI5 (the one-minute version)

Imagine your school has a gigantic, beautifully printed encyclopedia. Everyone agrees it is great, but now your class needs a version that is good at football facts. You have two options. Option one: reprint the entire encyclopedia with football corrections. That costs a fortune, takes a truck to move, and if ten classes want ten different versions you need ten encyclopedias. Option two: keep the one big book untouched and stick a small note on a few pages saying "when you read this page, also remember this." The notes are tiny, you can make them in an afternoon, and you can swap the football notes for cooking notes in a second. LoRA is option two.

QLoRA adds a second trick. The big book is so heavy that you cannot even lift it onto your desk. So you photocopy it in a coarser, lower-quality ink that takes a quarter of the space. You do not write on the photocopy - you only write on your sticky notes, and you read the photocopy while you do. The clever part is how to choose the coarse ink: instead of spacing the shades evenly, you put more shades where most of the text actually lives. That "where it lives" is a bell curve, and this book already knows bell curves well.

**What problem did the authors have?** Fine-tuning a giant model means storing and updating a second giant copy for every task, which is slow, huge, and expensive - they wanted to train a few thousand numbers instead of billions, and (for QLoRA) to do it on a single GPU.

### Where the analogy breaks

The sticky note is a good picture of "leave the book alone and add a small correction", and of swapping notes between tasks. What it hides: a LoRA note is not text attached to one page. It is a pair of small matrices that *adds a correction to every output of one layer, for every input*. It is also trained by gradient descent, not written by hand, so nobody can read it and see "football facts". And the photocopy in QLoRA is not simply "lower quality": the 4-bit values are chosen to follow a bell curve and every block carries its own scale, which is why the photocopy is good enough to learn on.

### What you need first

- **Matrices as machines (Chapter 19).** A $d\times k$ matrix turns a length-$k$ vector into a length-$d$ vector; rank is how many independent directions it really uses. LoRA is a statement about rank.
- **Log-likelihood and MLE (Chapter 10).** The training objective is the log-probability of the correct next tokens.
- **The normal distribution and z-scores (Chapter 6).** NF4 is built from normal quantiles, and block scaling is a z-score-like rescale.
- **Information and entropy (Chapter 21).** Why equal-probability bins are the best use of 16 codes.
- **Transformers and attention (Chapter 29).** LoRA is applied to the attention projections $W_q$ and $W_v$.

## The backstory

By 2021, GPT-3 had about 175 billion parameters. The LoRA paper states the cost problem plainly: full fine-tuning learns a separate set of parameters $\Delta\Phi$ whose size equals the size of the original model, so storing and deploying many independently fine-tuned instances is "challenging, if at all feasible" [1]. Per task, a full copy.

People had already tried cheaper routes. **Adapter layers** insert small extra modules into the network, but they add depth and so add inference latency. **Prefix tuning** adds trainable tokens to the input, which eats into the usable sequence length. LoRA's authors wanted something that adds no extra latency at inference and also reduces memory.

Their motivating observation came from earlier work (Aghajanyan et al., 2020 [2]): pretrained language models have a low **intrinsic dimension** - they can still learn efficiently even if you only let them move inside a randomly chosen small subspace. LoRA's authors hypothesized that the weight *update* during adaptation also has a low intrinsic rank [1].

Two years later, the QLoRA authors (Dettmers, Pagnoni, Holtzman, Zettlemoyer) attacked the other bottleneck: even with LoRA, you still have to hold the frozen 16-bit base model in memory. They report that regular 16-bit finetuning of a 65B model needs more than 780 GB of GPU memory, and that QLoRA brings the requirement below 48 GB, so one GPU is enough [3].

## The core idea in plain words

**LoRA.** Take a big weight matrix $W_0$ (say 12288 by 12288). Freeze it. Learn the *change* to it, but force that change to be the product of two skinny matrices:

```
        d x k  (huge, frozen)                  d x r   r x k  (tiny, trained)
   x --> [ W0 ] ------------------+--> h        [ B ]   [ A ]
   |                              |
   +---> [ A ] --> [ B ] --(x a/r)+
          k->r      r->d
```

The input flows down two roads. The big road is the original layer. The small road squeezes the input down to $r$ numbers (matrix $A$) and expands it back (matrix $B$). The two outputs are added. Because $r$ is tiny (the paper uses values like 1, 2, 4, 8), the small road has very few parameters.

**QLoRA.** Store $W_0$ in 4 bits per number, but whenever you need to compute with it, convert a block back to 16-bit for the matrix multiplication. Gradients flow *through* the frozen 4-bit weights into the 16-bit LoRA matrices. Only the LoRA matrices are updated.

{{diagram:56_lora_adapter|LoRA on one linear layer: the frozen W0 and the trainable low-rank pair A and B run in parallel and are summed. Click any block.}}

{{diagram:56_qlora_stack|QLoRA on one linear layer: 4-bit NF4 weights with double-quantized constants are dequantized just in time, adapters stay in 16-bit, optimizer states are paged. Click any block.}}

### Walking through the diagrams, layer by layer

**LoRA diagram.**

1. **Input $x$.** One token's activation, length $k$ (12288 in GPT-3 175B). It is copied to two roads. Nothing about the layer's input changes, which is why LoRA can be bolted onto an existing model.
2. **Frozen $W_0$.** The original $d\times k$ matrix produces $W_0x$ exactly as before. No gradient, no optimizer state. The pretrained knowledge stays here.
3. **$A$ (down-projection).** A short, wide $r\times k$ matrix squeezes $x$ into $r$ numbers. It starts random so that these $r$ numbers carry information about $x$.
4. **$B$ (up-projection).** A tall, thin $d\times r$ matrix turns the $r$ numbers into a length-$d$ correction. It starts at zero, so at step zero the correction is exactly zero.
5. **Scale $\alpha/r$.** A constant multiplier so that changing $r$ does not change the typical size of the correction.
6. **Sum.** The two length-$d$ vectors are added. This plain addition is what later allows merging.
7. **Output $h$.** The adapted output goes to the next layer, which cannot tell anything changed.
8. **Loss.** Gradients flow back through the layer, but weight gradients are only formed for $A$ and $B$ (dashed arrow).
9. **Merge.** After training, $W_0+\frac{\alpha}{r}BA$ is computed once and replaces the two roads.

*How the pieces fit.* One training step: a token enters, both roads compute, the sum goes forward, the loss is computed, the gradient reaches only the small road, and the optimizer updates $A$ and $B$. After training the small road is folded into the big matrix and disappears.

**QLoRA diagram.**

1. **Activations $\mathbf X$** arrive in BFloat16 and go to both the base path and the adapter path.
2. **Weights in NF4** sit in memory as 4-bit codes in blocks of 64 weights, never modified.
3. **Constants** give each block its scale; the first-level constants are themselves stored in 8 bits (double quantization).
4. **doubleDequant** turns codes and constants into BFloat16 values just before they are needed.
5. **Base matmul** multiplies $\mathbf X$ by the dequantized weights.
6. **LoRA adapters** $\mathbf L_1\mathbf L_2$ run in parallel in 16-bit and are the only trainable parameters.
7. **Sum** and 8. **output $\mathbf Y$** in BFloat16, as in plain LoRA.
9. **Loss and backward.** Errors pass back through the dequantized weights (to reach earlier layers), but only adapter gradients are kept.
10. **Paged optimizer.** Adapter optimizer states live in unified memory and spill to CPU RAM when the GPU is full.

*How the pieces fit.* Storage is 4-bit, math is 16-bit, learning happens only in the adapters: the three jobs are separated so each can use the cheapest suitable format.

## The math, simplified

### 1. The objective and the low-rank update

Full fine-tuning (LoRA paper [1], Eq. 1) maximizes the conditional language-modeling log-likelihood over all parameters $\Phi$:

$$\max_{\Phi}\ \sum_{(x,y)\in\mathcal Z}\ \sum_{t=1}^{|y|}\log P_{\Phi}\big(y_t \mid x, y_{<t}\big)$$

**Reading it like a sentence:**
- $\mathcal Z$ - the fine-tuning dataset of (context $x$, target $y$) pairs, for example (question, SQL query).
- $\sum_t \log P_\Phi(y_t\mid x,y_{<t})$ - how likely the model finds each next target token given the context and the target so far. This is the log-likelihood of Chapter 10.
- $\max_\Phi$ - change every parameter to make the correct answers more likely. In full fine-tuning $\Phi$ starts at $\Phi_0$ and moves to $\Phi_0+\Delta\Phi$, and $|\Delta\Phi|=|\Phi_0|$. That equality is the problem.

LoRA (Eq. 2) replaces $\Delta\Phi$ by a function of a much smaller parameter set $\Theta$:

$$\max_{\Theta}\ \sum_{(x,y)\in\mathcal Z}\ \sum_{t=1}^{|y|}\log p_{\Phi_0+\Delta\Phi(\Theta)}\big(y_t \mid x, y_{<t}\big)$$

**Reading it like a sentence:**
- $\Theta$ - the only things we train, with $|\Theta|\ll|\Phi_0|$. The paper says it can be as small as 0.01% of $|\Phi_0|$ for GPT-3 175B [1].
- $\Phi_0$ - the frozen pretrained weights. Removing the freeze gives back full fine-tuning.

**In numbers.** *Toy:* a target answer with three tokens that the model gives probabilities $0.5,\,0.25,\,0.8$ has log-likelihood $\ln0.5+\ln0.25+\ln0.8=-0.693-1.386-0.223=-2.303$ (equal to $\ln0.1$, since $0.5\times0.25\times0.8=0.1$). Training pushes that number toward $0$. *Real scale (paper numbers):* for GPT-3, $|\Phi_0|\approx175$ billion, so every full fine-tuned task is another 175 billion numbers. The paper's footnote says [1] 100 adapted models need about $350\text{ GB}+35\text{ MB}\times100\approx354$ GB instead of $100\times350\text{ GB}\approx35$ TB. In plain English: a hundred tasks cost the storage of one model and a bit.

### 2. The low-rank forward pass

For a pretrained weight $W_0\in\mathbb R^{d\times k}$, LoRA constrains the update (paper Eq. 3 and the surrounding text [1]):

$$\begin{aligned}
W &= W_0 + \Delta W = W_0 + BA, \qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\ r\ll\min(d,k)\\[2pt]
h &= W_0x + \Delta W x = W_0x + BAx
\end{aligned}$$

The paper [1] additionally multiplies $\Delta Wx$ by $\alpha/r$, giving the version people actually implement:

$$h \;=\; W_0x \;+\; \frac{\alpha}{r}\,B\,(A\,x)$$

**Reading it like a sentence:**
- $W_0x$ - what the frozen model would have output. Delete the other term and you have the original model.
- $A x$ - squeeze the $k$-dimensional input into $r$ numbers. This is the "bottleneck."
- $B(Ax)$ - expand those $r$ numbers back to $d$ outputs. The update can only point in directions spanned by the $r$ columns of $B$, so $\Delta W$ has rank at most $r$.
- $\alpha/r$ - a fixed scale. The paper says $\alpha$ is a constant in $r$, that tuning it is roughly like tuning the learning rate (with Adam), and that the scaling reduces the need to retune hyperparameters when you change $r$. The authors simply set $\alpha$ to the first $r$ they tried and did not tune it. (This chapter uses the LoRA paper's $A, B$; the QLoRA paper writes the same idea as $s\,\mathbf X\mathbf L_1\mathbf L_2$ with a scalar $s$ - a rename, not a change.)

**Why $B=0$?** The paper uses a random Gaussian initialization for $A$ and zero for $B$, so $\Delta W=BA=0$ at the start. Reading it: step zero of training is *exactly* the pretrained model - you start from a good place and move away from it. If both were zero, the gradients to each would be zero (each gradient is multiplied by the other matrix) and nothing would ever move; if both were random, you would begin with a random perturbation of a good model. One zero, one random avoids both.

**In numbers.** *Shape check:* $x\in\mathbb R^{k}$, $Ax\in\mathbb R^{r}$, $B(Ax)\in\mathbb R^{d}$, which matches $W_0x\in\mathbb R^{d}$, so the sum is legal. *Toy:* $W_0=I_2$, $B=(1,2)^\top$, $A=(3,-1)$, $\alpha/r=0.5$, $x=(2,0)^\top$. Then $Ax=6$, $0.5\cdot(1,2)\cdot6=(3,6)$, $W_0x=(2,0)$, so $h=(5,6)$. *Why $B=0$ works, in numbers:* take target $y=(4,5)$ and loss $L=\tfrac12\|h-y\|^2$. At $B=0$: $h=(2,0)$, $g=\partial L/\partial h=h-y=(-2,-5)$, $\partial L/\partial B=(-6,-15)^\top\neq0$, but $\partial L/\partial A=0$. So $B$ moves first and that makes $A$'s gradient nonzero next step (derived below). *Real scale:* with $r=4$ and $\alpha=16$ the scale is $4$; with $r=8$ it is $2$, so the correction is multiplied by $4$ or $2$ before the sum.

### 3. Parameter counts

A full matrix has $d\cdot k$ parameters; the LoRA pair has $r(d+k)$:

$$\underbrace{dk}_{\text{full update}} \quad\text{vs.}\quad \underbrace{r\,(d+k)}_{\text{LoRA}}, \qquad \text{ratio}=\frac{r(d+k)}{dk}$$

**Reading it like a sentence:**
- For a square matrix $d=k$ the ratio is $2r/d$. With $d=12288$ and $r=4$ that is $8/12288\approx0.065\%$ per matrix.
- Make $r$ equal to the full rank and the LoRA pair has *more* parameters than a plain update ($2d^2>d^2$). The saving only exists because $r\ll d$.

The paper's budget experiment [1]: GPT-3 175B has 96 layers and $d_{\text{model}}=12288$. Adapting $W_q$ and $W_v$ with $r=4$ gives $2\times96\times4\times(12288+12288)=18{,}874{,}368$ trainable parameters, the "18M" budget in the paper's Table 5.

**In numbers.** *Toy:* a $3\times3$ layer with $r=1$: the pair has $1\cdot(3+3)=6$ numbers versus $9$. *Real scale (GPT-3 175B, $d=k=12288$, 96 layers; arithmetic is mine, config is the paper's):* one pair at $r=4$ has $4\times24576=98{,}304$ numbers, against $150{,}994{,}944$ in the full matrix ($0.065\%$). Adapting $W_q$ and $W_v$ in all 96 layers gives $18{,}874{,}368$ trainable numbers, $37.7$ MB in 16-bit. At $r=8$: $37{,}748{,}736$ ($75.5$ MB). At $r=64$: $301{,}989{,}888$ ($604$ MB), still only $0.17\%$ of $175\times10^{9}$. *Adam memory* (two fp32 moments, 8 bytes per trained number): about $151$ MB for the $r=4$ adapters, versus $175\times10^{9}\times8$ bytes $=1.4$ TB if all parameters were trained. The paper reports total training VRAM falling from 1.2 TB to 350 GB; that accounting includes more than the moments, so I quote it rather than recompute it.

### 4. Merging at inference

$$W = W_0 + \frac{\alpha}{r}BA \quad\Longrightarrow\quad h = Wx$$

**Reading it like a sentence:**
- After training, compute the sum once and store $W$. Inference then has the same shape and cost as the original model - "no additional inference latency."
- To switch tasks, subtract $\frac{\alpha}{r}BA$ and add another task's pair. A fix-up of a few megabytes, not a reload of hundreds of gigabytes.
- The limitation the paper names [1]: if you merge, you cannot batch requests for *different* tasks in one forward pass, because each would need a different $W$.

**In numbers.** *Toy:* with $0.5\,BA=\begin{pmatrix}1.5&-0.5\\3&-1\end{pmatrix}$ and $W_0=I_2$, the merged matrix is $W=\begin{pmatrix}2.5&-0.5\\3&0\end{pmatrix}$ and $Wx=(5,6)$ for $x=(2,0)^\top$: the same answer as the two-road computation. Un-merging gives $W_0$ back (the script checks this to $10^{-16}$). *Real scale:* the merged model costs exactly what the original does; the adapter file at $r=4$ is about $37.7$ MB (the paper says roughly 35 MB) next to a 350 GB model. Switching task means subtracting one product and adding another, $98{,}304$ numbers per matrix instead of $150{,}994{,}944$.

### 5. Why would a low rank be enough? (intrinsic dimension)

Think of the weight space as a huge room, and fine-tuning as walking from the pretrained point to a good task-specific point. Aghajanyan et al. found that you can restrict the walk to a randomly oriented low-dimensional flat slice of the room and still reach a good place. LoRA's bet is the matrix version of this: the *difference* matrix $\Delta W$ lives close to a low-dimensional family of matrices.

The paper checks this in Section 7 [1]. With the budget fixed at 18M, spreading rank 4 over $W_q$ and $W_v$ beat putting rank 8 into a single matrix type (WikiSQL 73.7 vs 70.4 for $W_q$ alone and 73.0 for $W_v$ alone; each $\pm0.5$). And for $\{W_q,W_v\}$ on WikiSQL, $r=1$ gave 73.4, $r=8$ gave 73.8 and $r=64$ gave 73.5, all within noise of each other. Reading it: a very small rank already captures what the task needs.

*Honest caveat:* low intrinsic rank is an empirical finding about these tasks and models, not a theorem. A task that needs to inject a lot of new knowledge may need a larger $r$.

**In numbers.** *Toy low-rank experiment (my script, a $64\times64$ perturbation built from 3 directions plus small noise):* the singular values begin $7.53,\,5.90,\,5.67$ and then drop to about $0.03$. The best rank-1 approximation leaves a relative error of $0.7359$, rank 2 leaves $0.5098$, rank 3 leaves $0.0109$. A LoRA with $r=4$ trained by gradient descent from $B=0$ reaches $0.0109$, compared with $0.0106$ for the best possible rank-4 matrix. *Real scale (paper Table 5-6, WikiSQL, GPT-3, $\pm0.5$):* adapting $\{W_q,W_v\}$ gives $73.4$ at $r=1$, $73.8$ at $r=8$ and $73.5$ at $r=64$: sixty-four times more parameters bought nothing measurable.

### 6. QLoRA: block-wise quantization (the baseline)

QLoRA paper [3] Eq. 1-2 describe plain absmax quantization of a tensor $\mathbf X$ to 8-bit integers:

$$\begin{aligned}
\mathbf X^{\text{Int8}} &= \operatorname{round}\!\Big(\tfrac{127}{\operatorname{absmax}(\mathbf X)}\,\mathbf X\Big)=\operatorname{round}(c\cdot\mathbf X)\\[2pt]
\operatorname{dequant}(c,\mathbf X^{\text{Int8}}) &= \mathbf X^{\text{Int8}}/c
\end{aligned}$$

**Reading it like a sentence:**
- $c$ - the quantization constant: stretch the tensor so its largest-magnitude entry hits the end of the integer range.
- One huge outlier makes $c$ small and squeezes every other value into a few bins. The cure is to chop the tensor into blocks and give each block its own $c$. QLoRA uses a block size of 64 for the weights.

**In numbers.** *Toy:* the tensor $(0.02,\,-0.5,\,0.1,\,0.04)$ has absmax $0.5$, so $c=127/0.5=254$ and the codes are $\operatorname{round}(254\cdot x)=(5,-127,25,10)$. Dequantizing gives $(0.0197,\,-0.5,\,0.0984,\,0.0394)$. The step between neighboring codes is $1/254=0.0039$. Without the outlier the absmax would be $0.1$ and the step $1/1270=0.00079$, five times finer. *Real scale:* QLoRA uses blocks of 64 weights, so one outlier only coarsens the 63 neighbors in its own block, not the whole tensor.

### 7. 4-bit NormalFloat (NF4)

Here is the idea carefully, in four steps.

**Step 1 - what should a 4-bit code do?** Four bits give 16 values. We must choose *which* 16 numbers to snap weights to. A good choice puts values where many weights are. A **quantile quantizer** makes each of the 16 bins catch the *same fraction* of the data: $1/16$ of the weights per bin. The paper calls this information-theoretically optimal [3]: every one of the 16 codes is used equally often, so no code is wasted (Chapter 21's entropy is maximal when the 16 outcomes are equally likely).

**Step 2 - why can we compute the quantiles in advance?** Estimating quantiles of an arbitrary tensor is expensive. But the paper observes that trained weights are usually zero-centered and roughly normal with some standard deviation $\sigma$ (their Appendix F [3]). If you divide a block by a scale, every block looks like the *same* shape of distribution, so the quantiles of $N(0,1)$ (Chapter 6) can be computed once and reused for every block. Standardizing by dividing by a scale is exactly the z-score idea of Chapter 6.

**Step 3 - the formula.** The paper defines the $2^k$ data type values (their Eq. 4) as midpoints between neighboring quantiles of the standard normal:

$$q_i \;=\; \tfrac12\Big(Q_X\!\big(\tfrac{i}{2^k+1}\big) + Q_X\!\big(\tfrac{i+1}{2^k+1}\big)\Big)$$

**Reading it like a sentence:**
- $Q_X$ - the quantile function (inverse CDF) of $N(0,1)$. $Q_X(0.5)=0$, $Q_X(0.975)\approx1.96$.
- $q_i$ - the average of two neighboring quantile cut-points, i.e. the center of one bin.
- Dense in the middle (where the normal curve is tall), sparse in the tails. Replace this by evenly spaced values and you get a uniform grid, which wastes codes on the sparse tails.

A plain symmetric version has no exact zero, and zero matters (padding and zero-valued weights should round-trip exactly). So the paper builds an asymmetric data type: $2^{k-1}$ quantile values for the negative side, $2^{k-1}+1$ for the positive side, merge, and remove the duplicate zero. For $k=4$ that is $8+9=17$ values with two zeros; dropping one zero leaves 16 values (7 negative, an exact 0, and 8 positive), which are then normalized into $[-1,1]$. The paper lists the exact NF4 values in its Appendix E [3]; the first few are $-1.0,\,-0.696,\,-0.525,\,-0.395,\ldots$ and the last few are $\ldots,\,0.440,\,0.563,\,0.723,\,1.0$, with an exact $0.0$ in the middle.

**Step 4 - using it.** For each block of 64 weights: divide by the block's absmax so everything is in $[-1,1]$; replace each entry by the nearest of the 16 NF4 values and store its 4-bit index; store the absmax as the block's constant. To use the weights, look up the values and multiply by the constant.

*A note on my toy:* the paper text and Eq. 4 use the $2^k+1$ denominators, but the paper text I read does not spell out how the outermost quantiles (probability 0 and 1, which are infinite for a normal) are kept finite. In `ch56_lora.py` I build the same asymmetric quantile table with `scipy.stats.norm.ppf` and an end-point probability of $0.9677$, a constant that reproduces the paper's Appendix E list to three decimals (maximum difference printed as $0.000$). The constant is not in the paper; it is the default `offset=0.9677083` of the function `create_normal_map` in the reference implementation, the bitsandbytes library [4].

**In numbers.** *Toy equal-mass bins:* 16 bins, each holding $1/16=6.25\%$ of a standard normal. The outermost cut points are $\pm\Phi^{-1}(1/16)=\mp1.534$; the quartiles are $\pm0.674$; the middle cut point is $0$ (because $\Phi(0)=0.5$). The middle NF4 cell, between the midpoints $-0.0455$ and $0.0398$ on the $[-1,1]$ scale, is only $0.085$ wide, while a uniform 16-level grid has cells $2/15=0.133$ wide. *Measured in my script (Gaussian weights, $\sigma=0.02$, block 64, 256,000 weights):* mean squared error $3.37\times10^{-6}$ for NF4 against $4.07\times10^{-6}$ (uniform 16 levels) and $4.63\times10^{-6}$ (symmetric int4), i.e. uniform is $1.21\times$ and int4 $1.38\times$ worse. The entropy of the code is $3.885$ bits for NF4 against $3.598$ for uniform (maximum $4.000$): NF4 uses its 16 codes more evenly, though not perfectly, because absmax scaling of finite blocks is not exact standardization. Plain English: a fixed number of bits buys lower rounding error when the codes sit where the weights are.

### 8. Double quantization and the memory arithmetic

Block size 64 means one 32-bit constant per 64 weights:

$$\frac{32}{64}=0.5\ \text{bits per parameter}$$

Double quantization quantizes those constants again (8-bit floats, block size 256, with a second-level 32-bit constant per 256 first-level constants):

$$\frac{8}{64}+\frac{32}{64\cdot256}=0.125+0.00195\approx0.127\ \text{bits per parameter}$$

**Reading it like a sentence:**
- $8/64$ - each first-level constant now costs 8 bits and is shared by 64 weights.
- $32/(64\cdot256)$ - one 32-bit second-level constant is shared by $256$ blocks of $64$ weights.
- Saving $=0.5-0.127=0.373$ bits per parameter, which the paper says is about 3 GB for a 65B model [3]. (Check: $0.373\times65\times10^9/8\approx3.0\times10^9$ bytes.)

**In numbers.** *Real scale (config from the paper, arithmetic mine):* constants at 32 bits per 64 weights add $0.5$ bits per weight, which for $65\times10^{9}$ weights is $65\times10^{9}\times0.5/8=4.06$ GB. Double quantization costs $0.127$ bits, i.e. $1.03$ GB, a saving of $3.03$ GB (the paper says about 3 GB). Total storage per weight: $4+0.127=4.127$ bits. So a 7B model needs $7\times10^{9}\times4.127/8=3.61$ GB (versus $14$ GB in 16-bit) and a 65B model needs $33.5$ GB (versus $130$ GB). Without double quantization the 65B figure would be $36.6$ GB. The paper's headline "under 48 GB" for finetuning 65B includes activations, adapters and optimizer states on top of the $33.5$ GB of weights.

### 9. The QLoRA layer and paged optimizers

For one linear layer with one adapter, the QLoRA paper writes (Eq. 5-6):

$$\begin{aligned}
\mathbf Y^{\text{BF16}} &= \mathbf X^{\text{BF16}}\,\operatorname{doubleDequant}\!\big(c_1^{\text{FP32}},c_2^{\text{k-bit}},\mathbf W^{\text{NF4}}\big) + \mathbf X^{\text{BF16}}\mathbf L_1^{\text{BF16}}\mathbf L_2^{\text{BF16}}
\end{aligned}$$

**Reading it like a sentence:**
- $\mathbf W^{\text{NF4}}$ - the frozen base weights stored in 4 bits. The doubleDequant step turns them back into 16-bit values just in time for the multiplication.
- $\mathbf L_1\mathbf L_2$ - the LoRA pair (our $A$ and $B$ up to transposition and naming), kept in 16-bit BrainFloat and the only trainable part.
- Remove the second term and this is quantized inference. Remove the quantization and this is ordinary LoRA.
- Only gradients with respect to the adapters are needed. They still have to be propagated *through* the dequantized weights.

**Paged optimizers.** Gradient checkpointing causes occasional memory spikes on long sequences. Paged optimizers store optimizer states in NVIDIA unified memory [3], which automatically moves pages to CPU RAM when the GPU runs out and back when needed - the same idea as an operating system swapping memory to disk - so a spike slows things briefly instead of crashing the run.

**In numbers.** *Shape check for the QLoRA layer:* $\mathbf X\in\mathbb R^{b\times h}$, $\mathbf W\in\mathbb R^{h\times o}$, $\mathbf L_1\in\mathbb R^{h\times r}$, $\mathbf L_2\in\mathbb R^{r\times o}$, so $\mathbf X\mathbf W$ and $\mathbf X\mathbf L_1\mathbf L_2$ are both $b\times o$. *Toy:* $b=8$, $h=o=4096$, $r=8$: adapters hold $4096\cdot8+8\cdot4096=65{,}536$ numbers ($131$ KB in 16-bit) versus $16{,}777{,}216$ in the base matrix. The QLoRA paper's own example [3]: for a 7B LLaMA with LoRA weights at about $0.2\%$ of the model, the adapters take $26$ MB and the 4-bit base model takes $5{,}048$ MB, which is why the authors say more adapters are cheap.

## Derive it step by step

Two results deserve a full derivation: the LoRA gradients (and with them why $B=0$ is the right start), and why equal-mass bins are optimal for a 4-bit code.

**Derivation 1: gradients of the LoRA layer.** Let $s=\alpha/r$, $z=Ax\in\mathbb R^{r}$, $h=W_0x+sBz\in\mathbb R^{d}$, and let $g=\partial L/\partial h\in\mathbb R^{d}$ be the gradient arriving from the rest of the network.

1. Write one output coordinate: $h_i=(W_0x)_i+s\sum_{j=1}^{r}B_{ij}z_j$. *(Matrix times vector, spelled out.)*
2. Differentiate with respect to one entry of $B$: $\partial h_i/\partial B_{ij}=s\,z_j$, and $\partial h_{i'}/\partial B_{ij}=0$ for $i'\neq i$. *(Row $i$ of $B$ only affects output $i$.)*
3. Chain rule: $\partial L/\partial B_{ij}=g_i\,s\,z_j$. Collect into a matrix: $\dfrac{\partial L}{\partial B}=s\,g\,z^\top=s\,g\,(Ax)^\top\in\mathbb R^{d\times r}$.
4. For $A$: $\partial h_i/\partial z_j=s\,B_{ij}$, so $\partial L/\partial z_j=\sum_i g_i\,sB_{ij}=s\,(B^\top g)_j$.
5. Next $z_j=\sum_m A_{jm}x_m$, so $\partial z_j/\partial A_{jm}=x_m$ and $\dfrac{\partial L}{\partial A_{jm}}=s\,(B^\top g)_j\,x_m$. Collect: $\dfrac{\partial L}{\partial A}=s\,(B^\top g)\,x^\top\in\mathbb R^{r\times k}$.
6. Put $B=0$ into step 5: $B^\top g=0$, so $\partial L/\partial A=0$, while step 3 does not contain $B$ at all, so $\partial L/\partial B=s\,g\,z^\top$ is generally nonzero. After one gradient step with rate $\eta$, $B_1=-\eta\,s\,g\,z^\top\neq0$, and now step 5 gives $\partial L/\partial A=s\,B_1^\top g\,x^\top=-\eta s^2\|g\|^2\,z\,x^\top\neq0$ (use $B_1^\top g=-\eta s\,z\,(g^\top g)$). Both matrices learn.
7. If instead $A=0$ and $B=0$, step 3 gives $\partial L/\partial B=s\,g\,(0)^\top=0$ and step 5 gives $0$: neither can ever move.
8. Rank: every column of $sBA$ is a combination of the $r$ columns of $B$, so $\operatorname{rank}(sBA)\le r$. And merging is $sB(Ax)=(sBA)x$ by associativity of matrix multiplication.

*Units/shape check:* $g$ is $d\times1$, $z^\top$ is $1\times r$, so $g z^\top$ is $d\times r$, the shape of $B$; $B^\top g$ is $r\times1$, $x^\top$ is $1\times k$, so the result is $r\times k$, the shape of $A$.

*In numbers (script output):* $W_0=I_2$, $B=0$, $A=(3,-1)$, $x=(2,0)$, $y=(4,5)$, $s=0.5$. Then $z=6$, $g=(-2,-5)$, $\partial L/\partial B=0.5\cdot(-2,-5)\cdot6=(-6,-15)$. One step with $\eta=0.01$: $B_1=(0.06,0.15)$, $h=(2,0)+0.5\cdot(0.06,0.15)\cdot6=(2.18,0.45)$, $g_1=(-1.82,-4.55)$, $B_1^\top g_1=0.06(-1.82)+0.15(-4.55)=-0.7917$, so $\partial L/\partial A=0.5\cdot(-0.7917)\cdot(2,0)=(-0.7917,0)$: nonzero, as promised.

**Derivation 2: why equal-mass bins.** Let the 16-code index $I$ have probabilities $p_1..p_{16}$ (the share of weights in each bin). The information carried by the stored code is the entropy $H(I)=-\sum_i p_i\log_2p_i$. By Jensen's inequality (the log is concave), $H=\sum_ip_i\log_2(1/p_i)\le\log_2\sum_ip_i\cdot(1/p_i)=\log_2 16=4$ bits, with equality exactly when every $p_i=1/16$. So four bits are fully used only when each bin holds the same fraction of the weights, which is what quantiles of the weight distribution provide. For weights that are normal up to scale, the quantiles of $N(0,1)$ are therefore the answer once the block is divided by its scale. (This is the paper's "information-theoretically optimal" claim in its simplest form; minimizing squared error is a different criterion, and the script shows NF4 also wins that on normal data.)

### Try to reconstruct it yourself

Take $W_0=I_2$, $B=(1,2)^\top$, $A=(3,-1)$, $s=0.5$, $x=(2,0)^\top$, $y=(4,5)^\top$ and $L=\tfrac12\|h-y\|^2$. Compute $h$, $g=h-y$, $\partial L/\partial B$ and $\partial L/\partial A$ using steps 3 and 5 above, and check that the shapes are $2\times1$ and $1\times2$.

<details><summary>Show solution</summary>

$Ax=3\cdot2+(-1)\cdot0=6$, so $h=(2,0)+0.5\cdot(1,2)\cdot6=(5,6)$ and $g=h-y=(1,1)$. Then $\partial L/\partial B=s\,g\,(Ax)^\top=0.5\cdot(1,1)^\top\cdot6=(3,3)^\top$ (shape $2\times1$). And $B^\top g=1\cdot1+2\cdot1=3$, so $\partial L/\partial A=0.5\cdot3\cdot(2,0)=(3,0)$ (shape $1\times2$). (Script check: prints $[3,3]$ and $[3,0]$.)

</details>

## A tiny worked example by hand

**LoRA with $r=1$.** Let the frozen layer and a trained pair be

$$W_0=\begin{pmatrix}1&2&0\\0&1&1\\1&0&1\end{pmatrix},\quad B=\begin{pmatrix}1\\0\\2\end{pmatrix},\quad A=\begin{pmatrix}1&-1&0.5\end{pmatrix},\quad \alpha=2,\ r=1,\ \tfrac{\alpha}{r}=2,\quad x=\begin{pmatrix}2\\1\\2\end{pmatrix}.$$

Unmerged path:

$$\begin{aligned}
Ax &= 1\cdot2 + (-1)\cdot1 + 0.5\cdot2 = 2\\
W_0x &= (2+2+0,\ 1+2,\ 2+2)=(4,3,4)\\
\tfrac{\alpha}{r}B(Ax) &= 2\cdot(1,0,2)\cdot 2=(4,0,8)\\
h &= (4,3,4)+(4,0,8)=(8,3,12)
\end{aligned}$$

Merged path: $\tfrac{\alpha}{r}BA=\begin{pmatrix}2&-2&1\\0&0&0\\4&-4&2\end{pmatrix}$, so $W=\begin{pmatrix}3&0&1\\0&1&1\\5&-4&3\end{pmatrix}$ and $Wx=(6+0+2,\ 1+2,\ 10-4+6)=(8,3,12)$. Same answer.

Parameters: the pair has $r(d+k)=1\cdot(3+3)=6$ numbers versus $dk=9$. The update matrix has rank 1 (every row is a multiple of the same row $A$), and the middle row is zero simply because the middle entry of $B$ is $0$. At $d=k=12288$ and $r=4$ the same arithmetic gives $98{,}304$ versus $150{,}994{,}944$.

**One block of NF4.** Take four weights $w=(0.03,-0.05,0.01,0.02)$. Absmax $=0.05$, so normalized $z=(0.6,-1,0.2,0.4)$. Nearest NF4 values (from the paper's Appendix E list): $0.6\to0.5626$, $-1\to-1$, $0.2\to0.1609$, $0.4\to0.4407$. Dequantized (times $0.05$): $(0.02813,\,-0.05,\,0.00805,\,0.02204)$. Errors: $(0.00187,\,0,\,0.00195,\,-0.00204)$, mean squared error $2.86\times10^{-6}$. Note that the absmax element $-1$ is stored exactly. (For this particular 4-number block a uniform 16-level grid happens to do slightly *better*, $2.78\times10^{-6}$ - one block proves nothing; the advantage of NF4 is an average over thousands of normal-ish weights, measured below.)

## What actually changed vs. before

Facts below are the ones the papers state [1, 3] (LoRA numbers are for GPT-3 175B).

| | Full fine-tuning | LoRA / QLoRA |
|---|---|---|
| Trainable parameters per task | all, $\approx175$B | as small as 0.01% of that |
| Checkpoint per task ($r=4$, $W_q,W_v$) | 350 GB | about 35 MB (roughly 10,000x smaller) |
| Training VRAM (Adam) | 1.2 TB | 350 GB |
| Training throughput | 32.5 tokens/s per V100 | 43.1 tokens/s per V100 (the paper says 25% speedup) |
| Extra inference latency | none | none once merged |
| 65B finetuning memory (QLoRA) | more than 780 GB | under 48 GB |
| Quantization constants | 0.5 bits/param | 0.127 bits/param with double quantization |

LoRA's authors also report on-par or better quality than full fine-tuning on several benchmarks; QLoRA reports that 4-bit NF4 with double quantization recovers the 16-bit LoRA MMLU performance, and that FP4 lags the 16-bit baseline by about one percentage point. I read those claims in the papers' text [1, 3]; I did not reproduce the benchmarks.

## Run it yourself

`book/code/ch56_lora.py` prints every number in this chapter: the parameter-count table for GPT-3-sized matrices, the singular values and best rank-$r$ approximation error of a perturbation, a tiny LoRA trained by gradient descent from $B=0$ (and the merge/un-merge check, which agrees to about $10^{-15}$), the toy NormalFloat table versus uniform 4-bit and int4 quantizers, bin occupancy, and the double-quantization arithmetic. It runs headless in about ten seconds.

```bash
python book/code/ch56_lora.py
```

Measured results to look for: the best rank-3 fit of a perturbation built from three directions plus noise leaves a relative error of $0.0109$ while rank 1 leaves $0.7359$; the trained LoRA ($r=4$) reaches relative error $0.0109$ versus $0.0106$ for the SVD optimum; and on Gaussian weights with block size 64 the mean squared quantization error is $4.07\times10^{-6}$ (uniform 16 levels), $4.63\times10^{-6}$ (symmetric int4) and $3.37\times10^{-6}$ (NF4), a ratio of $1.21$ and $1.38$ to NF4. Bin occupancy is more even for NF4 than for uniform but not perfectly equal, because absmax normalization of finite blocks is not the same as exact standard-normal standardization.

## Why it matters / what to remember

- **Fine-tuning is mostly a small move.** The update $\Delta W$ is well approximated by a low-rank matrix, so you train $r(d+k)$ numbers instead of $dk$.
- **$B=0$ makes training start exactly at the pretrained model**, and merging $W_0+\frac{\alpha}{r}BA$ makes inference free of extra latency.
- **NF4 is just "quantiles of a normal distribution."** Put codes where the weights are; it is the Chapter 6 bell curve plus a z-score-like rescale per block.
- **Quantization constants cost real memory**: 0.5 bits per parameter at block size 64, which double quantization cuts to 0.127.
- **QLoRA's trick is separation of roles**: storage in 4-bit, computation in 16-bit, learning only in the adapters.

## Common misunderstandings

- "LoRA is quantization." No. LoRA changes *what is trained*; quantization changes *how the frozen part is stored*. QLoRA combines both.
- "Rank $r$ means the model has rank $r$." No. $W_0$ keeps full rank; only the *update* $BA$ has rank at most $r$.
- "Low rank means low accuracy." The paper's results show rank 1-8 already works on the studied tasks, but it is an empirical finding, not a guarantee for every task.
- "4-bit training means gradients are 4-bit." No. Weights are stored in 4 bits, dequantized to BFloat16 for compute, and the trainable adapter weights and gradients are 16-bit.
- "NF4 is optimal for all weights." It is optimal (equal-mass bins) for *normally distributed* data; the paper argues real weights are close to normal and shows empirical gains over FP4 and Int4, but outliers still exist.

## Check your understanding

### Exercise 1 - Count the parameters

A layer has $d=4096$ and $k=4096$. How many trainable parameters does a LoRA update with $r=8$ have, and what fraction of the full $dk$ matrix is that?

<details><summary>Show solution</summary>

$r(d+k)=8\times(4096+4096)=65{,}536$. Full matrix: $4096^2=16{,}777{,}216$. Fraction $=65{,}536/16{,}777{,}216=1/256\approx0.39\%$. (Equivalently $2r/d=16/4096$.)

</details>

### Exercise 2 - The zero start

Why does LoRA initialize $B=0$ but $A$ random, and what would happen if both were zero?

<details><summary>Show solution</summary>

With $B=0$ the update $BA$ is zero, so training starts from the exact pretrained function. If both were zero, the gradient with respect to $B$ is proportional to $A$ (zero) and the gradient with respect to $A$ is proportional to $B$ (zero), so neither would ever move. With $A$ random and $B=0$, the gradient to $B$ is nonzero immediately, and after one step $B$ is nonzero, which then lets $A$ learn too.

</details>

### Exercise 3 - Merge by hand

With $W_0=\begin{pmatrix}1&0\\0&1\end{pmatrix}$, $B=\begin{pmatrix}1\\2\end{pmatrix}$, $A=\begin{pmatrix}3&-1\end{pmatrix}$, $\alpha/r=0.5$ and $x=(1,1)^\top$, compute $h$ unmerged and then merged.

<details><summary>Show solution</summary>

Unmerged: $Ax=3-1=2$; $0.5\cdot B\cdot2=(1,2)$; $W_0x=(1,1)$; $h=(2,3)$.
Merged: $BA=\begin{pmatrix}3&-1\\6&-2\end{pmatrix}$, times $0.5$ gives $\begin{pmatrix}1.5&-0.5\\3&-1\end{pmatrix}$, so $W=\begin{pmatrix}2.5&-0.5\\3&0\end{pmatrix}$ and $Wx=(2,3)$. Same.

</details>

### Exercise 4 - Quantile bins

For a standard normal, what is the probability mass of each of 16 equal-mass bins, and where is the cut point between the 8th and 9th bin? Use the symmetry of the normal (Chapter 6).

<details><summary>Show solution</summary>

Each bin has mass $1/16=0.0625$. The 8th/9th cut point is the 50% quantile, which is $0$. The outermost cut points are the $1/16=6.25\%$ and $15/16=93.75\%$ quantiles, which are about $\mp1.534$. So the central bins are narrow and the outer bins reach far into the tail - the opposite of a uniform grid.

</details>

### Exercise 5 - Double quantization

If the second-level constants use block size 128 instead of 256 (8-bit first-level constants, 32-bit second-level, weight block 64), what is the bits-per-parameter cost?

<details><summary>Show solution</summary>

$\frac{8}{64}+\frac{32}{64\cdot128}=0.125+0.00390625=0.12890625\approx0.129$ bits per parameter, slightly more than 0.127 for block size 256. The saving over the 0.5 baseline is $0.371$.

</details>

### Exercise 6 - Why not just quantize without adapters?

Name one thing QLoRA gets from the adapters that plain 4-bit quantization cannot.

<details><summary>Show solution</summary>

The ability to *learn* the task. A 4-bit model alone is frozen and slightly degraded from quantization error. The paper reports that adapter finetuning on top of the quantized model recovers the performance that quantization lost, so 4-bit QLoRA matches 16-bit LoRA on the tested setups.

</details>

## Source papers

- arXiv 2106.09685, *LoRA: Low-Rank Adaptation of Large Language Models*, Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. First submitted 17 Jun 2021; I read version v2 (16 Oct 2021).
- arXiv 2305.14314, *QLoRA: Efficient Finetuning of Quantized LLMs*, Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. Submitted 23 May 2023 (version v1 listed).

Read in this order: LoRA Section 4 (method), then Section 7.2 (the rank experiments); QLoRA Section 3 (NF4, double quantization, paged optimizers) and Appendix E (the exact NF4 values) and F (normality of weights). Notation note: I use the LoRA paper's $A$, $B$, $\alpha$, $r$; the QLoRA paper calls the pair $\mathbf L_1,\mathbf L_2$ with scale $s$. Not independently verified: the benchmark numbers (quoted, not reproduced). The constant $0.9677$ in my toy was checked against the bitsandbytes source [4] (see the note after Step 4).

## What's next

Chapter 57, *Speculative Decoding Explained: Draft Fast, Verify Once*, moves from making training cheap to making generation fast - and uses a Metropolis-like accept/reject rule (Chapter 24) with a proof that the output distribution does not change at all.

## References

[1] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *International Conference on Learning Representations (ICLR 2022)*. arXiv:2106.09685. <https://arxiv.org/abs/2106.09685>

[2] Aghajanyan, A., Gupta, S., Zettlemoyer, L. (2021). Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021)*. arXiv:2012.13255. <https://arxiv.org/abs/2012.13255>

[3] Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. arXiv:2305.14314. <https://arxiv.org/abs/2305.14314>

[4] bitsandbytes Foundation. bitsandbytes (software library), source file bitsandbytes/functional.py, function create_normal_map (accessed 29 December 2026). <https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py>
