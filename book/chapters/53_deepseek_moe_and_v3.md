# Chapter 53: DeepSeekMoE and DeepSeek-V3 - Experts, Balance and Multi-Token Prediction

## ELI5 (the one-minute version)

Picture a hospital with 256 specialist doctors. Every patient (a word, really) only ever sees a handful of them, so the hospital can employ a huge amount of expertise while each visit stays cheap. A receptionist decides which doctors each patient sees.

Two problems appear. First, some doctors become famous and are swamped, while others sit idle and never learn anything. Second, the usual cure, a rule that punishes the receptionist whenever the queues are uneven, makes the receptionist send patients to the wrong doctors just to keep queues even.

DeepSeek's cure is gentle: put a small **sticky note** on every doctor's door. If a doctor is overloaded, the note says "slightly less attractive", if idle, "slightly more attractive". The receptionist uses the notes only to *choose* doctors. The doctor's actual say in the final diagnosis is still based on how well the doctor fits the patient, not on the sticky note.

On top, every doctor in the hospital also has one **generalist** who sees everyone, so the specialists do not each have to relearn the basics. And during training the model is asked to guess not just the next word but also the one after, which gives it more to learn from at every position.

**What problem did the authors have?** How to train a huge, sparse model where each token activates only a small part of the network, without the experts becoming unbalanced and without balancing penalties hurting quality.

## The backstory

A dense transformer uses all its parameters for every token. A **Mixture-of-Experts (MoE)** layer replaces the single feed-forward network (FFN) by many small FFNs ("experts") and a router that picks a few per token. You get a large parameter count for the compute cost of a small model. DeepSeek-V3 has 671B total parameters, of which 37B are activated for each token (so roughly 5.5% are used; the arithmetic is mine, the two numbers are from the V3 abstract).

Classical MoE (GShard, Switch Transformer) has two known troubles:

- **Routing collapse.** The router can learn to love a few experts; the others never get trained. The V3 report refers to this (citing Shazeer et al., 2017) as routing collapse that also "diminish[es] computational efficiency in scenarios with expert parallelism".
- **The auxiliary-loss tax.** The standard fix adds a balance loss. The V3 report says "too large an auxiliary loss will impair the model performance" (citing Wang et al., 2024a).

DeepSeekMoE (Dai et al., 2024, cited by both reports) contributes two ideas: finer-grained experts and shared experts. V2 (arXiv 2405.04434) used them with softmax routing and three auxiliary losses; V3 (arXiv 2412.19437) swaps in sigmoid routing, a bias-based **auxiliary-loss-free** balancing strategy, and adds multi-token prediction.

## The core idea in plain words

```
token u_t ---> router: s_i = sigmoid(u_t . e_i) for each of N_r routed experts
                |
                |   choose top-K_r by (s_i + b_i)         <-- bias only for choosing
                v
   selected experts: gate g_i = s_i / sum(selected s)      <-- bias NOT used here
                |
output = u_t  +  (shared experts, always on)  +  sum g_i * Expert_i(u_t)

after every training step:  b_i -= gamma if expert i overloaded
                            b_i += gamma if expert i underloaded
```

Three ideas:

1. **Fine-grained plus shared experts.** Many small routed experts allow finer specialisation; a few always-on shared experts absorb common knowledge so routed experts need not duplicate it.
2. **Balance by steering, not by penalising.** The bias changes *who is chosen*, but is invisible to the gradient of the loss and to the gate value, so no gradient noise is added to the language-modelling objective.
3. **Predict further ahead.** Multi-token prediction (MTP) asks the model to also predict a token beyond the next one, giving denser training signals.

## The math, simplified

Notation follows the V3 report. $\mathbf u_t$ is the FFN input of token $t$, $N_s$ and $N_r$ the numbers of shared and routed experts, $K_r$ the number of activated routed experts, $\mathbf e_i$ the centroid vector of routed expert $i$.

### The layer output (V3 equations 12-15)

$$
\begin{aligned}
\mathbf h_t' &= \mathbf u_t+\sum_{i=1}^{N_s}\operatorname{FFN}^{(s)}_i(\mathbf u_t)+\sum_{i=1}^{N_r} g_{i,t}\operatorname{FFN}^{(r)}_i(\mathbf u_t),\\
g_{i,t} &= \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}},\\
g'_{i,t} &= \begin{cases} s_{i,t}, & s_{i,t}\in S_t,\\ 0, & \text{otherwise,}\end{cases}\\
S_t &= \operatorname{Topk}\big(\{s_{j,t}\mid 1\le j\le N_r\},K_r\big)\quad\text{(the top } K_r \text{ affinities)},\\
s_{i,t} &= \operatorname{Sigmoid}(\mathbf u_t^{T}\mathbf e_i).
\end{aligned}
$$

**Reading it like a sentence:**

- The first $\mathbf u_t$ is the residual connection: the layer adds its work to the input instead of replacing it.
- The shared experts $\operatorname{FFN}^{(s)}$ run on every token with weight 1. Remove them and the routed experts must each relearn common patterns.
- $s_{i,t}$ is the **affinity**: a number in $(0,1)$ saying how well token $t$ matches expert $i$. V2 used a softmax over experts (eq. 22 there); V3 uses a sigmoid per expert, so the affinities do not compete inside the normaliser.
- $g'_{i,t}$ keeps the affinity only for the top $K_r$ experts, zero elsewhere. That is the sparsity.
- $g_{i,t}$ renormalises the kept affinities so the gates sum to one. V3 says "applies a normalization among all selected affinity scores". With sigmoid scores this step matters: without it the gate total would swing with the raw scores.

### Auxiliary-loss-free balancing (V3 equation 16 and text)

$$
g'_{i,t}=\begin{cases} s_{i,t}, & s_{i,t}+b_i\in\operatorname{Topk}(\{s_{j,t}+b_j\mid 1\le j\le N_r\},K_r),\\ 0, & \text{otherwise.}\end{cases}
$$

**Reading it like a sentence:**

- Each routed expert carries a bias $b_i$ that is added to its affinity *only* when ranking experts for the top-$K_r$ selection.
- The value that multiplies the expert's output is still the raw $s_{i,t}$ (then normalised). The paper: "the bias term is only used for routing".
- The update rule is in words in the paper: at the end of each step, monitor expert load over the whole batch; "decrease the bias term by $\gamma$ if its corresponding expert is overloaded, and increase it by $\gamma$ if its corresponding expert is underloaded". $\gamma$ is "the bias update speed".
- Written as a formula (my notation): $b_i\leftarrow b_i-\gamma$ if $\text{load}_i>\overline{\text{load}}$, and $b_i\leftarrow b_i+\gamma$ if $\text{load}_i<\overline{\text{load}}$. The paper does not spell out the exact threshold for "overloaded", I use the mean load, which is the natural reading.
- If $\gamma$ is too large the routing jitters; if it is $0$ no balancing happens. V3 reports $\gamma=0.001$ for the first 14.3T tokens and $0.0$ for the remaining 500B.
- The bias is a controller, not a learned parameter: it receives no gradient from the loss.

### Complementary sequence-wise balance loss (V3 equations 17-20)

$$
\begin{aligned}
\mathcal L_{\mathrm{Bal}} &= \alpha\sum_{i=1}^{N_r} f_iP_i,\\
f_i &= \frac{N_r}{K_rT}\sum_{t=1}^{T}\mathbb 1\big(s_{i,t}\in\operatorname{Topk}(\{s_{j,t}\},K_r)\big),\\
s'_{i,t} &= \frac{s_{i,t}}{\sum_{j=1}^{N_r}s_{j,t}},\\
P_i &= \frac1T\sum_{t=1}^{T}s'_{i,t}.
\end{aligned}
$$

**Reading it like a sentence:**

- $T$ is the number of tokens in *one sequence*. This loss looks at a single sequence, not the whole batch.
- $f_i$ is the fraction of that sequence's routing slots that landed on expert $i$, scaled so that perfect balance gives $f_i=1$.
- $P_i$ is the average normalised affinity for expert $i$ over the sequence: how much the router *wants* it.
- The product $f_iP_i$ is large only if the expert is both often chosen and strongly wanted, and the sum is smallest (value 1) when both are spread evenly. Because $f_i$ is a hard count, the gradient flows through $P_i$.
- $\alpha$ is "extremely small": V3 sets $\alpha=0.0001$ "just to avoid extreme imbalance within any single sequence". Set $\alpha=0$ and you rely on the bias alone, which balances whole batches but not each sequence.
- It has the same $f_iP_i$ shape as the V2 expert-level balance loss (V2 eqs. 23-25); V3 normalises the affinities in $P_i$ because they come from sigmoids.

### Multi-token prediction (V3 equations 21-25)

With depth $D$, there are $D$ sequential modules. Module $k$ combines the previous depth's representation with the embedding of a future token, then runs one Transformer block and a shared output head:

$$
\begin{aligned}
\mathbf h_i'^{\,k} &= M_k\big[\operatorname{RMSNorm}(\mathbf h_i^{k-1});\operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\big],\\
\mathbf h^{k}_{1:T-k} &= \operatorname{TRM}_k\big(\mathbf h'^{\,k}_{1:T-k}\big),\\
P^{k}_{i+k+1} &= \operatorname{OutHead}(\mathbf h_i^{k}).
\end{aligned}
$$

and the training loss is

$$
\begin{aligned}
\mathcal L^{k}_{\mathrm{MTP}} &= -\frac1T\sum_{i=2+k}^{T+1}\log P^{k}_i[t_i],\\
\mathcal L_{\mathrm{MTP}} &= \frac{\lambda}{D}\sum_{k=1}^{D}\mathcal L^{k}_{\mathrm{MTP}}.
\end{aligned}
$$

**Reading it like a sentence:**

- $M_k\in\mathbb R^{d\times2d}$ glues two things: "what I already know at this position" ($\mathbf h^{k-1}_i$) and "the token that sits $k$ places ahead" ($\operatorname{Emb}(t_{i+k})$). Feeding the true token in keeps the **causal chain** intact at each depth. The paper contrasts this with Gloeckle et al. (2024), who predict $D$ additional tokens in parallel with independent output heads; V3 predicts them sequentially and keeps the complete causal chain at each depth.
- The embedding layer and output head are shared with the main model. Only the Transformer block $\operatorname{TRM}_k$ and the matrix $M_k$ are new.
- $\mathcal L^k_{\mathrm{MTP}}$ is an ordinary cross-entropy against the ground-truth token at depth $k$.
- $\lambda/D$ averages over depths and weights the extra loss relative to the main next-token loss. V3 uses $D=1$ and $\lambda=0.3$ for the first 10T tokens, then $0.1$ for the remaining 4.8T.
- At inference the MTP modules can simply be discarded: the main model works on its own. They can also be reused for speculative decoding.

## A tiny worked example by hand

**Routing with and without the bias.** Four routed experts, $K_r=2$, affinities $s=(0.9,\,0.6,\,0.3,\,0.8)$.

- No bias: top two are experts 1 and 4 (0.9 and 0.8). Normalised gates: $0.9/1.7=0.5294$ and $0.8/1.7=0.4706$.
- Suppose expert 1 is overloaded and has accumulated $b_1=-0.35$. Ranking scores: $s+b=(0.55,\,0.6,\,0.3,\,0.8)$. Top two are now experts 4 and 2.
- Gates still come from the raw affinities: $0.8/(0.8+0.6)=0.5714$ for expert 4 and $0.6/1.4=0.4286$ for expert 2.

So the bias moved one token off a busy expert, while the numbers multiplying the outputs are still honest affinities.

**A bias update step.** Loads on four experts in one step: $(60,20,10,10)$ tokens, mean $25$. With $\gamma=0.001$: expert 1 is overloaded and gets $-0.001$; the other three are underloaded and get $+0.001$ each.

**The sequence-wise loss.** Four experts, $K_r=2$, three tokens with affinities $(0.9,0.8,0.1,0.2)$, $(0.7,0.9,0.2,0.1)$, $(0.8,0.6,0.3,0.2)$. Experts 1 and 2 are selected every time, experts 3 and 4 never. Then $f=\frac{4}{2\cdot3}(3,3,0,0)=(2,2,0,0)$. Normalised affinities average to $P=(0.4132,0.3965,0.1044,0.0860)$, so $\sum_if_iP_i=2\cdot0.4132+2\cdot0.3965=1.6193$, against the perfectly balanced value of $1$. With $\alpha=0.0001$ the loss is $0.000162$: tiny by design.

**MTP bookkeeping.** With $T=6$ and one extra depth ($k=1$), $\mathcal L^1$ has $T+1-(2+1)+1=5$ terms (positions $3,\dots,7$), divided by $T=6$ per the paper's formula. With $D=2$, $\lambda=0.3$, $\mathcal L^1=2.0$ and $\mathcal L^2=3.0$: $\mathcal L_{\mathrm{MTP}}=\frac{0.3}{2}\cdot5=0.75$.

## What actually changed vs. before

| | DeepSeek-V2 | DeepSeek-V3 |
|---|---|---|
| Experts per MoE layer | 2 shared + 160 routed, 6 routed active | 1 shared + 256 routed, 8 routed active, each token to at most 4 nodes |
| Layers with MoE | all except the first | all except the first three |
| Affinity | softmax | sigmoid, then normalise the selected ones |
| Balancing | three auxiliary losses (expert, device, communication) | bias updates plus a tiny sequence-wise loss ($\alpha=0.0001$) |
| Token dropping | device-level dropping in training | none, in training or inference |
| Extra objective | none | multi-token prediction, depth $D=1$ |
| Total / active params | 236B / 21B | 671B / 37B |

Reported results (all from the V3 report, I did not reproduce them):

- Auxiliary-loss-free balancing "consistently achieves better model performance on most of the evaluation benchmarks" than a purely auxiliary-loss baseline, in ablations at 15.7B and 228.7B total parameters.
- A batch-wise auxiliary loss reaches similar quality to the bias method: validation loss $2.253$ for both on 1B MoE models, versus $2.258$ for a sequence-wise loss; at 3B, $2.080$ for both versus $2.085$. The authors read this as the benefit coming from the batch-wise (more flexible) balancing scope rather than from the bias trick as such. The authors also name efficiency risks of batch-wise balancing (imbalance inside certain sequences or small batches, and domain shift at inference) and describe mitigations.
- MTP "consistently enhances the model performance on most of the evaluation benchmarks" in ablations with a 1-depth module on 15.7B and 228.7B baselines, at identical inference cost since the module is dropped.
- Speculative decoding with the MTP module: the report gives an acceptance rate of the second token between 85% and 90% and a "1.8 times TPS" speed-up (stated as their evaluation).
- Total cost: 2.788M H800 GPU hours for the full training, on 14.8T tokens.

### FP8 training, briefly

V3 trains mostly in 8-bit floating point. What I verified in Section 3.3:

- The three matrix multiplications of each linear layer (forward, activation gradient, weight gradient) run in FP8; embeddings, the output head, MoE gating, normalisation and attention operators stay in BF16 or FP32.
- Scales are per $1\times128$ tile for activations and $128\times128$ block for weights, to cope with outliers.
- Partial sums are promoted to FP32 accumulators every $N_C=128$ elements because the Hopper tensor-core accumulation keeps limited precision (they report a maximum relative error near 2% for a $K=4096$ test).
- They use the E4M3 format on all tensors.
- On two model scales trained for about 1T tokens they report the relative loss error versus BF16 "consistently below 0.25%".

## Run it yourself

```bash
python3 book/code/ch53_moe_routing.py
```

The numpy-only script builds a toy router with 16 routed experts, $K_r=4$, sigmoid affinities and normalised gates, and tokens that all prefer similar experts.

1. Without balancing: tokens per expert range from 142 to 1054 (mean 512), max over mean $2.06$.
2. With the bias rule ($\gamma=0.01$, a larger step than the paper's because the toy is tiny): max over mean falls to about $1.24$ after 25 steps and hovers near $1.1$ later. Biases come out strongly negatively correlated with the original popularity ($-0.92$).
3. It checks that gates sum to 1 and that the bias changes which experts are chosen (about 80% of the tokens' expert sets change) without entering the gate value.
4. It reproduces the hand numbers for the sequence-wise loss ($1.6193$) and shows the MTP term count.

Experiment: set `gamma = 0.1` and watch the jitter grow; set it to `0` and nothing balances.

## Why it matters / what to remember

- Sparse MoE gets a big model for a small per-token compute budget, but needs balanced routing.
- Fine-grained routed experts plus shared experts separate "common" from "specialised" knowledge.
- The V3 trick: add a bias to the *ranking only*, nudge it by $\pm\gamma$ from observed load, never differentiate through it.
- A tiny sequence-wise loss is kept as a safety net, and MTP adds extra training signal at no inference cost.
- Several V3 gains are reported ablations; note the paper's own batch-wise-loss comparison before crediting the bias alone.

## Common misunderstandings

- "Auxiliary-loss-free means no balance loss at all." V3 still has a sequence-wise loss, with $\alpha=0.0001$.
- "The bias changes the gate weights." No, the gate values come from the unbiased affinities.
- "Sigmoid routing is just softmax in disguise." Sigmoid scores do not sum to one; that is why V3 normalises over the selected experts.
- "MTP makes inference faster by itself." The modules are discarded at inference by default; speculative decoding is an optional reuse.
- "FP8 means everything is 8-bit." Several components are explicitly kept in BF16/FP32, and master weights and gradients stay in FP32.

## Check your understanding

**1.** Affinities are $(0.9,0.6,0.3,0.8)$, $K_r=2$, bias $b=(-0.35,0,0,0)$. Which experts are chosen and what are the gate values?

<details><summary>Show solution</summary>

Ranking scores $s+b=(0.55,0.6,0.3,0.8)$, so experts 4 and 2 win. Gates use raw $s$: $0.8/1.4=0.5714$ and $0.6/1.4=0.4286$.

</details>

**2.** Loads are $(60,20,10,10)$ and $\gamma=0.001$. Give the new biases (starting from zero).

<details><summary>Show solution</summary>

The mean is $25$. Expert 1 is overloaded: $-0.001$. The others are underloaded: $+0.001$. New bias $=(-0.001,0.001,0.001,0.001)$.

</details>

**3.** Why is the bias not used when computing the gate value?

<details><summary>Show solution</summary>

The bias exists to steer selection toward idle experts. If it also scaled outputs it would distort the model's computation and add a balance-motivated term to the function the loss optimises. The paper says it "is only used for routing".

</details>

**4.** With $D=2$, $\lambda=0.3$, $\mathcal L^1=2.0$ and $\mathcal L^2=3.0$, compute $\mathcal L_{\mathrm{MTP}}$.

<details><summary>Show solution</summary>

$\frac{0.3}{2}(2.0+3.0)=0.75$.

</details>

**5.** What fraction of routed experts is active per token in V3, and which extra expert is always active?

<details><summary>Show solution</summary>

$8/256=1/32=3.125\%$ of routed experts, plus the one shared expert (so 9 expert FFNs per token).

</details>

**6.** Why might a pure bias controller leave some sequences badly unbalanced?

<details><summary>Show solution</summary>

The bias is updated from loads over a whole training batch, so it balances the batch on average. A single sequence from one domain can still hit the same few experts. The small sequence-wise loss ($\alpha=0.0001$) is there to prevent extreme imbalance inside one sequence.

</details>

## Source papers

- arXiv 2412.19437, "DeepSeek-V3 Technical Report" (DeepSeek-AI), submitted 27 Dec 2024, read version 2 (18 Feb 2025). Architecture: Section 2.1.2 (routing and balancing) and 2.2 (MTP); FP8: Section 3.3; hyperparameters: Section 4.2; ablations: Section 4.5; speculative-decoding remark: Section 5.4.3.
- arXiv 2405.04434, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (DeepSeek-AI), submitted 7 May 2024, read version 5 (19 Jun 2024). DeepSeekMoE layer and the three balance losses: Section 2.2.

Read in this order: V2 Section 2.2 (the baseline design), then V3 2.1.2, then V3 2.2, then Section 4.5 for the ablations, and last Section 3.3 on FP8.

Not verified by me: the benchmark tables themselves, the original DeepSeekMoE paper (Dai et al., 2024) and the cited auxiliary-loss-free balancing paper (Wang et al., 2024a).

## What's next

Chapter 52 covered the attention half of this architecture. For the training objectives that sit on top of such models, see Chapter 39 (reinforcement learning with verifiable rewards).
