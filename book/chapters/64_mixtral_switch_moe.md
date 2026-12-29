# Chapter 64: Mixture of Experts, the Classic Recipe - Switch Transformer and Mixtral

## ELI5 (the one-minute version)

Imagine a big hospital with eight specialist doctors. The old way of running it is "every patient sees every doctor", which is thorough, slow and absurdly expensive. The new way puts a receptionist at the door. She glances at each patient, picks the one or two doctors who suit them, and sends the patient only there. At the end of the visit the doctors' opinions are blended, with the more relevant doctor counting more.

The hospital can now employ many more doctors (a lot more knowledge in the building) while every single patient still costs the price of one or two consultations.

Two practical problems appear at once. First, the receptionist can get lazy and send everyone to the same famous doctor, whose waiting room overflows while the others sit idle. Second, every doctor's office has a fixed number of chairs, so when a crowd arrives some patients are turned away. The two papers in this chapter are, in large part, two answers to these problems: the **Switch Transformer** (send each patient to exactly one doctor, give every office a fixed number of chairs, and fine the receptionist when she is lopsided) and **Mixtral** (send each patient to two doctors, and publish the weights).

**What problem did the authors have?** Bigger language models are better, but a dense model pays for every parameter on every token. They wanted far more parameters without far more compute per token.

## Where the analogy breaks

The receptionist is a tiny learned network trained together with the doctors, not a human who knows medicine, and the doctors are not "the maths doctor" and "the poetry doctor". The Mixtral paper looked for topic specialisation (maths, biology, philosophy) and, in its own words, "surprisingly" found no obvious pattern by topic; the routing looked more syntactic than semantic [1]. Also, the choice is made again for every token at every layer, so one sentence visits many different doctors. Finally, in the hospital the unused doctors cost nothing; in a real machine all eight experts must sit in memory even if only two run, which is a cost the analogy hides.

## What you need first

- **Chapter 29 (Transformers and attention):** an MoE layer replaces the feed-forward block of a transformer block, so you must know where that block sits.
- **Chapter 7 (Expectation, variance, covariance):** the balancing loss is an expectation-like sum of fractions times probabilities.
- **Chapter 21 (Information theory):** softmax probabilities and why "uniform" is the most spread-out distribution.
- **Chapter 53 (DeepSeekMoE and DeepSeek-V3):** the modern descendant of this chapter; we compare against it at the end.
- **Chapter 52 (Multi-head Latent Attention):** it explains grouped-query attention and the KV cache, which matter for Mixtral's parameter counts.

## The backstory

A transformer block has two sub-blocks: attention (tokens exchange information) and a feed-forward network, the FFN (each token is processed alone). The FFN holds most of the parameters. Scaling laws had shown that bigger models are better, but in a dense model "bigger" means each token pays for every weight.

The idea of a sparsely gated mixture of experts predates both papers: the Switch paper [2] credits Shazeer et al. (2017) [3] with a natural-language MoE layer that routes a token to its top-$k$ experts, and GShard (Lepikhin et al., 2020) [4] with a transformer version. The Switch paper's own framing is that parameter count, "independent of total computation performed, is a separately important axis on which to scale" [2].

The Switch authors say MoE adoption was hindered by "complexity, communication costs, and training instability" [2]. Earlier MoE work conjectured that routing to more than one expert ($k>1$) was needed to get useful gradients to the router. The Switch paper contradicts this [2]: it routes to a **single** expert and says this preserves quality, cuts routing computation and "performs better". Its abstract says the design gives up to 7x pre-training speedups with the same computational resources on T5-Base and T5-Large based models, and pre-training of models up to a trillion parameters with a 4x speedup over T5-XXL [2].

Three years later Mixtral 8x7B (Mistral AI, 8 January 2024) made the idea mainstream because it was open: same architecture as Mistral 7B, but every FFN replaced by 8 experts and a top-2 router, released under Apache 2.0 [1].

## The core idea in plain words

An MoE layer has three parts:

```
token x --> [router] --> scores for n experts
                         keep the best K, ignore the rest
                         turn the K scores into weights (sum to 1)
        --> run ONLY those K experts on x
        --> output = weighted sum of the K expert outputs
```

The router and the experts are all trained together by ordinary backpropagation. Two numbers describe the layer: $n$, how many experts exist (this sets the **total** parameter count) and $K$, how many run per token (this sets the **active** parameter count and therefore the compute). Raise $n$ and keep $K$ fixed and you get a bigger model for the same per-token cost.

Switch uses $K=1$; Mixtral uses $K=2$. Everything else in the two papers is about making this idea behave: how to keep the experts evenly loaded, how to handle hardware that wants fixed shapes, and how to stay numerically stable.

{{diagram:64_moe_layer|The sparse MoE layer: a token goes through the router, Top-K keeps the best K experts, softmax turns their scores into weights, only those experts run, and their outputs are summed and added back to the residual stream. Tap any block.}}

### Walking through the diagram, layer by layer

1. **Token vector $x$.** One token's vector (size $d$; Mixtral has $d=4096$) arrives from the attention sub-block. It is sent two ways: into the router, and along the dashed path that skips the whole layer to the residual add. The layer treats every token independently.
2. **Router $W_g$.** One linear layer maps $x$ to $n$ numbers called logits, one per expert (Mixtral: $4096\times 8=32{,}768$ parameters, small next to the experts). A bigger logit means "this expert looks right for this token".
3. **Top-$K$.** Keep the $K$ largest logits and overwrite the rest by $-\infty$. This is a hard decision, and it is the moment that creates the compute saving: experts that did not survive will not be run at all.
4. **Softmax over the kept logits.** A softmax converts the surviving logits into gate values that sum to one. Entries at $-\infty$ become exactly 0, so this is a softmax over just $K$ numbers. The gates matter for learning: the loss reaches the router through them, even though which experts were chosen is a hard decision.
5. **The experts.** Each expert is an ordinary FFN with its own weights (in Mixtral a SwiGLU block). Only the chosen ones are evaluated. In the picture two are lit (experts 3 and 0 in the example) and six are idle.
6. **Weighted sum.** Each chosen expert's output is multiplied by its gate and the results are added, so the layer output is a blend of specialists.
7. **Residual add.** The layer output is added to the token vector that came along the skip path, like every sub-block of a transformer.
8. **Output.** The vector goes on to the next block.
9. **Load-balancing loss (training only).** On the left, a dashed path carries the router probabilities to the Switch auxiliary loss, which punishes lopsided routing. Mixtral's paper does not discuss it, so this block belongs to the Switch recipe.

**How the pieces fit together.** One token enters. The router scores all experts. Top-$K$ crops that to the few that matter, the softmax says how much each counts, those experts compute, and the blend is added to what the token already had. Next token, same procedure, possibly different experts. During training the balancing loss watches the router across the whole batch and pushes it to use all experts.

## The math, simplified

### The general MoE layer (Switch equations 1 and 2)

Notation is the Switch paper's [2]: $x$ a token representation, $N$ experts $\{E_i\}$, router weights $W_r$.

$$
\begin{aligned}
h(x) &= W_r\cdot x,\\
p_i(x) &= \frac{e^{h(x)_i}}{\sum_{j=1}^{N}e^{h(x)_j}},\\
y &= \sum_{i\in\mathcal T}p_i(x)\,E_i(x).
\end{aligned}
$$

Here $\mathcal T$ is the set of the top-$k$ expert indices. The paper writes the second line as its equation 1 and the third as equation 2.

**Reading it like a sentence:**

- $h(x)$ are the router logits (shape check: $W_r$ is $N\times d$, $x$ is $d$, so $h$ has $N$ entries).
- $p_i(x)$ is the probability the router gives expert $i$ for this token. The softmax makes them sum to 1.
- $y$ is the weighted combination of the selected experts. If you drop $p_i$ from the product, the router receives no gradient at all, because choosing the top-$k$ is a discrete step.
- The Switch idea is to take $\mathcal T$ to contain exactly one index ($k=1$). The gate $p_i(x)$ is then the single winning probability, **not** 1.

**In numbers.** Take four experts and logits $h=(2.0,\,1.5,\,0.0,\,0.0)$ for "cat". The exponentials are $7.389,\,4.482,\,1,\,1$, summing to $13.871$, so $p=(0.533,\,0.323,\,0.072,\,0.072)$. Top-1 picks expert 0 and the output is $0.533\cdot E_0(x)$. The router put only 53% behind its own choice, so the expert's output is scaled down by that much. Under top-2 we would blend experts 0 and 1.

### Mixtral's version (Mixtral Section 2.1)

Mixtral takes the softmax **after** keeping the top logits [1]:

$$
\begin{aligned}
G(x) &:= \mathrm{Softmax}\big(\mathrm{TopK}(x\cdot W_g)\big),\\
(\mathrm{TopK}(\ell))_i &:= \begin{cases}\ell_i & \text{if in top-}K,\\ -\infty & \text{else,}\end{cases}\\
y &= \sum_{i=0}^{n-1}\mathrm{Softmax}\big(\mathrm{Top2}(x\cdot W_g)\big)_i\cdot\mathrm{SwiGLU}_i(x).
\end{aligned}
$$

**Reading it like a sentence:**

- Rank the logits, keep the best $K$ (here 2), blank out the others with $-\infty$.
- A softmax over a vector containing $-\infty$ gives those entries probability 0 (because $e^{-\infty}=0$), so the weights live only on the survivors and sum to 1.
- This is the same as taking the usual softmax over all logits and then **renormalising** the two largest probabilities (checked in the script). So the two gates always sum to 1, whereas in Switch the single gate is an un-renormalised probability.
- Each expert is a SwiGLU feed-forward block; there is no capacity limit mentioned in the Mixtral paper, because it computes with variable-size batches (it mentions the Megablocks kernels, which handle "a variable number of tokens assigned to them" [1]).
- Units/shape check: $x\in\mathbb R^{d}$, $W_g\in\mathbb R^{d\times n}$, logits in $\mathbb R^{n}$, two nonzero gates, output in $\mathbb R^{d}$.

**In numbers.** Eight experts, logits $(2.1,-0.3,0.4,3.0,0.0,-1.0,1.2,0.1)$. The two largest are 3.0 (expert 3) and 2.1 (expert 0). Softmax over just these: $e^{3.0}=20.09$, $e^{2.1}=8.17$, total $28.26$, so gates $0.711$ and $0.289$. If $E_3(x)=(1,-2)$ and $E_0(x)=(3,0)$ then $y=0.711\cdot(1,-2)+0.289\cdot(3,0)=(1.578,-1.422)$. Check the equivalence: full softmax probabilities of experts 3 and 0 are in ratio $20.09:8.17$, and renormalising them gives the same $0.711,0.289$.

### Expert capacity (Switch equation 3)

Switch was built for TPUs, which need tensor shapes fixed at compile time. So the number of tokens each expert may process per batch is fixed in advance:

$$
\text{expert capacity}=\Big(\frac{\text{tokens per batch}}{\text{number of experts}}\Big)\times\text{capacity factor}.
$$

**Reading it like a sentence:**

- Tokens divided by experts is the fair share each expert would get if routing were perfectly even.
- The capacity factor ($CF$) is a safety margin on top. $CF=1.0$ gives each expert exactly its fair share; $CF=1.25$ gives 25% extra room.
- If more tokens choose an expert than it has room for, the extras are **dropped**: the paper says [2] "computation is skipped and the token representation is passed directly to the next layer through the residual connection".
- A high $CF$ wastes memory and compute on empty slots; a low one drops tokens. The paper says it found low dropped-token rates important for scaling, and that in its experiments dropped tokens were typically under 1% [2].
- The paper does not say how a fractional capacity is rounded, or which tokens survive an overflow; my script keeps the first arrivals and rounds down.

**In numbers (toy).** Take the sentence "the cat sat on the mat and purred": $T=8$ tokens and $N=4$ experts, so the fair share is $8/4=2$. Suppose the router sends five tokens (the, cat, sat, the, and) to expert 0, one each to experts 1, 2, 3.

| capacity factor | slots per expert | tokens dropped | slots wasted |
|---|---|---|---|
| 1.0 | 2 | 3 (sat, the, and) | 3 |
| 1.5 | 3 | 2 (the, and) | 6 |
| 2.0 | 4 | 1 (and) | 9 |

A bigger margin saves tokens but computes more empty slots.

**In numbers (real scale).** Switch-Base uses 128 experts (Table 9 of [2]). For an illustrative batch of 65,536 tokens (my own number) the fair share is $65{,}536/128=512$. With $CF=1.25$ the capacity is $640$ tokens per expert and $81{,}920$ slots in total, 25% more than the tokens present. Top-2 routing would need twice as many token-expert assignments, so for the same $CF$ Switch's per-expert batch is half of a top-2 model's, which is one of the three benefits the paper lists for $k=1$.

{{diagram:64_switch_capacity|The Switch capacity picture: tokens pick one expert each, every expert has a fixed number of slots, empty slots are wasted compute, and overflow tokens are dropped and carried by the residual. Tap a block.}}

### Walking through the capacity diagram

1. **Tokens in the batch.** The whole batch is routed together, because capacity is defined per batch ($T=8$ in the picture).
2. **Router: softmax then argmax.** Each token picks exactly one expert. The example batch is skewed: five of eight tokens prefer expert 0.
3. **Capacity.** The fair share (2 tokens) times the capacity factor (1.5) gives 3 slots per expert.
4. **Filled slots.** Expert 0 fills its three slots with the first three arrivals; experts 1, 2, 3 each take one token. Six of eight tokens will be processed.
5. **Empty (padding) slots.** Six of the 12 slots are empty, but because shapes are fixed they are computed anyway as zeros. That is the cost of $CF>1$.
6. **Overflow.** Expert 0 wanted five tokens and has three slots, so two overflow. Those tokens skip the experts.
7. **Gate-scaled output.** For kept tokens the expert output is multiplied by the router probability of the chosen expert.
8. **Residual.** Kept tokens get $x+p\,E(x)$; dropped ones get just $x$. The dashed path is why dropping is a soft failure.
9. **Auxiliary loss.** The router is trained to make overflow rare. This is the next formula.

### The load-balancing loss (Switch equations 4 to 6)

$$
\begin{aligned}
\text{loss} &= \alpha\cdot N\cdot\sum_{i=1}^{N}f_i\cdot P_i,\\
f_i &= \frac1T\sum_{x\in\mathcal B}\mathbb 1\{\arg\max p(x)=i\},\\
P_i &= \frac1T\sum_{x\in\mathcal B}p_i(x).
\end{aligned}
$$

**Reading it like a sentence:**

- $\mathcal B$ is the batch, $T$ its number of tokens, $N$ the number of experts.
- $f_i$ is the **fraction of tokens actually dispatched** to expert $i$ (a hard count of argmax decisions).
- $P_i$ is the **average router probability** given to expert $i$ (soft). The paper's footnote warns that $p_i(x)$ is per token and $P_i$ is the batch average.
- The sum $\sum f_iP_i$ is large when the same experts are both frequently chosen and strongly wanted.
- $N$ in front keeps the loss at the same size when you change the number of experts: under perfect balance $f_i=P_i=1/N$, so $\sum f_iP_i=1/N$ and $N\sum f_iP_i=1$.
- $\alpha$ is the strength. The paper used $\alpha=10^{-2}$ after sweeping from $10^{-1}$ to $10^{-5}$ in powers of ten [2]: large enough to balance the load quickly and small enough not to overwhelm the main cross-entropy loss.
- Remove the loss and the router drifts toward favouring a few experts; set $\alpha$ too large and balance beats language modelling.
- The paper says only $P$ is differentiable ($f$ comes from an argmax). So the gradient flows through $P_i$, scaled by $f_i$.

**In numbers (toy).** The 8-token example has $f=(5/8,1/8,1/8,1/8)=(0.625,0.125,0.125,0.125)$. Averaging the router probabilities over the tokens gives $P=(0.451,0.193,0.171,0.185)$. Then $\sum f_iP_i=0.625\cdot0.451+0.125\cdot(0.193+0.171+0.185)=0.2819+0.0686=0.3506$, and $N\sum f_iP_i=4\times0.3506=1.402$ against the perfectly balanced value 1.000. With $\alpha=0.01$ the extra loss is $0.014$.

**In numbers (training it).** In my toy script a 16-expert router with a skewed bias and 4,096 tokens starts at $N\sum fP=1.545$ and drops 36.0% of tokens at $CF=1.0$ (28.2% at 1.25, 7.0% at 2.0). After 400 plain gradient steps on the bias using the derivative derived below, the loss is $1.000$ and the drop rates are 1.8%, 0.0% and 0.0%. So balancing makes a low capacity factor affordable, which is exactly the point the paper makes about large models where memory is scarce.

## Derive it step by step

**Claim A.** If routing were perfectly "honest" ($f=P$), the loss is minimised exactly at uniform routing.

1. With $f=P$ the sum is $\sum_iP_i^2$, and $P$ is a probability vector: $\sum_iP_i=1$.
2. Expand a squared deviation from uniform: $\sum_i(P_i-\tfrac1N)^2=\sum_iP_i^2-\tfrac2N\sum_iP_i+N\cdot\tfrac1{N^2}$.
3. Substitute $\sum_iP_i=1$: this is $\sum_iP_i^2-\tfrac2N+\tfrac1N=\sum_iP_i^2-\tfrac1N$.
4. A sum of squares is $\ge0$, so $\sum_iP_i^2\ge\tfrac1N$, with equality only when every $P_i=1/N$.
5. Multiply by $N$: $N\sum_iP_i^2\ge1$, minimum 1 at uniform. That is the paper's statement that the loss "is minimized under a uniform distribution" [2].

**A caveat I checked.** The real $f$ is a hard argmax count, so it is not identical to $P$. With two experts, 75% of tokens routed to expert 1 with probabilities $(0.5^+,0.5^-)$ and 25% to expert 2 with probabilities $(0,1)$, we get $f=(0.75,0.25)$, $P=(0.375,0.625)$ and $N\sum f_iP_i=0.875<1$. So "the minimum is at uniform" is the clean idealised statement, and the loss works in practice because of its gradient, which is the next claim. (This is my own check, not a statement from the paper.)

**Claim B.** The gradient pushes probability from busy experts towards idle ones.

1. Treat $f$ as a constant (the argmax has zero gradient almost everywhere). Then $L=\alpha N\sum_if_iP_i$ and $\partial L/\partial P_i=\alpha Nf_i$: the busier the expert, the larger the penalty on raising its average probability.
2. $P_i=\tfrac1T\sum_xp_i(x)$, so $\partial P_i/\partial p_i(x)=1/T$.
3. For a softmax, $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$, where $z=h(x)$ are the logits.
4. Chain rule: $\dfrac{\partial L}{\partial z_j(x)}=\dfrac{\alpha N}{T}\sum_if_i\,p_i(\delta_{ij}-p_j)=\dfrac{\alpha N}{T}\,p_j\Big(f_j-\sum_if_ip_i\Big)$.
5. Read the bracket: it is positive when $f_j$ is above the (probability-weighted) average load and negative when below. Gradient descent lowers logit $j$ when expert $j$ is overloaded and raises it when under-used.

This is the formula the script uses to train the toy router. **Units check:** $L$ is dimensionless; each factor is a fraction or probability.

### Try to reconstruct it yourself

Without scrolling up: (a) write the three numbers $f$, $P$ and the loss for two experts if the router sends all four tokens to expert 1 with probability $0.8$ each; (b) what does the loss equal if the same router sent two tokens to each expert with probability $0.5$?

<details><summary>Show the answer</summary>

(a) $f=(1,0)$, $P=(0.8,0.2)$, $N\sum f_iP_i=2\cdot0.8=1.6$. (b) $f=(0.5,0.5)$, $P=(0.5,0.5)$, $2\cdot(0.25+0.25)=1.0$. The unbalanced router pays a 60% penalty over perfect balance.

</details>

### Making it stable (Switch Section 2.4)

Sparse models are harder to train than dense ones: the routing choices are discrete, and low precision hurts the router's softmax. The paper lists these fixes, with its own measurements [2]:

- **Selective precision.** Keep the whole model in bfloat16 but cast the **router's** internal computation to float32 and cast the result back before communication. The paper's Table 2 (a 32-expert model early in training): float32 everywhere reaches $-1.718$ at 1,160 examples/second; bfloat16 everywhere diverges ($-3.780$) at 1,390; selective precision gets $-1.716$ at 1,390.
- **Smaller initialisation.** Reduce the default initialisation scale by a factor of 10, which the paper says improves quality and lowers the chance of destabilised training.
- **Expert dropout.** For fine-tuning on small datasets the huge expert layers overfit. The paper increases dropout only inside the experts: a lower standard rate (0.1) at non-expert layers and a much larger one (0.4) at expert layers worked best on four smaller downstream tasks.

**In numbers.** Selective precision gives bf16 speed with float32 quality: $1390/1160=1.20$, i.e. 20% faster than the float32 baseline at the same quality, whereas plain bf16 is just as fast but diverges.

## A tiny worked example by hand

One token goes through a Mixtral-style layer with 4 experts and $K=2$ (small numbers). Logits $(1.0,\,0.0,\,2.0,\,-1.0)$.

1. Top-2 are experts 2 (2.0) and 0 (1.0). Others become $-\infty$.
2. Softmax over $(2.0,1.0)$: $e^{2}=7.389$, $e^{1}=2.718$, sum $10.107$. Gates $0.731$ and $0.269$.
3. Suppose $E_2(x)=(4,0)$ and $E_0(x)=(0,10)$. Then $y=0.731\cdot(4,0)+0.269\cdot(0,10)=(2.924,\,2.689)$.
4. With input $x=(1,1)$ the layer returns $x+y=(3.924,3.689)$.
5. Compute cost: 2 expert calls instead of 4.

Now the same router in Switch mode ($K=1$): softmax over all four logits gives $e^{1},e^{0},e^{2},e^{-1}=2.718,1,7.389,0.368$, sum $11.475$, so $p=(0.237,0.087,0.644,0.032)$. Expert 2 wins with gate $0.644$, and $y=0.644\cdot(4,0)=(2.576,0)$: one expert call, and the output is scaled down because the router was only 64% sure.

## What actually changed vs. before

| | Dense transformer | Top-2 MoE (GShard-like, Mixtral) | Switch (top-1) |
|---|---|---|---|
| Experts evaluated per token | the single FFN | 2 of $n$ | 1 of $N$ |
| Gate value | none | softmax over the 2 kept logits, sums to 1 | one probability, not renormalised |
| Per-expert batch at equal capacity factor | n/a | twice Switch's | half of top-2 |
| Capacity limit / dropping | none | not in Mixtral (variable-size batches) | yes, capacity factor |
| Balancing | none | not discussed in the Mixtral paper | auxiliary loss, $\alpha=10^{-2}$ |

What the Switch paper reports (its own measurements, not mine):

- In Table 1 of [2], with FLOPs matched to T5-Base, Switch-Base with $CF=1.25$ reaches $-1.553$ negative log perplexity after 100k steps at 910 examples/second, while T5-Large reaches $-1.550$ at 470 examples/second. T5-Base reaches $-1.731$ at 1,600 examples/second. So roughly T5-Large quality at about twice its throughput, in the paper's setup.
- Switch beats the top-2 MoE baseline at lower capacity factors (1.0 and 1.25), and with $CF=1.0$ it is $-1.561$ against MoE's $-1.572$.
- Switch-C has 1,571B parameters and uses 890B FLOPs per sequence, against T5-XXL's 11B parameters and 6.3T FLOPs per sequence (Table 9 of [2]). By my arithmetic that is $143\times$ the parameters for $0.14\times$ the FLOPs per sequence. Its architecture is different from T5-XXL (width, depth, experts at every layer), so this is not a clean one-variable comparison.

What the Mixtral paper [1] reports:

- Table 1 (architecture): $d=4096$, 32 layers, head dimension 128, hidden dimension 14,336, 32 heads, 8 key/value heads, context 32,768, vocabulary 32,000, 8 experts, top-2.
- "Each token has access to 47B parameters, but only uses 13B active parameters during inference."
- Table 2 (their re-evaluation, of [1]): Mixtral 8x7B against Llama 2 70B, MMLU $70.6$ versus $69.9$, GSM8K $74.4$ versus $69.6$, HumanEval $40.2$ versus $29.3$, MATH $28.4$ versus $13.8$. The paper says Mixtral matches or beats Llama 2 70B on most benchmarks with 5x fewer active parameters. (Llama 2 70B was better on some reading-comprehension benchmarks.)

### Active versus total parameters, with real numbers

This is my arithmetic from the paper's Table 1, to see where 47B and 13B come from.

- One SwiGLU expert has three weight matrices of size $d\times d_{\text{ff}}$: $3\times4096\times14336=176{,}160{,}768$ parameters.
- Eight experts per layer: $1{,}409{,}286{,}144$. Over 32 layers: $45.09$B.
- Attention per layer (32 query heads, 8 key/value heads, head dimension 128): $4096\cdot4096+2\cdot4096\cdot1024+4096\cdot4096=41{,}943{,}040$. Over 32 layers: $1.342$B.
- Embedding and output matrices (assuming they are untied, my assumption): $2\times32{,}000\times4096=0.262$B. Routers: about $1$M. Normalisation weights are tiny and ignored.
- **Total** $\approx46.70$B (the paper says 47B).
- **Active** (2 experts instead of 8): $32\cdot2\cdot176{,}160{,}768=11.27$B of experts, plus $1.342+0.262$B: $\approx12.88$B (the paper says 13B).

Real-world cost/benefit. At bf16 (2 bytes per parameter) the weights occupy about $93.4$ GB, and all of them must be resident because any token may need any expert. But a single token at batch size 1 only reads $\approx25.8$ GB of them, and arithmetic per token is about $2\times12.88$ GFLOPs versus $2\times70$ GFLOPs for Llama 2 70B, a factor of $5.4$. The paper itself says memory cost scales with the 47B total and warns that MoE layers are better suited to batched workloads, because with many tokens per batch all experts get work and arithmetic intensity rises [1].

## Run it yourself

```bash
python3 book/code/ch64_switch_mixtral.py
```

The script (numpy only, about 2 seconds) does six things:

1. the 8-token, 4-expert hand example: $f$, $P$, the loss $1.402$, and drops of 3, 2, 1 tokens at capacity factors 1.0, 1.5, 2.0;
2. checks that $N\sum P_i^2\ge1$ on 20,000 random $P$ for $N=4,8,64$ (the smallest values are $1.0011$, $1.048$, $1.742$, never below 1) and prints the two-expert caveat where the hard-$f$ loss reaches $0.875$;
3. trains a 16-expert toy router with the gradient derived above and prints loss and drop rates before and after;
4. implements a toy Mixtral layer (SwiGLU experts, softmax over the top-2 logits), asserts that softmax-over-top-2 equals renormalised full softmax, and that $K=n$ equals the dense softmax mixture (max difference $\approx10^{-16}$);
5. reproduces the 46.70B total and 12.88B active parameter counts from Table 1;
6. prints capacity arithmetic at Switch-Base scale.

Try changing $\alpha$ or the learning rate in part 3: too small and the drops stay high, too large and nothing but balance is learned (in a real model the language-modelling loss would suffer).

## Contrast with DeepSeekMoE (Chapter 53)

Chapter 53 covers what happened next. In the table, DeepSeek facts are taken from Chapter 53 (which read the V3 report), Switch and Mixtral facts from this chapter.

| | Switch | Mixtral | DeepSeek-V3 (Ch. 53) |
|---|---|---|---|
| Experts per layer | 128 (Switch-Base) to 2048 (Switch-C) | 8 | 1 shared + 256 routed |
| Active per token | 1 | 2 | 8 routed (+1 shared) |
| Gate | softmax probability | softmax over the top-2 logits | sigmoid affinity, then normalise among the selected |
| Balancing | auxiliary loss $\alpha N\sum f_iP_i$ | not discussed | bias on the selection score updated by the load (auxiliary-loss-free), plus a tiny sequence-wise loss |
| Shared expert | no | no | yes |

The progression is: few big experts, then many small ones plus an always-on shared expert, and then replacing the penalty-style loss (which injects gradients that fight language modelling) with a controller that nudges the routing without gradients.

## Why it matters / what to remember

- Sparse MoE decouples parameter count from per-token compute: total parameters grow with $n$, active parameters with $K$.
- Switch showed that routing to a single expert works, which simplifies routing and halves expert batch sizes.
- Fixed shapes force a capacity factor: too little drops tokens, too much computes empty slots.
- The auxiliary loss $\alpha N\sum f_iP_i$ equals 1 (times $\alpha$) at perfect balance and its gradient moves probability toward idle experts.
- Mixtral applies a softmax **after** top-2, so the gates always sum to 1, and its headline numbers are 47B total and 13B active.

## Common misunderstandings

- "An 8x7B model has 56B parameters." No: only the FFN is replicated, attention and embeddings are shared, which is why it is about 47B.
- "Active parameters mean it needs the memory of a 13B model." No: all experts must be in memory, so memory follows the total.
- "Experts specialise by topic." The Mixtral paper looked and saw no clear topical pattern; routing looked more syntactic.
- "Dropped tokens are lost." They continue on the residual path unchanged; only that layer's extra computation is skipped.
- "The auxiliary loss is minimised at uniform routing, full stop." That holds for the idealised $f=P$; with hard counts the argument is about its gradient.

## Check your understanding

**1.** A batch has 4,096 tokens and 16 experts. What is the expert capacity at $CF=1.25$, and how many slots exist in total?

<details><summary>Show solution</summary>

Fair share $4096/16=256$; capacity $256\times1.25=320$; total slots $16\times320=5{,}120$, which is 25% above the 4,096 tokens.

</details>

**2.** Logits are $(0.5,\,2.5,\,1.5,\,-1.0)$ and $K=2$ Mixtral routing is used. Give the gates.

<details><summary>Show solution</summary>

Top-2 are $2.5$ and $1.5$. $e^{1}=2.718$ (difference of 1): gates are $1/(1+e^{-1})=0.731$ and $0.269$.

</details>

**3.** Four experts, $f=(0.4,0.3,0.2,0.1)$, $P=(0.4,0.3,0.2,0.1)$. Compute $N\sum f_iP_i$ and compare with uniform.

<details><summary>Show solution</summary>

$\sum f_iP_i=0.16+0.09+0.04+0.01=0.30$, times 4 is $1.20$ versus $1.00$ at uniform: a 20% penalty.

</details>

**4.** Why must an MoE model keep all experts in memory even though only $K$ run per token?

<details><summary>Show solution</summary>

The router chooses per token, so over a batch any expert may be needed. You cannot know in advance which are idle, so memory follows total parameters while compute follows active ones.

</details>

**5.** Mixtral has 32 layers, 8 experts per layer of 176,160,768 parameters each. How many expert parameters does one token use across the whole network?

<details><summary>Show solution</summary>

$32\times2\times176{,}160{,}768=11{,}274{,}289{,}152\approx11.27$B (exactly 25% of the 45.09B expert parameters).

</details>

**6.** In Switch routing, can the single gate value be 1 even if the router is unsure? What does it equal?

<details><summary>Show solution</summary>

No. It is the softmax probability of the winning expert over all $N$ experts, e.g. $0.644$ in the worked example, so the expert output is scaled down when the router is unsure.

</details>

## Source papers

- arXiv 2101.03961, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity", William Fedus, Barret Zoph, Noam Shazeer. Submitted 11 January 2021; I read the arXiv HTML version (the abstract page lists v1 to v3). Equations 1 to 6 are in Section 2, Table 1 in Section 2.3, stability in Section 2.4, model sizes in Table 9.
- arXiv 2401.04088, "Mixtral of Experts", Mistral AI team (Albert Q. Jiang et al.). Submitted 8 January 2024, version 1. Section 2 for the architecture, Table 2 for benchmarks, Section 5 for routing analysis.

Read in this order: Switch Sections 2.1 and 2.2, then Mixtral Section 2.1 (one page), then Switch Section 2.4, then Chapter 53.

Not verified by me: benchmark numbers beyond those quoted from the tables (I did not rerun anything); how Switch rounds capacity and which tokens win when an expert overflows; whether Mixtral's training used any balancing loss (the paper does not say); the architectural claim that Mixtral uses untied embeddings (my parameter arithmetic assumes it).

## What's next

Chapter 65 stays inside the transformer block but moves from the feed-forward to the attention half: how to read fewer keys, from Longformer's sliding window to DeepSeek's Native Sparse Attention.

## References

[1] Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., et al. (2024). Mixtral of Experts. arXiv preprint arXiv:2401.04088 (v1 read). <https://arxiv.org/abs/2401.04088>

[2] Fedus, W., Zoph, B., Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research* 23, 1-40. arXiv:2101.03961. <https://arxiv.org/abs/2101.03961>

[3] Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., Dean, J. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. arXiv preprint arXiv:1701.06538. <https://arxiv.org/abs/1701.06538>

[4] Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., et al. (2020). GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. arXiv preprint arXiv:2006.16668. <https://arxiv.org/abs/2006.16668>
