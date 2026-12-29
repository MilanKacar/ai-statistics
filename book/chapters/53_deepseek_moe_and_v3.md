# Chapter 53: DeepSeekMoE and DeepSeek-V3 - Experts, Balance and Multi-Token Prediction

## ELI5 (the one-minute version)

Picture a hospital with 256 specialist doctors. Every patient (a word, really) only ever sees a handful of them, so the hospital can employ a huge amount of expertise while each visit stays cheap. A receptionist decides which doctors each patient sees.

Two problems appear. First, some doctors become famous and are swamped, while others sit idle and never learn anything. Second, the usual cure, a rule that punishes the receptionist whenever the queues are uneven, makes the receptionist send patients to the wrong doctors just to keep queues even.

DeepSeek's cure is gentle: put a small **sticky note** on every doctor's door. If a doctor is overloaded, the note says "slightly less attractive", if idle, "slightly more attractive". The receptionist uses the notes only to *choose* doctors. The doctor's actual say in the final diagnosis is still based on how well the doctor fits the patient, not on the sticky note.

On top, every doctor in the hospital also has one **generalist** who sees everyone, so the specialists do not each have to relearn the basics. And during training the model is asked to guess not just the next word but also the one after, which gives it more to learn from at every position.

**What problem did the authors have?** How to train a huge, sparse model where each token activates only a small part of the network, without the experts becoming unbalanced and without balancing penalties hurting quality.

## Where the analogy breaks

The hospital picture gets the sparsity right: a token only ever meets a few experts. What it hides is that "experts" are not human specialties chosen in advance. They are small neural networks that start identical in kind and become specialised only through training, and what they specialise in (a topic, a syntax pattern, a language) is learned, not assigned. The sticky notes are also not learned by the loss: they are changed by a simple counting rule after every step. And the "generalist who sees everyone" is not a person on top of the pyramid but one more expert FFN whose output is simply added to the others.

## What you need first

- **Feed-forward layers and the transformer block** (Chapter 29 and Chapter 25): the MoE layer replaces the FFN inside the block, the attention half is unchanged (Chapter 52).
- **Softmax versus sigmoid** (Chapter 21 for softmax and cross-entropy): the router scores each expert; softmax makes scores compete, sigmoid does not.
- **Covariance and expectation** (Chapter 7): the balance loss turns out to be $1+N\cdot\text{Cov}$ and the derivation below uses it.
- **Cross-entropy as a loss** (Chapter 21 and Chapter 10): the multi-token objective is a cross-entropy at each depth.
- **Multi-head Latent Attention** (Chapter 52): the block diagram below reuses it as a black box.

## The backstory

A dense transformer uses all its parameters for every token. A **Mixture-of-Experts (MoE)** layer replaces the single feed-forward network (FFN) by many small FFNs ("experts") and a router that picks a few per token. You get a large parameter count for the compute cost of a small model. DeepSeek-V3 has 671B total parameters, of which 37B are activated for each token (so roughly 5.5% are used; the arithmetic is mine, the two numbers are from the V3 abstract [1]).

Classical MoE (GShard [2], Switch Transformer [3]) has two known troubles:

- **Routing collapse.** The router can learn to love a few experts; the others never get trained. The V3 report refers to this (citing Shazeer et al., 2017 [4]) as routing collapse that also "diminish[es] computational efficiency in scenarios with expert parallelism" [1].
- **The auxiliary-loss tax.** The standard fix adds a balance loss. The V3 report says "too large an auxiliary loss will impair the model performance" [1] (citing Wang et al., 2024a [5]).

DeepSeekMoE (Dai et al., 2024 [6], cited by both reports) contributes two ideas: finer-grained experts (Section 3.1 of [6]) and shared experts (Section 3.2 of [6]). V2 (arXiv 2405.04434) [7] used them with softmax routing and three auxiliary losses; V3 (arXiv 2412.19437) [1] swaps in sigmoid routing, a bias-based **auxiliary-loss-free** balancing strategy [5], and adds multi-token prediction.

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

## The full picture, one DeepSeek-V3 block

{{diagram:53_v3_block|One DeepSeek-V3 Transformer block, stacked N times between the embedding and the output head. Click a box for shapes, formula and numeric example.}}

## Walking through the diagram, layer by layer

Click the boxes while you read; "paper config" means values in the DeepSeek-V3 report.

1. **Input tokens.** The text is cut into integer ids. Training sequences are at most 4K tokens long in pre-training.
2. **Embedding.** A lookup table turns each id into a vector of $d=7168$ numbers, giving a table of shape $(T,d)$. The same table is used by the multi-token-prediction module.
3. **RMSNorm (before attention).** Rescales each vector to unit typical size. The report mentions RMSNorm operations and extra RMSNorms after the compressed latents; the exact pre-norm placement is drawn in its figure, which I could not check in the text version.
4. **Multi-head Latent Attention.** Tokens exchange information; per token it stores a 512-number latent and a 64-number RoPE key (Chapter 52).
5. **Residual add.** The attention output is added to the block input, so the layer only has to learn a correction (dashed skip path).
6. **RMSNorm (before the MoE layer).** Same operation on the updated stream. Its output goes to two places at once: the router and all experts.
7. **Router.** For each token it computes one sigmoid score per routed expert ($N_r=256$ in V3) and selects the $K_r=8$ best after adding the bias. It outputs which experts run and the raw scores that become gates.
8. **Bias $b_i$.** One number per routed expert, added to the score only for the ranking. It is nudged by $\pm\gamma$ after each training step. It never touches the gate value.
9. **Shared expert.** One feed-forward network (V3 has one shared expert) that every token goes through. It stores knowledge useful for everything.
10. **Routed experts.** The selected 8 of 256 feed-forward networks run on the token; the others do nothing for this token, which is where the compute saving comes from.
11. **Gate-weighted sum.** Each selected routed expert's output is multiplied by its normalised gate and added to the shared expert output.
12. **Residual add.** The result is added to the stream (dashed skip path). The first three layers of the 61 use a dense FFN instead of this MoE branch.
13. **Output head.** After the last layer, a linear map plus softmax gives next-token probabilities. It is shared with the MTP module.

**How the pieces fit together.** One token enters as an id, becomes a vector, and passes 61 times through the same pattern: normalise, attend (with a compact memory), add; normalise, get routed to 8 specialists plus the always-on generalist, blend their answers with gates, add. At the end the head turns the vector into next-token probabilities. During training, after each step, the router's bias is nudged so that no expert is overloaded, and an extra module (second diagram) asks the model to also predict one token further.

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
- $s_{i,t}$ is the **affinity**: a number in $(0,1)$ saying how well token $t$ matches expert $i$. V2 used a softmax over experts (eq. 22 there [7]); V3 uses a sigmoid per expert [1], so the affinities do not compete inside the normaliser.
- $g'_{i,t}$ keeps the affinity only for the top $K_r$ experts, zero elsewhere. That is the sparsity.
- $g_{i,t}$ renormalises the kept affinities so the gates sum to one. V3 says "applies a normalization among all selected affinity scores" [1]. With sigmoid scores this step matters: without it the gate total would swing with the raw scores.

**In numbers.** Four experts, $K_r=2$, token scores $\mathbf u^T\mathbf e=(2,0.5,-1,1.5)$. Sigmoids: $s=(0.8808,\,0.6225,\,0.2689,\,0.8176)$. Top two: experts 1 and 4. Gates: $0.8808/(0.8808+0.8176)=0.5186$ and $0.8176/1.6984=0.4814$. The layer output is $\mathbf u+\text{shared}(\mathbf u)+0.5186\,\text{FFN}_1(\mathbf u)+0.4814\,\text{FFN}_4(\mathbf u)$. Real scale (paper config): $N_r=256$, $K_r=8$, so $8/256=3.125\%$ of routed experts run per token. If an expert is a three-matrix gated FFN with width $7168$ and intermediate size $2048$ (my assumption), it has $3\cdot7168\cdot2048=44{,}040{,}192$ weights; a layer holds $256\cdot44.04\text{M}=11.27$B routed weights and a token touches $352$M of them. Over the 58 MoE layers that makes $\approx654$B routed weights, consistent with the reported 671B total; the 9 expert FFNs a token uses (8 routed plus 1 shared) in 58 layers are $\approx23$B, and the reported 37B active parameters would also include attention, the three dense layers, the embedding and head (breakdown not in the text I read). **Shape check:** $\mathbf e_i\in\mathbb R^{7168}$, scores $\in\mathbb R^{256}$.

### Auxiliary-loss-free balancing (V3 equation 16 and text)

$$
g'_{i,t}=\begin{cases} s_{i,t}, & s_{i,t}+b_i\in\operatorname{Topk}(\{s_{j,t}+b_j\mid 1\le j\le N_r\},K_r),\\ 0, & \text{otherwise.}\end{cases}
$$

**Reading it like a sentence:**

- Each routed expert carries a bias $b_i$ that is added to its affinity *only* when ranking experts for the top-$K_r$ selection.
- The value that multiplies the expert's output is still the raw $s_{i,t}$ (then normalised). The paper: "the bias term is only used for routing" [1].
- The update rule is in words in the paper: at the end of each step, monitor expert load over the whole batch; "decrease the bias term by $\gamma$ if its corresponding expert is overloaded, and increase it by $\gamma$ if its corresponding expert is underloaded". $\gamma$ is "the bias update speed" [1].
- Written as a formula (my notation): $b_i\leftarrow b_i-\gamma$ if $\text{load}_i>\overline{\text{load}}$, and $b_i\leftarrow b_i+\gamma$ if $\text{load}_i<\overline{\text{load}}$. The paper does not spell out the exact threshold for "overloaded", I use the mean load, which is the natural reading.
- If $\gamma$ is too large the routing jitters; if it is $0$ no balancing happens. V3 reports $\gamma=0.001$ for the first 14.3T tokens and $0.0$ for the remaining 500B [1].
- The bias is a controller, not a learned parameter: it receives no gradient from the loss.

**In numbers.** Scores $s=(0.9,0.6,0.3,0.8)$ with bias $b=(-0.35,0,0,0)$ rank as $(0.55,0.6,0.3,0.8)$, so experts 4 and 2 are chosen (not 1 and 4) and the gates are $0.8/1.4=0.5714$ and $0.6/1.4=0.4286$. With $\gamma=0.001$ it takes 100 steps of the same sign to move a bias by $0.1$, so the controller is slow and smooth. After a step with loads $(60,20,10,10)$ (mean 25) the biases become $(-0.001,+0.001,+0.001,+0.001)$. Real-scale: in the paper's setting, if the batch is 15360 sequences of 4096 tokens (my assumption that the batch size counts sequences), that is $62{,}914{,}560$ tokens, and perfect balance means each expert receives $1{,}966{,}080$ routed token slots per MoE layer per step. The bias update looks at those counts once per step.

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
- $\alpha$ is "extremely small": V3 sets $\alpha=0.0001$ "just to avoid extreme imbalance within any single sequence" [1]. Set $\alpha=0$ and you rely on the bias alone, which balances whole batches but not each sequence.
- It has the same $f_iP_i$ shape as the V2 expert-level balance loss (V2 eqs. 23-25 [7]); V3 normalises the affinities in $P_i$ because they come from sigmoids.




**In numbers.** One sequence of 4096 tokens, $K_r=8$, $N_r=256$: perfect balance means each expert is chosen $4096\cdot8/256=128$ times and $f_i=1$. An expert chosen $512$ times has $f_i=\frac{256}{8\cdot4096}\cdot512=4$. In the toy of the worked example below the loss is $1.6193$ against the balanced value $1$, and multiplying by $\alpha=0.0001$ gives $0.000162$: the penalty is tiny in absolute terms because its job is only to stop extreme cases. **Shape check:** $f,P\in\mathbb R^{N_r}$; $\sum_if_i=N_r$ and $\sum_iP_i=1$.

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

- $M_k\in\mathbb R^{d\times2d}$ glues two things: "what I already know at this position" ($\mathbf h^{k-1}_i$) and "the token that sits $k$ places ahead" ($\operatorname{Emb}(t_{i+k})$). Feeding the true token in keeps the **causal chain** intact at each depth. The paper contrasts this with Gloeckle et al. (2024) [8], who predict $D$ additional tokens in parallel with independent output heads; V3 predicts them sequentially and keeps the complete causal chain at each depth.
- The embedding layer and output head are shared with the main model. Only the Transformer block $\operatorname{TRM}_k$ and the matrix $M_k$ are new.
- $\mathcal L^k_{\mathrm{MTP}}$ is an ordinary cross-entropy against the ground-truth token at depth $k$.
- $\lambda/D$ averages over depths and weights the extra loss relative to the main next-token loss. V3 uses $D=1$ and $\lambda=0.3$ for the first 10T tokens, then $0.1$ for the remaining 4.8T [1].
- At inference the MTP modules can simply be discarded: the main model works on its own. They can also be reused for speculative decoding.

**In numbers.** Sentence "the cat sat on mat", $t_1..t_5$ = the, cat, sat, on, mat, depth $k=1$. At position $i=2$ ("cat") the main model predicts $t_3$ = "sat". The MTP module takes $\mathbf h_2^{0}$ and $\operatorname{Emb}(t_3)$ = "sat", and must predict $t_4$ = "on". If the main model gives "sat" probability $0.5$ its loss is $-\ln0.5=0.693$; if the module gives "on" probability $0.25$ then $\mathcal L^1=-\ln0.25=1.386$ (before averaging over positions) and $\mathcal L_{\text{MTP}}=0.3\cdot1.386=0.416$. The combined toy loss is $0.693+0.416=1.109$ (my addition; the paper calls MTP "an additional training objective"). Real scale: with $d=7168$ the matrix $M_k\in\mathbb R^{d\times2d}$ has $7168\cdot14336=102{,}760{,}448$ entries. If the second token is accepted 85-90% of the time (the paper's reported range [1]), then roughly $1.85$-$1.9$ tokens are produced per decoding step (my arithmetic); the paper reports $1.8$ times tokens per second [1], consistent with some overhead. **Shape check:** $[\mathbf h;\mathrm{Emb}]\in\mathbb R^{2d}\to\mathbb R^{d}$.

{{diagram:53_mtp|The multi-token prediction module chain (depth k=1 shown) and how its loss joins the main loss.}}

## Walking through the multi-token-prediction diagram

1. **Training sequence.** Tokens $t_1..t_{T+1}$; the true text supplies all targets.
2. **Embedding (shared).** One table serves the main model and the MTP module.
3. **Main model.** The full 61-layer stack (previous diagram).
4. **Representation $\mathbf h^{k-1}$.** For $k=1$ this is the main model's final vector at each position; it feeds the main loss (dashed path) and the MTP module.
5. **Embedding of the true future token.** At position $i$ the module is told what token sits $k$ places ahead.
6. and 7. **Two RMSNorms.** One for each half so neither dominates.
8. **Concatenate and project with $M_k$.** $2d\to d$.
9. **MTP Transformer block $\mathrm{TRM}_k$.** One extra block, positions $1..T-k$.
10. **Shared output head.** Probabilities over the vocabulary.
11. **Cross-entropy $\mathcal L^k_{\text{MTP}}$.** Penalty for the true token at depth $k$.
12. **Main next-token loss.** The usual objective.
13. **Weighted MTP loss.** $(\lambda/D)\sum_k\mathcal L^k$.
14. **Total.** Both losses train the shared embedding, the main model and the MTP block. At inference the module is dropped or reused for speculative decoding.

**How the pieces fit together.** The main model is still trained to predict the next token. In parallel, a small extra module receives the main model's vector and the true next token and must guess the token after it; its error is added with a small weight. The gradient of that extra error flows back into the shared embedding and the main model, so the main model learns representations that also help look further ahead.

## Derive it step by step

**The balance loss is one plus a covariance.** Let $N=N_r$ and $K=K_r$, $T$ tokens.

1. Each token selects exactly $K$ experts, so $\sum_i\#\{t:\text{token }t\text{ selects }i\}=KT$.
2. Therefore $\sum_if_i=\frac{N}{KT}\cdot KT=N$ and the mean of $f_i$ over experts is $\bar f=1$.
3. $P_i=\frac1T\sum_ts'_{i,t}$ with $\sum_is'_{i,t}=1$, so $\sum_iP_i=1$ and the mean over experts is $\bar P=1/N$.
4. For any two lists of $N$ numbers, $\sum_if_iP_i=N\cdot\overline{fP}$, and $\overline{fP}=\bar f\bar P+\mathrm{Cov}(f,P)$.
5. Substitute: $\sum_if_iP_i=N\big(1\cdot\tfrac1N+\mathrm{Cov}(f,P)\big)=1+N\,\mathrm{Cov}(f,P)$.
6. Perfect balance has $f_i=1$ for all $i$, so the covariance is 0 and the loss is exactly 1 times $\alpha$. The loss exceeds $1$ when the experts that are chosen more often are also the ones the router scores higher. Since $f_i$ comes from a hard top-$K$ count, it carries no gradient, so (my reading) the gradient flows through $P_i$ and pushes the scores of over-chosen experts down.
7. Toy check: $f=(2,2,0,0)$, $P=(0.4132,0.3965,0.1044,0.0860)$ gives $\bar f=1$, $\bar P=0.25$, $\overline{fP}=0.4048$, $\mathrm{Cov}=0.4048-0.25=0.1548$ and $1+4\cdot0.1548=1.619$, which matches $\sum_if_iP_i=1.6193$.

**The gates always sum to 1.** From $g_{i,t}=g'_{i,t}/\sum_jg'_{j,t}$ we get $\sum_ig_{i,t}=\sum_ig'_{i,t}/\sum_jg'_{j,t}=1$ (the denominator does not depend on $i$). Without the normalisation, the sum would equal the sum of the $K_r$ sigmoids, which can range from near $0$ to near $K_r$, changing the scale of the layer from token to token.

**Why the bias cannot disturb the gradient.** The bias enters only the discrete selection $s_i+b_i\in\operatorname{Topk}$. That is a piecewise-constant function of $b_i$ (its derivative is zero almost everywhere), and the gate value uses $s_i$ only. So changing $b$ changes *which experts* run, not the formula by which their outputs are weighted.

**Try to reconstruct it yourself.** (a) For a single sequence of $T=2$ tokens with $N=3$ experts and $K=1$, token 1 picks expert 1 and token 2 picks expert 1, and $s'=\begin{pmatrix}0.6&0.3&0.1\\0.5&0.4&0.1\end{pmatrix}$. Compute $f$, $P$ and $\sum_if_iP_i$. (b) Check with the formula $1+N\,\mathrm{Cov}$.

<details><summary>Show solution</summary>

(a) $f_1=\frac{3}{1\cdot2}\cdot2=3$, $f_2=f_3=0$. $P=(0.55,\,0.35,\,0.10)$. $\sum f_iP_i=3\cdot0.55=1.65$. (b) $\bar f=1$, $\bar P=1/3$, $\overline{fP}=1.65/3=0.55$, $\mathrm{Cov}=0.55-1/3=0.2167$, and $1+3\cdot0.2167=1.65$. Matches.

</details>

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

Sources for the table: V2 [7], Sections 2.2.3, 2.2.4 and 3.1.2 and the abstract; V3 [1], Sections 2.1.2 and 4.2 and the abstract.

Reported results (all from the V3 report [1], I did not reproduce them; the ablations are in its Section 4.5):

- Auxiliary-loss-free balancing "consistently achieves better model performance on most of the evaluation benchmarks" than a purely auxiliary-loss baseline, in ablations at 15.7B and 228.7B total parameters.
- A batch-wise auxiliary loss reaches similar quality to the bias method: validation loss $2.253$ for both on 1B MoE models, versus $2.258$ for a sequence-wise loss; at 3B, $2.080$ for both versus $2.085$. The authors read this as the benefit coming from the batch-wise (more flexible) balancing scope rather than from the bias trick as such. The authors also name efficiency risks of batch-wise balancing (imbalance inside certain sequences or small batches, and domain shift at inference) and describe mitigations.
- MTP "consistently enhances the model performance on most of the evaluation benchmarks" in ablations with a 1-depth module on 15.7B and 228.7B baselines, at identical inference cost since the module is dropped.
- Speculative decoding with the MTP module: the report gives an acceptance rate of the second token between 85% and 90% and a "1.8 times TPS" speed-up (stated as their evaluation).
- Total cost: 2.788M H800 GPU hours for the full training, on 14.8T tokens.

### FP8 training, briefly

V3 trains mostly in 8-bit floating point. What I verified in Section 3.3 of [1]:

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
5. Part 5 prints every "In numbers" example of this chapter (toy gates, expert weight counts, bias step sizes, the covariance identity, MTP losses).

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

Not verified by me: the benchmark tables themselves. I did check the two ideas attributed to the DeepSeekMoE paper (Dai et al., 2024 [6]: fine-grained expert segmentation and shared expert isolation) and that the auxiliary-loss-free balancing paper (Wang et al., 2024a [5]) adds an expert-wise bias to the routing scores before top-K selection; I did not read either paper's results.

## What's next

Chapter 52 covered the attention half of this architecture. For the training objectives that sit on top of such models, see Chapter 39 (reinforcement learning with verifiable rewards).

## References

[1] DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., et al. (2024). DeepSeek-V3 Technical Report. arXiv preprint arXiv:2412.19437 (version 2, 18 February 2025). <https://arxiv.org/abs/2412.19437>

[2] Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., et al. (2021). GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. *International Conference on Learning Representations (ICLR 2021)*. <https://arxiv.org/abs/2006.16668>

[3] Fedus, W., Zoph, B., Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research* 23(120). <https://arxiv.org/abs/2101.03961>

[4] Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., Dean, J. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. *International Conference on Learning Representations (ICLR 2017)*. <https://arxiv.org/abs/1701.06538>

[5] Wang, L., Gao, H., Zhao, C., Sun, X., Dai, D. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. arXiv preprint arXiv:2408.15664. <https://arxiv.org/abs/2408.15664>

[6] Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)*. <https://arxiv.org/abs/2401.06066>

[7] DeepSeek-AI, Liu, A., Feng, B., Wang, B., Wang, B., Liu, B., et al. (2024). DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv preprint arXiv:2405.04434 (version 5, 19 June 2024). <https://arxiv.org/abs/2405.04434>

[8] Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., Synnaeve, G. (2024). Better & Faster Large Language Models via Multi-token Prediction. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*. <https://arxiv.org/abs/2404.19737>
