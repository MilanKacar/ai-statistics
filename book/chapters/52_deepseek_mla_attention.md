# Chapter 52: Multi-head Latent Attention (DeepSeek-V2/V3) - Shrinking the KV Cache

## ELI5 (the one-minute version)

Imagine you are a librarian answering questions all day, and for every question you must remember every page of every book a visitor has shown you so far. At the start that is easy. After a thousand pages your desk is buried, and you can only serve a few visitors at once because each one needs their own giant pile.

The usual fixes are to throw away some of the notes (fewer "views" of each page) or to share one set of notes between all your helpers. That makes the pile smaller, but your answers get a little worse.

DeepSeek's idea is different: instead of keeping the full notes, keep a **tiny summary card** for each page, small enough that a whole book fits in a shoebox. Whenever you need the full notes, you can rebuild them from the card with a fixed recipe. Even better, the recipe can be folded into the question itself, so you never rebuild the notes at all: you ask the question directly "in card language".

There is one awkward detail. Position (which page came first) is stamped onto notes by a twisting trick that does not survive being folded into the recipe, so the authors keep a very small separate stamp just for position.

**What problem did the authors have?** When a language model generates text, it must keep a "key" and a "value" vector for every earlier token, in every layer. This **KV cache** becomes the thing that limits how many users you can serve and how long a context you can afford.

## Where the analogy breaks

The summary cards capture the right idea: remember something small, rebuild the details on demand. What the story hides is that the "card" is not written by hand, it is a learned linear compression (a matrix multiplication) of the token's hidden state, and the "recipe" is two more learned matrices. Nothing is looked up, everything is arithmetic. It also hides that the summary is shared between the keys and the values, and that each attention head reads a *different* slice of the rebuilt notes, so the compression is not "fewer opinions", it is the same number of opinions stored more cheaply. Finally, the "folding the recipe into the question" step is exact algebra, not a shortcut that loses detail.

## What you need first

- **Attention, queries, keys and values** (Chapter 29, and Chapter 60 for the original transformer): you must know that a token's query is compared with the keys of earlier tokens and the result weights their values.
- **Matrix multiplication and its associativity** (Chapter 19): the absorption trick is nothing but $(AB)C=A(BC)$ and $(AB)^T=B^TA^T$.
- **Low-rank structure** (Chapters 19 and 20): a matrix that squeezes $d$ numbers into $d_c\ll d$ numbers and expands them again can only represent a $d_c$-dimensional subspace, the same idea as keeping the top principal components.
- **Softmax and cross-entropy** (Chapter 21): attention weights are a softmax over scores.
- **Neural-network layers and residual connections** (Chapter 25): attention sits inside a block with a skip connection.

## The backstory

A transformer (Chapter 29) generates one token at a time. To produce token number $t$, each attention layer compares the new token's *query* with the *keys* of all $t$ earlier tokens and then averages their *values*. Recomputing every earlier key and value at every step would be wasteful, so inference engines **cache** them. The price is memory that grows linearly with context length, linearly with the number of layers, and linearly with the number of concurrent requests.

The DeepSeek-V2 paper states the consequence directly: during generation, "its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency", and this "limits the maximum batch size and sequence length" (Section 2.1 of [1]).

Two earlier fixes existed:

- **Multi-Query Attention (MQA)** shares one key/value head among all query heads [2].
- **Grouped-Query Attention (GQA)** shares one key/value head per *group* of query heads [3].

Both shrink the cache, but the paper says "their performance does not match MHA", and it points to an ablation in its Appendix D.1 [1], where multi-head attention (MHA) beats MQA and GQA on four hard benchmarks with 7B dense models. DeepSeek wanted the smaller cache *without* the quality loss.

The architecture was introduced in DeepSeek-V2 (arXiv 2405.04434) [1] and reused essentially unchanged in DeepSeek-V3 (arXiv 2412.19437) [4], whose report says MLA and DeepSeekMoE "have been thoroughly validated by DeepSeek-V2" [4].

## The core idea in plain words

Ordinary attention projects a hidden state $\mathbf h_t$ straight up into big keys and values. MLA inserts a **narrow bottleneck** in the middle:

```
        h_t  (size d)
          |  W^DKV   (down-projection)
          v
       c_t^KV  (size d_c, small)   <-- THIS is what we cache
        /      \
  W^UK /        \ W^UV    (up-projections)
      v          v
   keys k_t^C   values v_t^C   (size n_h * d_h, big)  -- rebuilt on demand
```

Three observations make this work:

1. **Keys and values share one latent.** One small vector $\mathbf c_t^{KV}$ feeds both, so you cache it once, not twice.
2. **You never have to rebuild keys or values.** The up-projection for keys can be multiplied into the query side, and the up-projection for values can be multiplied into the output projection. Attention then happens directly on the cached latent vectors.
3. **Position needs special care.** Rotary position embeddings (RoPE) [5] rotate keys by a position-dependent amount. Rotation would land in the middle of the product and block the trick in point 2. The fix is to carry position in a *separate*, small, shared key.

## The full picture, one token through MLA

{{diagram:52_mla_flow|Data flow of one token through Multi-head Latent Attention. Cyan boxes are what the KV cache stores; click any box for shapes, formula and a numeric example.}}

## Walking through the diagram, layer by layer

Click the boxes in the diagram above while you read; the numbers below match the "Example" lines inside each box. "Paper config" means values stated in the DeepSeek-V3 report, Section 4.2 [4] (the V2 report, Section 3.1.2, uses the same $d_c$, $d_c'$, $n_h$, $d_h$, $d_h^R$ [1]).

1. **Hidden state $\mathbf h_t$.** The vector of size $d$ (7168 in V3) that enters the attention layer for token $t$. It comes from the residual stream of the previous layer. Everything else in the diagram is a function of $\mathbf h_t$ and of cached data about earlier tokens. Three arrows leave it, towards the query latent, the shared RoPE key and the KV latent.
2. **Query latent $\mathbf c^Q_t$.** $W^{DQ}$ squeezes $\mathbf h_t$ to $d_c'=1536$ numbers. It is used now and thrown away: it is not cached. The reason it exists is that the paper wants to save activation memory during training. It feeds two children, the content query and the RoPE query.
3. **Decoupled RoPE key $\mathbf k^R_t$.** A second branch from $\mathbf h_t$: $W^{KR}$ maps it to $d_h^R=64$ numbers and RoPE rotates them according to position $t$. One copy serves all heads. It **is cached**. It will meet the RoPE part of future queries.
4. **KV latent $\mathbf c^{KV}_t$.** $W^{DKV}$ compresses $\mathbf h_t$ to $d_c=512$ numbers. This is the star of the chapter and is **cached**. Together with $\mathbf k^R_t$ it is the whole memory of token $t$ in this layer: $512+64=576$ numbers.
5. **Content queries $\mathbf q^C$.** $W^{UQ}$ expands the query latent to $n_hd_h=16384$ numbers, one $128$-vector per head. These are the position-free queries.
6. **RoPE queries $\mathbf q^R$.** $W^{QR}$ maps the query latent to $n_hd_h^R=8192$ numbers, one $64$-vector per head, which RoPE then rotates by the position of the *current* token.
7. **Content keys $\mathbf k^C$.** $W^{UK}$ expands a cached latent to per-head keys. This box is the one that disappears at inference: the paper absorbs $W^{UK}$ into the query side, so the keys are never formed. During training, the box is computed.
8. **Content values $\mathbf v^C$.** The same latent is expanded by $W^{UV}$ to per-head values. With absorption the weighted sum is taken over latents first, and $W^{UV}$ is folded into $W^O$.
9. **Query concatenation.** Each head's query is $[\mathbf q^C_{t,i};\mathbf q^R_{t,i}]$, of size $128+64=192$.
10. **Key concatenation.** For earlier token $j$ the key is $[\mathbf k^C_{j,i};\mathbf k^R_j]$; the second half is identical for all heads. Note the dashed arrow in the diagram: $\mathbf k^R$ comes from the cache, not from recomputation.
11. **Softmax attention.** Each head computes scores $\mathbf q^T\mathbf k/\sqrt{192}$ against all $j\le t$, normalises with softmax and averages the values. The sum over $j$ is the only place where the length of the context enters the cost.
12. **Output projection $W^O$.** The head outputs are concatenated and mapped back to size $d$. The result is added to the residual stream of the block (the skip path of the next chapter's block diagram).

**How the pieces fit together.** Follow one new token. Its hidden state is split three ways. Two small things are written to the cache: the latent $\mathbf c^{KV}_t$ and the RoPE key $\mathbf k^R_t$. The third branch makes the query. To answer "what should I look at?", the query is compared with the *cached* latents (through the absorbed matrix) and cached RoPE keys of all earlier tokens, which gives scores; softmax turns them into weights; the weights average the cached latents; and one final matrix turns that average into the layer output. The big per-head keys and values exist only as an idea: they are what the latents *would* expand to.

## The math, simplified

I use the paper's notation. The symbols are: $d$ embedding size, $n_h$ number of heads, $d_h$ size per head, $l$ number of layers, $\mathbf h_t\in\mathbb R^d$ the attention-layer input for token $t$. This chapter renames nothing, except that I write "latent" for the paper's "compressed latent vector".

### Standard multi-head attention (the baseline)

The paper's equations (1)-(8) in DeepSeek-V2 [1] (standard multi-head attention as in [6]) produce queries, keys and values, split them into heads, and attend:

$$
\begin{aligned}
\mathbf q_t &= W^Q\mathbf h_t,\quad \mathbf k_t = W^K\mathbf h_t,\quad \mathbf v_t = W^V\mathbf h_t,\\
\mathbf o_{t,i} &= \sum_{j=1}^{t}\operatorname{Softmax}_j\!\Big(\frac{\mathbf q_{t,i}^{T}\mathbf k_{j,i}}{\sqrt{d_h}}\Big)\mathbf v_{j,i},\\
\mathbf u_t &= W^O[\mathbf o_{t,1};\mathbf o_{t,2};\dots;\mathbf o_{t,n_h}].
\end{aligned}
$$

**Reading it like a sentence:**

- $W^Q,W^K,W^V$ turn the hidden state into one big query, key and value vector of size $d_hn_h$; they are then sliced into $n_h$ heads of size $d_h$.
- $\mathbf q_{t,i}^T\mathbf k_{j,i}$ is "how relevant is earlier token $j$ to token $t$, as seen by head $i$"; dividing by $\sqrt{d_h}$ keeps the numbers from exploding.
- $\operatorname{Softmax}_j$ turns relevance scores into weights that sum to 1 over the earlier tokens $j\le t$ (that is the causal mask).
- $\mathbf o_{t,i}$ is the weighted average of the values, per head. $W^O$ mixes the heads back into size $d$.
- Cache needed per token: all keys and all values, so $2n_hd_hl$ numbers (the paper's count).

**In numbers.** Toy sentence "the cat sat" with $n_h=2$ heads of size $d_h=2$. The query for "sat" is $\mathbf q=(1,0)$ for head 1, the keys of the three tokens are $(1,0),(0,1),(1,1)$ and the values are the same three vectors. Scores divided by $\sqrt{d_h}=1.414$ are $(0.7071,\,0,\,0.7071)$; softmax gives weights $(0.4011,\,0.1978,\,0.4011)$; the head output is $0.4011(1,0)+0.1978(0,1)+0.4011(1,1)=(0.8022,\,0.5989)$. Cache for this toy: $2\cdot2\cdot2\cdot3=24$ numbers per layer. Real scale (hypothetical MHA at the V3 widths, $n_h=d_h=128$): $2\cdot128\cdot128=32{,}768$ numbers per token per layer, so $1{,}998{,}848$ over 61 layers, about 3.8 MiB per token at 2 bytes per number (my arithmetic). **Shape check:** $W^K\in\mathbb R^{16384\times7168}$ maps $7168\to16384$.

### Low-rank joint compression of keys and values

$$
\begin{aligned}
\mathbf c_t^{KV} &= W^{DKV}\mathbf h_t,\\
\mathbf k_t^{C} &= W^{UK}\mathbf c_t^{KV},\\
\mathbf v_t^{C} &= W^{UV}\mathbf c_t^{KV}.
\end{aligned}
$$

**Reading it like a sentence:**

- $W^{DKV}\in\mathbb R^{d_c\times d}$ is the **down**-projection: it squeezes $\mathbf h_t$ into a latent of size $d_c$, where $d_c\ll d_hn_h$.
- $W^{UK},W^{UV}\in\mathbb R^{d_hn_h\times d_c}$ are the **up**-projections that expand the latent back into keys and values.
- "Joint" means one latent for both $K$ and $V$. If you used two separate latents you would cache twice as much.
- "Low-rank" because $W^{UK}W^{DKV}$ is a matrix of rank at most $d_c$: the keys can only live in a $d_c$-dimensional subspace.
- Cache per token drops from $2n_hd_hl$ to $d_cl$ (paper's count, before the RoPE addition below). Making $d_c$ larger buys quality, smaller buys memory.

The paper also compresses the **queries** the same way: $\mathbf c_t^Q=W^{DQ}\mathbf h_t$ and $\mathbf q_t^C=W^{UQ}\mathbf c_t^Q$, with size $d_c'$. The paper says this "cannot reduce the KV cache"; it only reduces activation memory during training.

**In numbers.** Toy: $d=4$ compressed to $d_c=2$. Take $\mathbf h=(1,2,0,1)$, $W^{DKV}=\begin{pmatrix}1&0&1&0\\0&1&0&1\end{pmatrix}$. Then $\mathbf c=(1,3)$. With $W^{UK}=\begin{pmatrix}1&0\\0&1\\1&1\\1&-1\end{pmatrix}$ the key is $(1,3,4,-2)$, and with $W^{UV}=\begin{pmatrix}2&0\\0&2\\1&0\\0&1\end{pmatrix}$ the value is $(2,6,1,3)$. We stored 2 numbers instead of 8, so this token is 4 times cheaper, and nothing was lost *as long as keys and values really lie in the 2-dimensional subspace* (that is the low-rank assumption). Real scale: $7168\to512$ is 14 times smaller than the hidden state; compared with the $2\cdot128\cdot128=32{,}768$ numbers of K and V, the latent is 64 times smaller. In DeepSeek-V2, $d=5120$, so $5120/512=10$ (paper config). **Shape check:** $W^{DKV}:512\times7168$, $W^{UK},W^{UV}:16384\times512$.

### The absorption trick (inference only)

The paper says that during inference $W^{UK}$ "can be absorbed into $W^Q$, and $W^{UV}$ can be absorbed into $W^O$". Here is the identity behind it, for one head $i$, written in my own words with $W^{UK}_i$ the rows of $W^{UK}$ belonging to head $i$:

$$
\begin{aligned}
\mathbf q_{t,i}^{T}\mathbf k_{j,i}^{C} &= \mathbf q_{t,i}^{T}\,W^{UK}_i\,\mathbf c_j^{KV}
= \big((W^{UK}_i)^{T}\mathbf q_{t,i}\big)^{T}\mathbf c_j^{KV},\\
W^O_i\,\mathbf o_{t,i} &= W^O_i\,W^{UV}_i\Big(\sum_j a_{t,j}\,\mathbf c_j^{KV}\Big),
\end{aligned}
$$

where $a_{t,j}$ are the softmax weights and $W^O_i$ is the block of columns of $W^O$ for head $i$.

**Reading it like a sentence:**

- The first line is just associativity of matrix multiplication: instead of multiplying every cached latent by $W^{UK}$, multiply the single new query by $(W^{UK})^T$ once.
- After that, the score is a dot product between a $d_c$-sized "absorbed query" and the cached latent. Keys are never materialised.
- The second line says the same for values: average the latents first (one weighted sum in size $d_c$), then apply the product $W^O_iW^{UV}_i$, which can be precomputed once per layer.
- Remove the absorption and the model is mathematically identical but much slower at inference, because you must rebuild $K$ and $V$ for the whole prefix at each step.

**In numbers.** Real-scale saving from absorption. Scoring one new token against $t=4096$ cached tokens, content part only. Without absorption, rebuilding all keys from latents costs $16384\cdot512=8{,}388{,}608$ multiply-adds per cached token, i.e. $34{,}359{,}738{,}368$ for 4096 tokens. With absorption you form one absorbed query per head once ($128\cdot128\cdot512=8{,}388{,}608$) and then take one $512$-sized dot product per head per cached token ($4096\cdot128\cdot512=268{,}435{,}456$): total $276{,}824{,}064$, about $124$ times fewer (my arithmetic, ignoring the RoPE part and the softmax). The toy hand example from the script: $W^{UK}=\begin{pmatrix}1&0\\1&1\end{pmatrix}$, $\mathbf c=(1,2)$, $\mathbf q=(2,1)$ gives score $5$ both ways.

### Why RoPE breaks this, and the decoupled fix

RoPE rotates a vector by an angle proportional to its position. If it were applied to the up-projected key, then $\mathbf k_j = R_j W^{UK}\mathbf c_j$ and the score is $\mathbf q_t^T R_t^TR_jW^{UK}\mathbf c_j$. The matrix between the query and the latent now depends on the gap $t-j$, so you cannot precompute one absorbed matrix. The paper puts it this way: a RoPE matrix "related to the currently generating token will lie between $W^Q$ and $W^{UK}$ and matrix multiplication does not obey a commutative law", so you "must recompute the keys for all the prefix tokens".

The remedy, the **decoupled RoPE strategy** (V2 eqs. 14-19 [1]; V3 eqs. 3, 4, 8-11 [4]):

$$
\begin{aligned}
\mathbf q_t^{R} &= \operatorname{RoPE}(W^{QR}\mathbf c_t^{Q}),\\
\mathbf k_t^{R} &= \operatorname{RoPE}(W^{KR}\mathbf h_t),\\
\mathbf q_{t,i} &= [\mathbf q_{t,i}^{C};\mathbf q_{t,i}^{R}],\\
\mathbf k_{t,i} &= [\mathbf k_{t,i}^{C};\mathbf k_t^{R}],\\
\mathbf o_{t,i} &= \sum_{j=1}^{t}\operatorname{Softmax}_j\!\Big(\frac{\mathbf q_{t,i}^{T}\mathbf k_{j,i}}{\sqrt{d_h+d_h^R}}\Big)\mathbf v_{j,i}^{C},\\
\mathbf u_t &= W^O[\mathbf o_{t,1};\dots;\mathbf o_{t,n_h}].
\end{aligned}
$$

**Reading it like a sentence:**

- Each query gets two parts glued together (that is what $[\cdot;\cdot]$ means): a content part $\mathbf q^C$ that is compressed and position-free, and a small position part $\mathbf q^R$ that carries RoPE. There is one position query per head.
- The key gets the same split, but the position part $\mathbf k_t^R$ is **one vector shared by all heads** (computed straight from $\mathbf h_t$), of size $d_h^R$.
- The dot product of the concatenations is the sum of a content score and a position score, so the content part still goes through the absorbable path and the position part carries the rotation. That is why it fixes the problem.
- The scale is $\sqrt{d_h+d_h^R}$ because the glued vector is longer.
- Values stay the content values $\mathbf v^C$; only the content latent feeds them.
- Cache per token: the latent plus the shared position key, so $(d_c+d_h^R)l$ elements.

**In numbers (RoPE).** A rotation by 30 degrees per position, applied to a 2-number query and key that both equal $(1,0)$: the score is $\cos(30^\circ\cdot\text{gap})$, so $1.0000$, $0.8660$, $0.5000$, $0.0000$ for gaps $0,1,2,3$. The score depends only on the gap. If this rotation sat on the up-projected key, the matrix between $\mathbf q$ and the latent would change with the gap and could not be precomputed. With the decoupled key the content score has no rotation at all and the position score uses a 64-number key. Real scale: each head's query and key are $128+64=192$ numbers, so the scaling divisor is $\sqrt{192}=13.856$ instead of $\sqrt{128}=11.314$. **Shape check:** $W^{QR}:8192\times1536$, $W^{KR}:64\times7168$.

### Comparing the cache sizes

The V2 paper's Table 1 [1] (elements per token, regardless of storage precision), with $n_g$ the number of GQA groups:

| Mechanism | KV cache per token | Capability (paper's label) |
|---|---|---|
| MHA | $2n_hd_hl$ | Strong |
| GQA | $2n_gd_hl$ | Moderate |
| MQA | $2d_hl$ | Weak |
| MLA | $(d_c+d_h^R)l \approx \tfrac92 d_hl$ | Stronger |

The "$\approx\frac92d_hl$" comes from the paper setting $d_c=4d_h$ and $d_h^R=d_h/2$ for DeepSeek-V2, so $(4+0.5)d_h l$. Equating with $2n_gd_hl$ gives $n_g=2.25$: "equal to GQA with only 2.25 groups" [1]. The paper claims MLA is nevertheless *stronger* than MHA, supported by its Appendix D.2: MoE models with MLA versus MHA, two small ones of about 16B parameters trained on 1.33T tokens and two large ones of about 250B parameters trained on 420B tokens [1].

**In numbers (the table).** Per token and per layer at the paper widths $n_h=128$, $d_h=128$: MHA stores $32{,}768$, GQA with 8 groups $2048$, MQA $256$, MLA $512+64=576$. So MLA is $56.9$ times smaller than MHA, and $2.25$ times *bigger* than MQA, while being, according to the paper, the strongest of the four. Over 61 layers and a 128K-token sequence ($131{,}072$ tokens) at 2 bytes per number: MHA 488 GiB, MLA 8.58 GiB. An 80 GB accelerator then holds about 8 such sequences' caches with MLA and none with the hypothetical MHA, ignoring weights (all of this is my arithmetic from verified config values).

{{diagram:52_cache_compare|What MHA, GQA, MQA and MLA keep for every token. Each cell is one head-sized vector; MLA stores a latent plus a tiny RoPE key.}}

## Derive it step by step

**Key side.** Fix a head $i$ and write $W_i^{UK}$ for the $d_h\times d_c$ block of $W^{UK}$ that belongs to the head, so $\mathbf k^C_{j,i}=W_i^{UK}\mathbf c_j^{KV}$.

1. The content score is $s_{tji}=\mathbf q_{t,i}^{C\,T}\mathbf k^C_{j,i}$ (a scalar).
2. Substitute: $s_{tji}=\mathbf q_{t,i}^{C\,T}\,W_i^{UK}\,\mathbf c_j^{KV}$.
3. Matrix products are associative, so group the first two factors: $s_{tji}=\big(\mathbf q_{t,i}^{C\,T}W_i^{UK}\big)\mathbf c_j^{KV}$.
4. The row vector $\mathbf q^TW$ is the transpose of $W^T\mathbf q$ (because $(AB)^T=B^TA^T$), so $s_{tji}=\big((W_i^{UK})^T\mathbf q_{t,i}^C\big)^T\mathbf c_j^{KV}$.
5. Define the absorbed query $\tilde{\mathbf q}_{t,i}=(W_i^{UK})^T\mathbf q_{t,i}^C\in\mathbb R^{d_c}$. It is computed once per new token and head, independently of $j$.
6. Then $s_{tji}=\tilde{\mathbf q}_{t,i}^T\mathbf c_j^{KV}$: a $d_c$-dimensional dot product with the cached latent. No key was formed.

**Value side.** Let $a_{tji}$ be the softmax weights of head $i$ and $W_i^{O}$ the $d\times d_h$ block of columns of $W^O$ for head $i$.

1. The head output is $\mathbf o_{t,i}=\sum_ja_{tji}\mathbf v^C_{j,i}=\sum_ja_{tji}W_i^{UV}\mathbf c_j^{KV}$.
2. $W_i^{UV}$ does not depend on $j$ and matrix multiplication is linear, so pull it out of the sum: $\mathbf o_{t,i}=W_i^{UV}\big(\sum_ja_{tji}\mathbf c_j^{KV}\big)$.
3. The layer output is $\mathbf u_t=W^O[\mathbf o_{t,1};\dots;\mathbf o_{t,n_h}]=\sum_iW_i^O\mathbf o_{t,i}$ (a block-matrix times a stacked vector is the sum of block products).
4. Substitute step 2: $\mathbf u_t=\sum_i\big(W_i^OW_i^{UV}\big)\big(\sum_ja_{tji}\mathbf c_j^{KV}\big)$.
5. The product $W_i^OW_i^{UV}$ ($d\times d_c$) is computed once, offline. At run time you average latents with the attention weights, multiply by this precomputed matrix, and sum over heads.

**Why RoPE breaks it.** RoPE multiplies a vector at position $p$ by an orthogonal rotation $R_p$ with $R_p^T=R_{-p}$ and $R_aR_b=R_{a+b}$.

1. Suppose the rotated key is $\mathbf k_j=R_jW^{UK}\mathbf c_j$ and the rotated query is $R_t\mathbf q$.
2. The score is $(R_t\mathbf q)^T(R_jW^{UK}\mathbf c_j)=\mathbf q^TR_t^TR_jW^{UK}\mathbf c_j=\mathbf q^TR_{j-t}W^{UK}\mathbf c_j$.
3. Absorbing now gives $\big((W^{UK})^TR_{t-j}\mathbf q\big)^T\mathbf c_j$, which depends on the gap $t-j$. There is no single absorbed query, only one per cached token, and forming each costs as much as rebuilding the key.
4. With the decoupled design the score is $\mathbf q^{C\,T}\mathbf k^C+\mathbf q^{R\,T}\mathbf k^R$. The first term has no rotation (absorbable). The second is $\mathbf q'^TR_{j-t}\mathbf k'$, which is cheap because $\mathbf k'$ has only 64 numbers and is shared.

**Try to reconstruct it yourself.** (a) Show that you can merge $W^{UQ}$ and $W^{UK}$ into one matrix for the content score, in terms of the query latent. (b) What is its shape for the paper's per-head sizes? (c) Why might one nevertheless keep them separate?

<details><summary>Show solution</summary>

(a) $\mathbf q^C_{t,i}=W^{UQ}_i\mathbf c^Q_t$, so $s=(W^{UQ}_i\mathbf c^Q_t)^TW^{UK}_i\mathbf c_j=\mathbf c^{Q\,T}_t\big((W_i^{UQ})^TW_i^{UK}\big)\mathbf c_j$. (b) $(W_i^{UQ})^T$ is $1536\times128$ and $W_i^{UK}$ is $128\times512$, so the merged matrix is $1536\times512$, a rank at most 128 matrix. (c) The merged matrix has $786{,}432$ entries per head versus $1536\cdot128+128\cdot512=262{,}144$ in factored form, so merging costs more memory and compute than keeping the factors (my arithmetic).

</details>

## A tiny worked example by hand

**Absorption with two numbers.** One head, $d_h=2$, latent size $d_c=2$:

$$
W^{UK}=\begin{pmatrix}1&0\\1&1\end{pmatrix},\quad \mathbf q=\begin{pmatrix}2\\1\end{pmatrix},\quad \mathbf c=\begin{pmatrix}1\\2\end{pmatrix}.
$$

Naive: the key is $\mathbf k=W^{UK}\mathbf c=(1,\,3)$, so the score is $\mathbf q^T\mathbf k=2\cdot1+1\cdot3=5$.

Absorbed: $(W^{UK})^T\mathbf q=\begin{pmatrix}1&1\\0&1\end{pmatrix}\begin{pmatrix}2\\1\end{pmatrix}=(3,\,1)$, and its dot product with $\mathbf c$ is $3\cdot1+1\cdot2=5$. Same answer, but the second route never built $\mathbf k$.

**Cache counting for the real configuration.** The paper's hyperparameters: V2 has $60$ layers, $n_h=128$, $d_h=128$, $d_c=512$, $d_h^R=64$ [1] (V3 uses the same widths with $61$ layers and hidden size $7168$ [4]).

- V2, hypothetical MHA at that width: $2\cdot128\cdot128\cdot60=1{,}966{,}080$ elements per token.
- V2 MLA: $(512+64)\cdot60=34{,}560$ elements per token.
- V3 MLA: $(512+64)\cdot61=35{,}136$ elements per token.
- Ratio of MHA to MLA at width $128\times128$: $2\cdot128\cdot128/576\approx56.9$.

The MHA numbers here are *my arithmetic for a hypothetical MHA model of the same width*, not a figure from the paper. The paper's own headline is different: relative to DeepSeek 67B (a different model), DeepSeek-V2 "reduces the KV cache by 93.3%" [1].

At 2 bytes per element (my assumption, bf16), one 128K-token sequence needs about $480$ GiB for that hypothetical MHA and about $8.4$ GiB for V2's MLA.

## What actually changed vs. before

- **Memory:** the cache per token goes from $2n_hd_hl$ to $(d_c+d_h^R)l$. The paper reports a 93.3% KV-cache reduction versus DeepSeek 67B, together with 42.5% lower training cost and maximum generation throughput boosted to 5.76 times [1] (all three numbers are the paper's abstract claims about V2 vs. 67B, a comparison that also changes the MoE design, so they are not attributable to MLA alone).
- **Quality:** the paper claims MLA beats MHA, while MQA and GQA lose to it (ablations in its Appendix D [1], which I did not independently reproduce).
- **Compute at inference:** with absorption you work in the small latent space and do not rebuild keys and values.
- **Positions:** handled by an extra, small, shared key, with its own $d_h^R$ columns of cache.
- **V3 versus V2 for attention:** the same MLA structure. V3 reports $d_c=512$, $d_c'=1536$, $d_h^R=64$, $n_h=d_h=128$ (V2: the same values, $60$ layers instead of $61$).

## Run it yourself

```bash
python3 book/code/ch52_mla.py
```

The script (numpy only, about a second; Part 5 reproduces the numeric examples):

1. repeats the two-number absorption example above;
2. builds a toy MLA layer in the paper's notation (decoupled RoPE included), computes attention both the **naive** way (up-project to full keys and values) and the **absorbed** way (latent space only), and asserts they match: the maximum difference printed is about $10^{-15}$;
3. shows numerically that if RoPE were applied to the up-projected key, the matrix between query and latent changes with the position gap (norm differences of $0.94$, $1.64$, $1.96$ for gaps 1, 2, 3 in the seeded run);
4. prints cache elements per token for MHA, GQA, MQA, MLA on the toy and the paper configurations;
5. prints every "In numbers" example of this chapter (toy attention weights, the compression example, the 124 times cost ratio, the RoPE gap scores, per-layer cache sizes).

Try changing $d_c$ in the script: the naive-vs-absorbed check must stay exact for any $d_c$. What changes is how much information the latent can carry.

## Why it matters / what to remember

- Decoding is limited by **memory**, not arithmetic: the KV cache decides batch size and context length.
- MLA caches one low-rank latent per token (plus a tiny RoPE key) instead of full keys and values.
- The compression is only worth it because the up-projections can be **absorbed** into the query and output matrices at inference.
- RoPE does not commute with that absorption, so position is carried by a separate decoupled query/key pair.
- Query compression helps training memory, not the KV cache.

## Common misunderstandings

- "MLA is just GQA with a different name." No: GQA shares heads, MLA keeps a distinct key and value per head but derives them from a shared low-rank latent.
- "The latent replaces the model's keys, so quality must drop." The paper claims the opposite versus MHA, but it is an empirical claim, not a mathematical guarantee; the rank constraint is real.
- "The absorption trick is an approximation." It is exact algebra (associativity), as the script verifies to machine precision.
- "RoPE can simply be applied to the latent." It cannot, because the rotation depends on position and would stay between $W^Q$ and $W^{UK}$.
- "The 93.3% figure is the compression of MLA alone." It is V2 versus DeepSeek 67B as a whole model.

## Check your understanding

**1.** A model has $n_h=32$, $d_h=128$, $l=32$. How many elements per token does MHA cache?

<details><summary>Show solution</summary>

$2n_hd_hl=2\cdot32\cdot128\cdot32=262{,}144$ elements per token.

</details>

**2.** With $d_c=512$, $d_h^R=64$ and $l=61$, how many elements per token does MLA cache, and why is the number $64$ in there?

<details><summary>Show solution</summary>

$(512+64)\cdot61=35{,}136$. The $64$ is the size of the shared decoupled RoPE key $\mathbf k_t^R$, which must also be cached because it carries the position information that the absorbed content path cannot hold.

</details>

**3.** The paper sets $d_c=4d_h$ and $d_h^R=d_h/2$. Which GQA group count has the same cache?

<details><summary>Show solution</summary>

$(d_c+d_h^R)l=4.5\,d_hl$ and GQA is $2n_gd_hl$, so $n_g=2.25$.

</details>

**4.** In the score $\mathbf q^T W^{UK}\mathbf c$ with $\mathbf q=(1,2)$, $W^{UK}=\begin{pmatrix}2&0\\1&1\end{pmatrix}$ and $\mathbf c=(1,1)$, compute it both ways.

<details><summary>Show solution</summary>

Naive: $\mathbf k=W^{UK}\mathbf c=(2,2)$, score $=1\cdot2+2\cdot2=6$. Absorbed: $(W^{UK})^T\mathbf q=\begin{pmatrix}2&1\\0&1\end{pmatrix}(1,2)^T=(4,2)$, score $=4+2=6$.

</details>

**5.** Explain in two sentences why applying RoPE to $\mathbf k^C$ ruins the absorption trick.

<details><summary>Show solution</summary>

RoPE inserts a position-dependent rotation between the query and $W^{UK}$, so the matrix you would want to precompute depends on the gap $t-j$ and is different for every cached token. You would then have to rebuild all keys of the prefix at every step, which defeats the purpose.

</details>

**6.** Does query compression ($W^{DQ}$, $W^{UQ}$) reduce the KV cache? What does it save?

<details><summary>Show solution</summary>

No. Queries are not cached. The paper says it reduces *activation memory during training*.

</details>

## Source papers

- arXiv 2405.04434, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (DeepSeek-AI). Submitted 7 May 2024; I read version 5 (19 Jun 2024). MLA is Section 2.1; Table 1 compares cache sizes; hyperparameters are in Section 3.1.2.
- arXiv 2412.19437, "DeepSeek-V3 Technical Report" (DeepSeek-AI). Submitted 27 Dec 2024; I read version 2 (18 Feb 2025). MLA is restated in Section 2.1.1, hyperparameters in Section 4.2.

Read in this order: the V2 MLA section (2.1.1-2.1.4), then Appendix C of V2 for the full formulas (I did not read it line by line), then the V3 restatement to see what stayed the same.

The Appendix D ablations (D.1 and D.2) and the throughput statement (more than 50K tokens per second on one node of 8 H800 GPUs, 5.76 times DeepSeek 67B) I checked against the text of version 5; I did not reproduce them.

## What's next

Chapter 53 covers the other half of the same architecture: DeepSeekMoE, auxiliary-loss-free load balancing and multi-token prediction.

## References

[1] DeepSeek-AI, Liu, A., Feng, B., Wang, B., Wang, B., Liu, B., et al. (2024). DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv preprint arXiv:2405.04434 (version 5, 19 June 2024). <https://arxiv.org/abs/2405.04434>

[2] Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv preprint arXiv:1911.02150. <https://arxiv.org/abs/1911.02150>

[3] Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebron, F., Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*. <https://arxiv.org/abs/2305.13245>

[4] DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., et al. (2024). DeepSeek-V3 Technical Report. arXiv preprint arXiv:2412.19437 (version 2, 18 February 2025). <https://arxiv.org/abs/2412.19437>

[5] Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing* 568, 127063. <https://arxiv.org/abs/2104.09864>

[6] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. <https://arxiv.org/abs/1706.03762>
