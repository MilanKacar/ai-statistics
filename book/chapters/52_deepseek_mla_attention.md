# Chapter 52: Multi-head Latent Attention (DeepSeek-V2/V3) - Shrinking the KV Cache

## ELI5 (the one-minute version)

Imagine you are a librarian answering questions all day, and for every question you must remember every page of every book a visitor has shown you so far. At the start that is easy. After a thousand pages your desk is buried, and you can only serve a few visitors at once because each one needs their own giant pile.

The usual fixes are to throw away some of the notes (fewer "views" of each page) or to share one set of notes between all your helpers. That makes the pile smaller, but your answers get a little worse.

DeepSeek's idea is different: instead of keeping the full notes, keep a **tiny summary card** for each page, small enough that a whole book fits in a shoebox. Whenever you need the full notes, you can rebuild them from the card with a fixed recipe. Even better, the recipe can be folded into the question itself, so you never rebuild the notes at all: you ask the question directly "in card language".

There is one awkward detail. Position (which page came first) is stamped onto notes by a twisting trick that does not survive being folded into the recipe, so the authors keep a very small separate stamp just for position.

**What problem did the authors have?** When a language model generates text, it must keep a "key" and a "value" vector for every earlier token, in every layer. This **KV cache** becomes the thing that limits how many users you can serve and how long a context you can afford.

## The backstory

A transformer (Chapter 29) generates one token at a time. To produce token number $t$, each attention layer compares the new token's *query* with the *keys* of all $t$ earlier tokens and then averages their *values*. Recomputing every earlier key and value at every step would be wasteful, so inference engines **cache** them. The price is memory that grows linearly with context length, linearly with the number of layers, and linearly with the number of concurrent requests.

The DeepSeek-V2 paper states the consequence directly: during generation, "its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency", and this "limits the maximum batch size and sequence length".

Two earlier fixes existed:

- **Multi-Query Attention (MQA)** shares one key/value head among all query heads.
- **Grouped-Query Attention (GQA)** shares one key/value head per *group* of query heads.

Both shrink the cache, but the paper says "their performance does not match MHA", and it points to an ablation in its Appendix D.1. DeepSeek wanted the smaller cache *without* the quality loss.

The architecture was introduced in DeepSeek-V2 (arXiv 2405.04434) and reused essentially unchanged in DeepSeek-V3 (arXiv 2412.19437), whose report says MLA and DeepSeekMoE "have been thoroughly validated by DeepSeek-V2".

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
3. **Position needs special care.** Rotary position embeddings (RoPE) rotate keys by a position-dependent amount. Rotation would land in the middle of the product and block the trick in point 2. The fix is to carry position in a *separate*, small, shared key.

## The math, simplified

I use the paper's notation. The symbols are: $d$ embedding size, $n_h$ number of heads, $d_h$ size per head, $l$ number of layers, $\mathbf h_t\in\mathbb R^d$ the attention-layer input for token $t$. This chapter renames nothing, except that I write "latent" for the paper's "compressed latent vector".

### Standard multi-head attention (the baseline)

The paper's equations (1)-(8) in DeepSeek-V2 produce queries, keys and values, split them into heads, and attend:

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

### Why RoPE breaks this, and the decoupled fix

RoPE rotates a vector by an angle proportional to its position. If it were applied to the up-projected key, then $\mathbf k_j = R_j W^{UK}\mathbf c_j$ and the score is $\mathbf q_t^T R_t^TR_jW^{UK}\mathbf c_j$. The matrix between the query and the latent now depends on the gap $t-j$, so you cannot precompute one absorbed matrix. The paper puts it this way: a RoPE matrix "related to the currently generating token will lie between $W^Q$ and $W^{UK}$ and matrix multiplication does not obey a commutative law", so you "must recompute the keys for all the prefix tokens".

The remedy, the **decoupled RoPE strategy** (V2 eqs. 14-19; V3 eqs. 3, 8-11):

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

### Comparing the cache sizes

The V2 paper's Table 1 (elements per token, regardless of storage precision), with $n_g$ the number of GQA groups:

| Mechanism | KV cache per token | Capability (paper's label) |
|---|---|---|
| MHA | $2n_hd_hl$ | Strong |
| GQA | $2n_gd_hl$ | Moderate |
| MQA | $2d_hl$ | Weak |
| MLA | $(d_c+d_h^R)l \approx \tfrac92 d_hl$ | Stronger |

The "$\approx\frac92d_hl$" comes from the paper setting $d_c=4d_h$ and $d_h^R=d_h/2$ for DeepSeek-V2, so $(4+0.5)d_h l$. Equating with $2n_gd_hl$ gives $n_g=2.25$: "equal to GQA with only 2.25 groups". The paper claims MLA is nevertheless *stronger* than MHA (supported by its Appendix D.2, which I did not re-read in detail).

## A tiny worked example by hand

**Absorption with two numbers.** One head, $d_h=2$, latent size $d_c=2$:

$$
W^{UK}=\begin{pmatrix}1&0\\1&1\end{pmatrix},\quad \mathbf q=\begin{pmatrix}2\\1\end{pmatrix},\quad \mathbf c=\begin{pmatrix}1\\2\end{pmatrix}.
$$

Naive: the key is $\mathbf k=W^{UK}\mathbf c=(1,\,3)$, so the score is $\mathbf q^T\mathbf k=2\cdot1+1\cdot3=5$.

Absorbed: $(W^{UK})^T\mathbf q=\begin{pmatrix}1&1\\0&1\end{pmatrix}\begin{pmatrix}2\\1\end{pmatrix}=(3,\,1)$, and its dot product with $\mathbf c$ is $3\cdot1+1\cdot2=5$. Same answer, but the second route never built $\mathbf k$.

**Cache counting for the real configuration.** The paper's hyperparameters: V2 has $60$ layers, $n_h=128$, $d_h=128$, $d_c=512$, $d_h^R=64$ (V3 uses the same widths with $61$ layers).

- V2, hypothetical MHA at that width: $2\cdot128\cdot128\cdot60=1{,}966{,}080$ elements per token.
- V2 MLA: $(512+64)\cdot60=34{,}560$ elements per token.
- V3 MLA: $(512+64)\cdot61=35{,}136$ elements per token.
- Ratio of MHA to MLA at width $128\times128$: $2\cdot128\cdot128/576\approx56.9$.

The MHA numbers here are *my arithmetic for a hypothetical MHA model of the same width*, not a figure from the paper. The paper's own headline is different: relative to DeepSeek 67B (a different model), DeepSeek-V2 "reduces the KV cache by 93.3%".

At 2 bytes per element (my assumption, bf16), one 128K-token sequence needs about $480$ GiB for that hypothetical MHA and about $8.4$ GiB for V2's MLA.

## What actually changed vs. before

- **Memory:** the cache per token goes from $2n_hd_hl$ to $(d_c+d_h^R)l$. The paper reports a 93.3% KV-cache reduction versus DeepSeek 67B, together with 42.5% lower training cost and maximum generation throughput boosted to 5.76 times (all three numbers are the paper's abstract claims about V2 vs. 67B, a comparison that also changes the MoE design, so they are not attributable to MLA alone).
- **Quality:** the paper claims MLA beats MHA, while MQA and GQA lose to it (ablations in its Appendix D, which I did not independently reproduce).
- **Compute at inference:** with absorption you work in the small latent space and do not rebuild keys and values.
- **Positions:** handled by an extra, small, shared key, with its own $d_h^R$ columns of cache.
- **V3 versus V2 for attention:** the same MLA structure. V3 reports $d_c=512$, $d_c'=1536$, $d_h^R=64$, $n_h=d_h=128$ (V2: the same values, $60$ layers instead of $61$).

## Run it yourself

```bash
python3 book/code/ch52_mla.py
```

The script (numpy only, about a second):

1. repeats the two-number absorption example above;
2. builds a toy MLA layer in the paper's notation (decoupled RoPE included), computes attention both the **naive** way (up-project to full keys and values) and the **absorbed** way (latent space only), and asserts they match: the maximum difference printed is about $10^{-15}$;
3. shows numerically that if RoPE were applied to the up-projected key, the matrix between query and latent changes with the position gap (norm differences of $0.94$, $1.64$, $1.96$ for gaps 1, 2, 3 in the seeded run);
4. prints cache elements per token for MHA, GQA, MQA, MLA on the toy and the paper configurations.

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

Not verified by me: the Appendix D ablations and the absolute throughput numbers.

## What's next

Chapter 53 covers the other half of the same architecture: DeepSeekMoE, auxiliary-loss-free load balancing and multi-token prediction.
