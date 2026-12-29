# Chapter 65: Native Sparse Attention and Sliding-Window Attention - Attending to Less, Smartly

## ELI5 (the one-minute version)

You are reading a 500-page novel and someone asks a question about the last sentence you read. Re-reading every page before answering would take forever. A sensible reader does three things instead.

1. **Keeps the last few paragraphs fresh in mind** (the recent context).
2. **Skims chapter summaries** to get a rough map of the whole book.
3. **Flips back to the two or three chapters whose summary looked relevant** and reads those properly.

Finally the reader decides, for each question, how much to trust each of the three sources. That is the whole idea of **Native Sparse Attention (NSA)**: a recent window, summaries of every block of the past, and a few chosen blocks read in detail, mixed by learned "how much do I trust this source" dials.

The older idea in the same family, **sliding-window attention** (Longformer), does only the first step plus a few "reader's notes" that everyone can see. It is cheap and simple, but it can forget anything far away unless information is passed along layer by layer.

**What problem did the authors have?** Attention compares every token with every earlier token, so cost grows with the square of the length. Long documents, code bases and long reasoning chains make that unaffordable, and earlier fixes either saved little real time or could not be trained from scratch.

## Where the analogy breaks

The reader chooses which chapters to reopen using a conscious guess; NSA chooses with the very attention scores it computes on the summaries, so the choosing is a by-product of the summary step and is trained along with everything else. Also, the reader reads chapters one after another, while a GPU wants big, contiguous, regular chunks of memory; that hardware preference is why NSA selects whole **blocks** of tokens rather than single sentences. And a human reads once; a transformer repeats this at every layer and for every attention head group, with different summaries each time.

## What you need first

- **Chapter 29 (Transformers and attention):** queries, keys, values and the softmax that NSA keeps but applies to fewer keys.
- **Chapter 52 (Multi-head Latent Attention):** grouped-query attention and the KV cache, since NSA shares keys and values across a group of heads and decoding is limited by how much cache is read.
- **Chapter 54 (FlashAttention):** why contiguous blocks and on-chip memory matter, which is the reason for NSA's block-wise design.
- **Chapter 59 (Research Radar, paper 5):** DeepSeek Sparse Attention, which we compare with at the end.
- **Chapter 53 (DeepSeekMoE):** the NSA experiments use a 27B model with 3B active parameters built on that MoE design.
- **Chapter 64 (Switch and Mixtral):** the same "use a small part of the machine per token" spirit, applied to the feed-forward half.

## The backstory

For a sequence of $n$ tokens, ordinary attention computes $n^2/2$ query-key scores (the causal half). Doubling the context quadruples that. The NSA paper [1] quotes theoretical estimates that softmax attention accounts for 70 to 80% of total latency when decoding 64k-length contexts.

**Longformer (Beltagy, Peters, Cohan; April 2020) [2]** was an early and influential answer, aimed at long documents for classification, question answering and coreference. Its pattern has three ingredients:

- a **sliding window**: each token attends to $\tfrac12w$ tokens on each side, cost $O(n\times w)$, and stacking $\ell$ layers gives a receptive field of $\ell\times w$ (Section 3.1 of [2]);
- optional **dilation**: the window has gaps of size $d$, so the receptive field becomes $\ell\times d\times w$ without more computation;
- **global attention** on a few task-chosen tokens (the classification token, or the question tokens in question answering), symmetric: they attend to everything and everything attends to them.

Longformer could be continued-pretrained from a RoBERTa checkpoint (window 512, positions extended to 4,096 by copying the 512 learned position embeddings), and the paper reports state-of-the-art character-level language-modelling results on text8 and enwik8 with bits-per-character of 1.10 and 1.00 for its small models [2].

By 2025 the problem had changed: reasoning models produce very long chains of thought, and the cost that matters is **decoding**, where each new token must read the whole KV cache. The NSA paper [1] (DeepSeek-AI with Peking University and the University of Washington; submitted 16 February 2025) criticises previous sparse methods on two grounds:

- **The illusion of efficient inference.** Many methods save arithmetic in only one phase (decoding or prefilling), or they let each head choose its own tokens. With grouped-query attention the memory that must be read is the union of the choices of all heads in the group, so the saving evaporates (Section 2.1 of [1]).
- **The myth of trainable sparsity.** Applying sparsity after pretraining pulls the model off the path it was trained on, and some selection steps (clustering, hashing) are not differentiable. Token-by-token selection also reads scattered memory, which clashes with FlashAttention-style contiguous blocks (Section 2.2 of [1]).

NSA's answer is to make the sparse pattern part of the architecture from the first day of pretraining, in a hardware-friendly block form.

## The core idea in plain words

For each query token, build a small, information-dense set of keys and values instead of using all of them, and mix three such sets:

```
past keys/values (t tokens)
   |-- compress each block of l keys into 1 key  ->  few coarse keys     (branch cmp)
   |-- use the coarse attention scores to pick the best n blocks,
   |     then read those blocks in full detail                           (branch slc)
   |-- keep the last w tokens                                            (branch win)
each branch: ordinary attention with the query
output = g_cmp * out_cmp + g_slc * out_slc + g_win * out_win     (learned gates)
```

Three pictures of what is read, for 16 tokens (rows = query, columns = key):

{{diagram:65_attention_masks|Which keys each token reads: full causal attention, a sliding window, a window with global tokens, and an NSA-like pattern (window, selected blocks, one summary per older block). The 16-token NSA picture is a cartoon of the shape, not a trained pattern. Tap a panel.}}

### Reading the mask picture

1. **Full causal.** The lower triangle: 136 pairs for 16 tokens. At 65,536 tokens the count is $65536\cdot65537/2\approx2.1\times10^{9}$ per head.
2. **Sliding window.** A band along the diagonal. With a window of 4 there are 58 pairs. Longformer's $n=4096$, $w=512$ example: $n\cdot w=2{,}097{,}152$ pairs against $n^2=16{,}777{,}216$, which is 8x fewer. Twelve stacked layers with $w=512$ let information travel $12\times512=6144$ tokens, enough to cover the whole input. Dilation 2 and 4 stretch this to 12,288 and 24,576.
3. **Window plus global tokens.** The band plus a few full rows and columns (gold). With two global tokens in the picture: 81 pairs. A rough extra cost is $2gn$ pairs for $g$ global tokens, so 8 global tokens at $n=4096$ add $65{,}536$ pairs: tiny, and still linear.
4. **NSA-like.** Blue is the local window, purple are selected blocks read in full, cyan is one summary key per older block. Different rows read different blocks, because selection depends on the query.

## The math, simplified

Notation is the NSA paper's [1]. $\mathbf q_t$ is the query of token $t$, $\mathbf k_{:t}$ and $\mathbf v_{:t}$ the keys and values of tokens up to $t$, $d_k$ the key dimension.

### Baseline attention (NSA equations 1 and 2)

$$
\begin{aligned}
\mathbf o_t &= \operatorname{Attn}\big(\mathbf q_t,\mathbf k_{:t},\mathbf v_{:t}\big),\\
\operatorname{Attn}(\mathbf q_t,\mathbf k_{:t},\mathbf v_{:t}) &= \sum_{i=1}^{t}\frac{\alpha_{t,i}\,\mathbf v_i}{\sum_{j=1}^{t}\alpha_{t,j}},\\
\alpha_{t,i} &= e^{\mathbf q_t^{\top}\mathbf k_i/\sqrt{d_k}}.
\end{aligned}
$$

**Reading it like a sentence:**

- $\alpha_{t,i}$ is an unnormalised relevance of earlier token $i$ to token $t$: large when query and key point the same way. Dividing by $\sqrt{d_k}$ stops the dot product growing with the dimension.
- The output is a weighted average of the values, with the weights $\alpha_{t,i}/\sum_j\alpha_{t,j}$ summing to one.
- Cost for one query is proportional to $t$ (one score and one value per earlier token).

**In numbers.** One query $\mathbf q=(1,0)$ and three keys $(2,0)$, $(0,1)$, $(1,1)$ with $d_k=2$: scores $\mathbf q^\top\mathbf k/\sqrt2=(1.414,\,0,\,0.707)$. Exponentials are $(4.113,\,1,\,2.028)$ with sum $7.141$, so the weights are $(0.576,\,0.140,\,0.284)$. The first key gets 58% of the attention. At real scale each step does this for all $t=65{,}536$ keys.

### The three-branch combination (NSA equations 3 to 6)

$$
\begin{aligned}
\tilde K_t &= f_K(\mathbf q_t,\mathbf k_{:t},\mathbf v_{:t}),\quad \tilde V_t=f_V(\mathbf q_t,\mathbf k_{:t},\mathbf v_{:t}),\\
\mathbf o^{*}_t &= \sum_{c\in\mathcal C}g_t^{c}\cdot\operatorname{Attn}\big(\mathbf q_t,\tilde K^{c}_t,\tilde V^{c}_t\big),\qquad \mathcal C=\{\mathrm{cmp},\mathrm{slc},\mathrm{win}\},\\
N_t &= \sum_{c\in\mathcal C}\operatorname{size}\big[\tilde K^{c}_t\big]\ll t.
\end{aligned}
$$

**Reading it like a sentence:**

- Each branch $c$ replaces the full key set by a smaller set $\tilde K^c_t$ built from the past and from the current query (compressed, selected, or the recent window).
- $g^c_t\in[0,1]$ is a learned gate, computed from the input features "via an MLP and sigmoid activation" [1]. Because each gate is a separate sigmoid, the three gates do **not** have to sum to one.
- $N_t$ is the total number of keys actually read. The design goal is $N_t\ll t$.
- If you remove a branch you lose its view: without compression nothing far away is visible except through selection, without selection you lose exact detail, without the window you lose the precise recent context.

**In numbers.** Suppose the three branch outputs are $1.0$, $2.0$, $3.0$ (one number each, for illustration) and the gates are $0.2$, $0.5$, $0.9$. Then $\mathbf o^*=0.2\cdot1.0+0.5\cdot2.0+0.9\cdot3.0=3.9$. If one gate were $0$, that branch would be silenced for this token. **Real scale (paper configuration):** at context 65,536, $N_t=4094+1024+512=5630$ keys instead of 65,536, which is $11.6\times$ fewer; the three terms are derived next.

### Branch 1: token compression (equation 7)

$$
\tilde K^{\mathrm{cmp}}_t=\Big\{\varphi\big(\mathbf k_{id+1:id+l}\big)\ \Big|\ 0\le i\le\Big\lfloor\frac{t-l}{d}\Big\rfloor\Big\}
$$

**Reading it like a sentence:**

- Cut the past into overlapping blocks of $l$ keys, starting every $d$ tokens (the stride). Block $i$ covers keys $id+1$ to $id+l$.
- $\varphi$ is a learnable MLP "with intra-block position encoding" that maps the $l$ keys of a block into **one** key. The paper does not give more architecture detail in the text I read.
- The paper says it usually takes $d<l$ "to mitigate information fragmentation" [1], so neighbouring blocks overlap.
- The same construction is applied to the values.
- The count of compressed keys is about $\lfloor(t-l)/d\rfloor+1$, so roughly $t/d$.

**In numbers.** Toy: one block of four scalar keys $(1,3,2,2)$; if $\varphi$ were a plain average it would return $2$. With the paper's $l=32$ and $d=16$ and a 65,536-token past there are $\lfloor(65536-32)/16\rfloor=4094$ compressed keys, a $16\times$ reduction. Overlap: with $d=16<l=32$ each token is inside two blocks.

### Branch 2: token selection (equations 8 to 12)

$$
\begin{aligned}
\mathbf p^{\mathrm{cmp}}_t &= \operatorname{Softmax}\big(\mathbf q_t^{\top}\tilde K^{\mathrm{cmp}}_t\big),\\
\mathbf p^{\mathrm{slc}}_t[j] &= \sum_{m=0}^{l'/d-1}\ \sum_{n=0}^{l/d-1}\mathbf p^{\mathrm{cmp}}_t\Big[\frac{l'}{d}j-m-n\Big],\\
{\mathbf p^{\mathrm{slc}}_t}' &= \sum_{h=1}^{H}\mathbf p^{\mathrm{slc},(h)}_t,\\
\mathcal I_t &= \big\{\,i\ \big|\ \operatorname{rank}\big({\mathbf p^{\mathrm{slc}}_t}'[i]\big)\le n\,\big\},\\
\tilde K^{\mathrm{slc}}_t &= \operatorname{Cat}\big[\{\mathbf k_{il'+1:(i+1)l'}\ \big|\ i\in\mathcal I_t\}\big].
\end{aligned}
$$

**Reading it like a sentence:**

- First line: the query's attention weights over the compressed keys. These weights are computed anyway for the compressed branch, so they are a free importance estimate ("coarse-grained" relevance).
- Second line: selection blocks have size $l'$ (not necessarily equal to $l$). The score of selection block $j$ is the sum of the compressed-block weights that cover it. If $l'=l=d$ this simply says $\mathbf p^{\mathrm{slc}}=\mathbf p^{\mathrm{cmp}}$ (checked in the script).
- Third line: with grouped-query attention, the $H$ query heads of a group share one set of keys, so they add their scores and select the **same** blocks. This keeps the memory read small, which is the hardware point.
- Fourth and fifth: keep the $n$ best blocks and concatenate their raw keys. This is exact attention at full resolution inside those blocks.
- Gradient: the softmax and the gates are differentiable and no clustering or hashing is needed. The selection (top-$n$) itself is a discrete choice.
- Remove the selection branch and the model only has summaries plus the window; exact far-away facts become blurry.

**A caveat I found while checking.** In equation 9 as printed, for $l=4$, $d=2$, $l'=8$ and $j=1$ the indices are $4-m-n$, which are compressed blocks 0 to 4, while the compressed blocks that geometrically overlap tokens 8 to 15 are 3 to 7. The paper does not spell out its indexing conventions, so treat equation 9 as "sum the compressed-block scores that cover the selection block"; the exact index convention is unverified by me.

**In numbers (toy).** Take a compressed distribution $\mathbf p^{\mathrm{cmp}}=(0.05,\,0.10,\,0.30,\,0.20,\,0.05,\,0.05,\,0.15,\,0.10)$, with $l=4$, $d=2$, $l'=8$. Following equation 9 as printed for $j=1$: indices $4-m-n$ for $m=0..3$, $n=0..1$ are $4,3,3,2,2,1,1,0$, giving $0.05+2(0.20)+2(0.30)+2(0.10)+0.05=1.30$. Notice the sum exceeds 1: overlapping compressed blocks are counted several times, and these are scores, not probabilities. Now rank blocks: if the four scores are $(0.06,0.48,0.89,0.82)$ and $n=2$, blocks 2 and 3 are kept.

**In numbers (real scale).** Paper configuration: $l'=64$, $n=16$ (including one fixed initial block and two local blocks), so exactly $16\times64=1024$ raw keys per query, whatever the context length. At 64k tokens that is $1024/65536=1.6\%$ of the cache at full resolution.

### Branch 3: sliding window (Section 3.3.3)

$$
\tilde K^{\mathrm{win}}_t=\mathbf k_{t-w:t},\qquad \tilde V^{\mathrm{win}}_t=\mathbf v_{t-w:t}.
$$

**Reading it like a sentence:**

- Just the last $w$ tokens (paper: $w=512$).
- The authors argue that local patterns are learned fastest and could "dominate" learning, preventing the model from learning from compression and selection. So the window gets its **own** branch, and, importantly, "independent keys and values for three branches" to prevent gradient interference [1].
- Without that separation, the easy local shortcut would starve the long-range branches of gradient.

**In numbers.** A window of 512 against a context of 65,536 is $0.78\%$ of the keys. At context 300 the window is larger than the context, so the window branch becomes ordinary full attention (checked in the script).

{{diagram:65_nsa_architecture|The full NSA data flow for one query: compression, block scoring, top-n selection, sliding window, three attentions, learned gates and a gated sum. Tap a block.}}

### Walking through the NSA diagram, layer by layer

1. **Current token $x_t$.** In decoding this is the only query. Its hidden vector yields the query vectors of the heads in a GQA group (paper model: 4 groups, 64 heads, so 16 heads per group, $d_k=192$, $d_v=128$) and it also feeds the gate network.
2. **Past keys and values.** The KV cache holds all previous keys and values. Full attention would read all $t$ of them every step. The paper gives each branch its own keys and values, which costs extra memory but prevents the branches from interfering.
3. **Token compression $\varphi$.** Blocks of $l=32$ keys, sliding by $d=16$, become single compressed keys (and values). This produces the coarse global map.
4. **Block importance scores.** The compressed attention weights double as importance scores, summed onto selection blocks, and summed over the heads of the group. (Dashed link from the compressed attention.)
5. **Attention on compressed keys.** An ordinary softmax attention of the query over the few compressed keys; this output goes to the gates and its weights go to step 4.
6. **Top-$n$ block selection.** The best $n=16$ blocks of $l'=64$ tokens are chosen (some fixed: the initial block and local ones).
7. **Attention on selected keys.** Exact attention over $16\times64=1024$ raw keys. This is the sharp look at the relevant bits.
8. **Local window.** The last 512 keys and values, kept separate.
9. **Attention on the window.** Ordinary attention over those 512.
10. **Gates.** An MLP with a sigmoid reads $x_t$ and outputs one value in $[0,1]$ for each branch.
11. **Gated sum.** The three attention outputs are scaled by the gates and added.
12. **Output $\mathbf o^*_t$.** This replaces the output of dense attention; the rest of the block (output projection, residual, feed-forward) is unchanged.

**How the pieces fit together.** For one new token: compress the past into a coarse map, use the query's attention on that map to rank blocks, read the best blocks sharply, always read the last 512 tokens, attend inside each of the three small sets, and let learned gates decide how to blend them. Everything is differentiable except the discrete block choice, and everything works on contiguous blocks, which is what makes it fast on a GPU.

## Derive it step by step

**Claim.** In decoding, the speedup of NSA over full attention is about the ratio of KV tokens read, and for the paper configuration it approaches 16x for very long contexts.

1. Decoding is memory-bound: each step generates one token but must load the cache, so arithmetic intensity is low (Section 3.1 of [1]). Time is then proportional to the number of cache entries loaded.
2. Full attention loads $s$ entries, where $s$ is the cached length.
3. NSA loads at most $\lfloor(s-l)/d\rfloor$ compressed tokens, $n\,l'$ selected tokens and $w$ window tokens (Section 5.2 of [1]).
4. With $l=32$, $d=16$, $n\,l'=1024$, $w=512$: loaded $=\lfloor(s-32)/16\rfloor+1536$.
5. Speedup $\approx s/\big(\lfloor(s-32)/16\rfloor+1536\big)$. At $s=8192$: $8192/2046=4.00$. At $s=16384$: $16384/2558=6.41$. At $s=32768$: $9.15$. At $s=65536$: $65536/5630=11.64$.
6. The paper's Table 4 [1] lists 2,048, 2,560, 3,584 and 5,632 tokens and expected speedups $4\times$, $6.4\times$, $9.1\times$, $11.6\times$; my counts are within 2 tokens of those (the table rounds).
7. As $s\to\infty$ the constant 1536 becomes negligible and the compressed term dominates: speedup $\to s/(s/16)=16=d$. With the same configuration at $s=131{,}072$ the ratio is $13.5$ and at $s=1{,}048{,}576$ it is $15.6$ (my extrapolation with the same settings, not a paper number). So in this design the stride $d$ bounds the asymptotic gain; making compression coarser raises the bound but loses information.

**Units check.** Both sides count tokens (cache entries); speedup is dimensionless.

### Try to reconstruct it yourself

(a) For $l=64$, $d=32$ and the same $n$, $l'$, $w$, what is the number of keys read at $s=65{,}536$ and the limiting speedup? (b) At what context length does NSA with the paper configuration start to read fewer keys than full attention? (Hint: solve $s>\lfloor(s-32)/16\rfloor+1536$.)

<details><summary>Show the answer</summary>

(a) Compressed: $\lfloor(65536-64)/32\rfloor=2046$; total $2046+1536=3582$; limiting speedup is $d=32$. (b) Ignoring the floor, $s>s/16+1536-2$, so $s\cdot15/16>1534$, giving $s>1636$. Below roughly 1,600 tokens NSA would read as many keys as full attention (and in the code, branches are capped at $t$), so its benefit is for long contexts.

</details>

## A tiny worked example by hand

Eight tokens, one query at position $t=8$, block length $l=2$ with stride $d=2$ (no overlap), selection block $l'=2$, $n=1$, window $w=2$. Scalar keys: $k=(1,\,2,\,0,\,3,\,1,\,1,\,2,\,0)$. The query is $q=1$.

1. Compression with $\varphi=$ mean: blocks $(1,2)\to1.5$, $(0,3)\to1.5$, $(1,1)\to1$, $(2,0)\to1$. Compressed keys $(1.5,1.5,1,1)$.
2. Scores $q\cdot\tilde k=(1.5,1.5,1,1)$ (ignore the scaling). Softmax: exponentials $(4.482,4.482,2.718,2.718)$, sum $14.40$, weights $(0.311,0.311,0.189,0.189)$.
3. Since $l'=l=d$, the block scores equal these weights. With $n=1$ the best block is the first of the two tied top blocks, block 0 (tokens 1-2).
4. Selected branch reads the raw keys of tokens 1-2: $(1,2)$.
5. Window branch reads the last 2 tokens: $(2,0)$.
6. Keys read in total: $4$ compressed $+2+2=8$. Not a saving at this tiny size; with $t=65{,}536$ the same recipe reads $5{,}630$ instead of $65{,}536$.

The point of the toy is the mechanics; savings need length.

## What actually changed vs. before

| | Full attention | Longformer | NSA |
|---|---|---|---|
| Keys read per query | all $t$ | $w$ (+ global tokens) | compressed + $n\,l'$ + $w$ |
| Long-range access | direct | through stacked layers (receptive field $\ell w$), plus global tokens | coarse map of everything plus exact selected blocks |
| Selection of what to read | none | fixed pattern, task-chosen global tokens | learned, per query, by block scores |
| Trained with sparsity from the start | n/a | yes (windowed pretraining from RoBERTa) [2] | yes, "natively trainable" |
| Designed for decoding memory reads | no | not primarily (mainly an encoder design) | yes, group-shared blocks |

Reported results (the paper's [1], not independently verified by me):

- **Setup.** A 27B-parameter backbone with 3B active parameters, 30 layers, hidden size 2560, GQA with 4 groups and 64 heads, DeepSeekMoE with 72 routed and 2 shared experts and top-6; pretraining with 8k-length texts (the paper says 260B tokens in its introduction and 270B in Section 4.1, an inconsistency I confirmed in the paper text), then 32k with YaRN.
- **General benchmarks (Table 1).** NSA average $0.456$ against Full Attention $0.443$; the paper says NSA is best on 7 of 9 metrics, with gains on DROP ($+0.042$) and GSM8K ($+0.034$).
- **LongBench (Table 2).** NSA average $0.469$ against $0.437$ for Full Attention (+0.032) and $0.423$ for Exact-Top; the sparse baselines were given the same budget of 2,560 tokens per query.
- **Needle-in-a-haystack.** Perfect retrieval at all positions in 64k context.
- **Speed (A100, Triton kernels).** Up to $9.0\times$ forward and $6.0\times$ backward speedup at 64k, and an expected decoding speedup of $11.6\times$ from memory-access counts.

### Real-world cost and benefit

My arithmetic, using the paper's model configuration (4 KV groups, $d_k=192$, $d_v=128$, 30 layers) and bf16 storage (2 bytes, my assumption): one set of keys and values costs $4\times(192+128)\times2\times30=76{,}800$ bytes per token. Reading 65,536 tokens of cache per decode step is $65{,}536\times76{,}800\approx5.03$ GB for one sequence; reading 5,630 tokens is $\approx0.43$ GB. That is the 11.6x difference as bytes. The paper gives each branch its own keys and values, so the true cache is larger than this single-set figure; I did not find the paper's exact cache size.

For prefill and training: the number of query-key products for a 64k causal sequence is about $2.15\times10^{9}$ for full attention against $2.34\times10^{8}$ for the NSA configuration, $9.2\times$ fewer (my count; the compression step has its own cost, which I did not include). The paper's measured $9.0\times$ forward speedup is the same ballpark.

## Contrast with DeepSeek Sparse Attention (Chapter 59)

Chapter 59 summarised DSA from DeepSeek-V3.2 (December 2025). Facts about DSA below come from that chapter, facts about NSA from this one.

| | NSA | DSA |
|---|---|---|
| Granularity of selection | blocks of $l'=64$ tokens | individual tokens (top-$k$ with $k=2048$) |
| How relevance is scored | the query's attention on compressed keys (shared with the compressed branch) | a separate small "indexer" with its own heads and a ReLU, trained with a KL loss to imitate the main attention |
| Other branches | compression and sliding window, mixed by learned gates | selected tokens only (the chapter describes no other branches) |
| Introduced | in pretraining ("native") | added to an existing model by continued training |
| Built on | GQA | MLA in multi-query mode |

Both reduce per-query reads from $O(t)$ to a fixed budget; NSA keeps a cheap coarse view of everything and a gate to blend views, while DSA keeps one precise selection and a separate scorer. Which is better in general is not something either paper settles.

## Run it yourself

```bash
python3 book/code/ch65_sparse_attention.py
```

The script (numpy only, a few seconds):

1. prints the 16x16 masks for full, sliding-window and window-plus-global attention (136, 58, 81 pairs);
2. Longformer arithmetic: $8\times$ fewer pairs at $n=4096$, $w=512$, receptive fields 6,144 / 12,288 / 24,576;
3. a toy NSA with a compression MLP, block scoring by equation 9, GQA head-summed scores, forced initial and local blocks, top-$n$ selection, a window and sigmoid gates; at position 500 of 512 it reads 193 keys instead of 501;
4. sanity checks: selecting all blocks equals full attention, an oversized window equals full attention, and equation 9 reduces to $\mathbf p^{\mathrm{cmp}}$ when $l'=l=d$ (all asserted, differences about $0$);
5. the paper-scale key counts (2,046 / 2,558 / 3,582 / 5,630) and the $9.2\times$ pair count for a 64k sequence;
6. the equation 9 index caveat described above.

Try changing $n$ in the toy and watching how many keys are read; with $n$ equal to all blocks the selected branch becomes full attention.

## Why it matters / what to remember

- Attention cost is quadratic; sliding windows make it linear but forget far away, global tokens patch that for encoders.
- NSA reads three small sets per query: a compressed map of the whole past, a few exactly read blocks chosen by that map, and the recent window.
- Learned sigmoid gates blend the branches, and each branch has its own keys and values to avoid shortcut learning.
- The design is built around hardware: blocks (contiguous reads), GQA-shared selection, and decoding that is limited by memory reads.
- At 64k context the paper-configured NSA reads about 5.6k keys, an expected $11.6\times$ speedup in memory access, and the gain is capped by the compression stride at long length.

## Common misunderstandings

- "Sliding-window attention can only see the window." Not across layers: after $\ell$ layers information can travel $\ell\times w$ tokens, though signals get diluted.
- "NSA throws away old tokens." It keeps a compressed summary of every block and can reopen any block in full detail.
- "The gates are a softmax over the branches." They are independent sigmoids, so they need not sum to 1.
- "Sparse attention is only an inference trick." NSA's point is that it is trained sparse from the start, and the paper reports training speedups too.
- "The 11.6x is a measured wall-clock result." The paper calls it an expected speedup computed from memory-access volume; the measured numbers are $9.0\times$ forward and $6.0\times$ backward at 64k.

## Check your understanding

**1.** A causal sequence has 1,000 tokens. How many query-key pairs does full attention compute? And a sliding window of 100 (ignoring the first 100 rows' ramp-up)?

<details><summary>Show solution</summary>

Full: $1000\cdot1001/2=500{,}500$. Window: about $1000\times100=100{,}000$ (slightly fewer because early rows have fewer than 100 earlier tokens), roughly 5x fewer.

</details>

**2.** A 24-layer Longformer-style model with window 256 and no dilation: how far can information travel? With dilation 3?

<details><summary>Show solution</summary>

$\ell\times w=24\times256=6144$ tokens; with dilation $d=3$ the receptive field is $\ell\times d\times w=18{,}432$.

</details>

**3.** With $l=32$, $d=16$, $n=16$, $l'=64$, $w=512$, how many keys does NSA read at context $s=32{,}768$ and what is the expected speedup?

<details><summary>Show solution</summary>

$\lfloor(32768-32)/16\rfloor=2046$ compressed, $1024$ selected, $512$ window: $3582$ (paper table: 3,584). Speedup $32768/3582=9.15$ (paper: $9.1\times$).

</details>

**4.** Why does NSA add up the block scores of all heads in a GQA group before choosing blocks?

<details><summary>Show solution</summary>

All heads in a group share the same keys and values in the cache. If each head picked its own blocks, the union of their choices would have to be loaded, erasing the memory saving. A shared choice keeps the loaded set small.

</details>

**5.** Gates $(g^{\mathrm{cmp}},g^{\mathrm{slc}},g^{\mathrm{win}})=(0.1,0.7,0.4)$ and branch outputs $(2,1,5)$. What is $\mathbf o^*$, and do the gates need to sum to 1?

<details><summary>Show solution</summary>

$0.1\cdot2+0.7\cdot1+0.4\cdot5=0.2+0.7+2.0=2.9$. They sum to 1.2 here and need not sum to 1: each is an independent sigmoid.

</details>

**6.** In Longformer, a classification task puts global attention on the classification token only. About how many extra query-key pairs does that add for $n=4096$?

<details><summary>Show solution</summary>

$2gn$ with $g=1$ (the token attends to everything and everything attends to it) is about $2\times4096=8192$ pairs, negligible against the $2.1\times10^{6}$ window pairs of $w=512$.

</details>

## Source papers

- arXiv 2502.11089, "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention", Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, Wangding Zeng (DeepSeek-AI, Peking University, University of Washington). Submitted 16 February 2025; I read the arXiv HTML (the abstract page lists v1 and v2). Method is Section 3, configuration in Sections 4.1 and 5, decoding counts in Table 4.
- arXiv 2004.05150, "Longformer: The Long-Document Transformer", Iz Beltagy, Matthew E. Peters, Arman Cohan. Submitted 10 April 2020 (the abstract page lists v1 and v2). Attention pattern in Section 3.1.

Read in this order: Longformer Section 3.1 (two pages), then NSA Section 2 (why), Section 3.2 and 3.3 (what), Section 5 (the speed numbers), then Chapter 59's DSA entry to compare.

Not verified by me: the exact architecture of the compression MLP $\varphi$ and of the gate MLP; the equation 9 index convention (see caveat above); how the forced initial and local blocks are chosen precisely (my toy takes the first block and the last two blocks); the 260B versus 270B token count (the paper itself says 260B in the introduction and 270B in Section 4.1 and does not reconcile them); the kernel-level speedups (I did not run any GPU code); whether the independent keys and values triple the KV cache (I did not find a cache-size number).

## What's next

To see how the reasoning models that need such long contexts are trained, read Chapters 50 and 51; for the feed-forward half of the same transformer block, Chapter 64.

## References

[1] Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., et al. (2025). Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 23078-23097. arXiv:2502.11089. <https://arxiv.org/abs/2502.11089>

[2] Beltagy, I., Peters, M. E., Cohan, A. (2020). Longformer: The Long-Document Transformer. arXiv preprint arXiv:2004.05150. <https://arxiv.org/abs/2004.05150>
