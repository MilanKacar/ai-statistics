# Chapter 62: GQA, the KV Cache and PagedAttention - How LLM Serving Fits in Memory

## ELI5 (the one-minute version)

Imagine a call centre where each caller is a conversation with an AI. Every time the AI says a new word, it must glance back at its notes on everything that was said earlier in that conversation. Those notes are the **KV cache**. One caller's notes are a pile of index cards, and the pile grows by a card with every word.

Two things go wrong. First, each card is fat: every one of the AI's 40 "attention heads" writes its own card per word, in every one of its 40 layers. The piles get huge, and the desk (the GPU memory) holds only a few piles. **GQA** (grouped-query attention) fixes this by letting several heads share one card. Eight heads might read the same card instead of writing eight, so the piles get five times thinner and the model still reads about as well.

Second, the call centre reserved a big locker for every caller, big enough for the longest conversation allowed, even though most conversations are short. Most of each locker sits empty and nobody else may use it. **PagedAttention** replaces the huge lockers with small identical drawers, handed out one at a time as the conversation grows, with a little index telling the AI which drawers belong to which caller. Empty space nearly disappears, and when two callers start from the same script, they can share the drawers that hold it.

**What problem did the authors have?** Serving many users at once is limited by memory for the notes, not by arithmetic. GQA makes the notes smaller. PagedAttention stops wasting the memory that is left.

## Where the analogy breaks

The analogy gets right that the notes grow with every word and that reserving space for the worst case wastes most of it. What it hides: the "cards" are not text but vectors (keys and values) of hundreds of numbers, and the AI re-reads all of them, in every layer, to produce each single word, so the problem is also about how fast the desk can be read, not only how big it is. Sharing cards in GQA is also not free: heads that share a card lose some of their individuality, which is why the sharing is done in groups and not by everyone at once. And the drawers of PagedAttention are not a metaphor for convenience only: they are literally the paging trick of an operating system.

## What you need first

- **Attention, queries, keys, values** (Chapter 29): the cache stores exactly the keys and values of that chapter.
- **Multi-head attention and shapes**: heads, head size $d_h$, layers. The earlier KV-cache comparison picture in Chapter 52 shows MHA, GQA and MQA side by side.
- **GPU memory hierarchy and memory-bound operations** (Chapter 54): why moving data, not arithmetic, is the slow part.
- **Why generation is sequential** (Chapter 57 on speculative decoding): one token per step is what makes decoding memory-bound.
- **Expectation** (Chapter 7): the average waste of a paged allocator is an expectation over request lengths.
- **Bytes and numbers**: a 16-bit number takes 2 bytes; 1 KiB $=1024$ bytes, 1 GiB $=1024^3$ bytes.

## The backstory

Before Transformers could be served cheaply, someone had to look at what the GPU actually does while generating text. The GQA paper (arXiv 2305.13245) opens with the answer: "Autoregressive decoder inference is a severe bottleneck for Transformer models due to the memory bandwidth overhead from loading decoder weights and all attention keys and values at every decoding step." [1] The vLLM paper (arXiv 2309.06180) says the same from the systems side: generating one token at a time "makes the workload memory-bound, underutilizing the computation power of GPUs" [2].

A first fix came from **multi-query attention** (MQA, Shazeer 2019 [3]): keep many query heads but only one key head and one value head. That cuts the cache by a factor of $H$ (the number of heads), but the GQA authors note that MQA "can lead to quality degradation and training instability" [1], and that it is wasteful to train a separate model just for fast serving. Many public models (T5, LLaMA at the time) used plain multi-head attention (MHA). GQA is the in-between: $G$ groups of query heads, one key/value head per group. The authors also show how to *convert* an existing MHA checkpoint with a small amount of extra training instead of starting from scratch [1].

The second problem is about management, not model design. The vLLM paper observes that existing systems store each request's KV cache in one contiguous tensor and, because the output length is unknown, "statically allocate a chunk of memory for a request based on the request's maximum possible sequence length" [2]. Their profiling found that "only 20.4% - 38.2% of the KV cache memory is used to store the actual token states in the existing systems" [2]. The rest is reserved-but-unused slots, internal fragmentation (over-provisioning) and external fragmentation (gaps between chunks).

## The core idea in plain words

**GQA.** Attention has $H$ query heads. Normally there are also $H$ key heads and $H$ value heads. GQA keeps $H$ query heads but only $G$ key heads and $G$ value heads, where $G$ divides $H$. Query heads are split into $G$ groups of $H/G$; all heads in a group look at the same keys and values.

```
MHA  (G = H)      GQA  (1 < G < H)       MQA  (G = 1)

q q q q q q q q    q q q q | q q q q     q q q q q q q q
| | | | | | | |    \ \ / / | \ \ / /      \ \ \ \ / / / /
k k k k k k k k     k     |    k             k   (one)
v v v v v v v v     v     |    v             v
8 KV heads          2 KV heads              1 KV head
cache x 1           cache x 1/4             cache x 1/8
```

**PagedAttention.** Cut each request's KV cache into **blocks** of $B$ tokens (vLLM's default is 16). A block table maps "the $j$-th chunk of this request" to "whichever physical block of GPU memory holds it". Blocks are handed out only when needed, so unused space is limited to the last, partly filled block. Two requests (or two samples from the same prompt) may point to the same physical block and use a **reference count** to know when it can be freed. If one of them must write into a shared block, a **copy-on-write** step first gives it a private copy.

```
logical blocks of a request       block table        physical GPU memory
[tok 1-4][tok 5-8][tok 9-10 ..]   0 -> block 7       [blk0][blk1][blk2][blk3]...
     0        1         2         1 -> block 1         ^           (scattered)
                                  2 -> block 3
```

This is exactly how an operating system gives each program the illusion of one long contiguous memory while using scattered physical pages. The paper says: "one can think of blocks as pages, tokens as bytes, and requests as processes" [2].

## The full picture: two diagrams, then a layer-by-layer walk

First, the GQA attention layer.

{{diagram:62_gqa_heads|One attention layer with 8 query heads in 2 groups: all heads keep their own queries, but each group shares one cached key head and one cached value head. Tap any block for shapes, formula and a worked number.}}

**Walking through the diagram, layer by layer**

1. **Hidden states** $(T,d)$. The table of token vectors entering the attention layer. For the vLLM paper's OPT-13B this is $d=5120$ numbers per token. Nothing about GQA changes this input.
2. **Query projection $W_Q$.** It makes one query vector per query head, $H$ of them per token. GQA keeps all $H$ because queries are not stored in the cache (a query is used once, for the current token only), so they cost nothing in memory-over-time. In the toy picture $H=8$.
3. **Key and value projections $W_K,W_V$.** Only $G$ key heads and $G$ value heads are computed (toy: $G=2$). This is where the saving happens. When converting an MHA checkpoint, the paper builds each group's projection by mean-pooling the original heads of the group (Figure 1 and Section 2.2 of [1]).
4. **KV cache.** Every token's $G$ keys and $G$ values, in every layer, are kept. Its size per token is $2\cdot\text{layers}\cdot G\cdot d_h\cdot\text{bytes}$, shrunk by $H/G$ compared with MHA.
5. **Group 0.** Query heads 0-3 each compute their own softmax weights, all against the same $K_0$, and average the same $V_0$. Different queries can still focus on different tokens.
6. **Group 1.** The same for heads 4-7 with $K_1,V_1$. The rule is: head $h$ belongs to group $\lfloor h/(H/G)\rfloor$.
7. **Concatenate.** The $H$ head outputs are laid side by side to width $H\,d_h$, exactly as in MHA.
8. **Output projection $W_O$.** Mixes the heads back to width $d$. Unchanged by GQA.
9. **Attention output.** Same shape as the input, so the rest of the transformer block does not know GQA is used. The residual connection adds it to the stream.

**How the pieces fit together.** Follow one new token. Its hidden state is projected into 8 queries but only 2 new keys and 2 new values. The 2 new keys and values are appended to the cache. Each group of 4 queries then reads its group's whole cached column of keys, computes 4 separate attention patterns, and averages the cached values. Eight outputs are glued, projected, and added to the residual stream. Compared with MHA, the only visible differences are fewer cache entries to write and, more importantly, fewer to read at every later step.

Second, the PagedAttention memory layout.

{{diagram:62_paged_block_table|Two samples from one prompt in vLLM. Each sample has a block table from logical blocks to physical blocks; the prompt block is shared (reference count 2) and the last block was copied on write. Tap any block.}}

**Walking through the diagram, layer by layer**

1. **Sample A1 (logical blocks).** A sequence of $n$ tokens occupies $\lceil n/B\rceil$ logical blocks, filled left to right. With $B=4$ and a 7-token prompt, block 0 holds 4 tokens, block 1 holds 3 and one slot is waiting for the first generated token.
2. **Sample A2.** A second output for the same request (parallel sampling). Its prompt blocks hold the same keys and values as A1's.
3. **Block table A1.** The page table: logical block $\to$ physical block id and number of filled slots. After the samples diverged, A1 points to block 7 (shared) then block 3 (its own copy).
4. **Block table A2.** Points to block 7 (shared) then block 1.
5. **GPU block pool.** One large region of memory cut into equal blocks, with a free list. Because all blocks have equal size, no free block is "too small" for a request, so external fragmentation disappears.
6. **Block 7, reference count 2.** The shared prompt block. The count says two tables point here, so it must not be freed or overwritten.
7. **Block 3, reference count 1.** A1's private copy, made when A1 first wrote into the shared last block.
8. **Block 1, reference count 1.** The original shared block, now only A2's, so A2 can write into it directly.
9. **PagedAttention kernel.** Attention is computed block by block, reading each block wherever the table says. The result equals ordinary attention (we derive this below).
10. **Output $o_i$.** Same numbers as contiguous attention would give. The new token's keys and values are written into the last block of its table.

**How the pieces fit together.** A request arrives with a 7-token prompt. vLLM takes two free blocks from the pool (say 7 and 1), records them in the block table, and runs prefill. Decoding writes into the free slot of block 1; the next token needs a new block, so a third block is pulled from the free list. If a second sample is requested, a second table is created pointing at the same prompt blocks with their counts raised to 2. The first time either sample writes into a shared block, a copy is made. When a request ends, all its blocks go back to the free list (blocks with a nonzero count after decrement stay).

## The math, simplified

### The KV cache size formula

The vLLM paper (Section 3, "Large KV cache" of [2]) computes the cache of one token as $2\times5120\times40\times2$ bytes for OPT-13B. In general:

$$\text{bytes per token}=\;2\;\times\;n_{\text{layers}}\;\times\;n_{\text{kv}}\;\times\;d_h\;\times\;b ,$$

and for a sequence of $T$ tokens multiply by $T$.

**Reading it like a sentence:**

- The leading $2$: one key vector and one value vector per token.
- $n_{\text{layers}}$: every layer has its own cache.
- $n_{\text{kv}}\,d_h$: the width of the stored keys (and values). For MHA, $n_{\text{kv}}=H$ and $H\,d_h=d$, the hidden size, which is why the paper writes $2\times5120\times40\times2$. For GQA it is $G\,d_h$, for MQA just $d_h$.
- $b$: bytes per stored number (2 for FP16). Quantising the cache to 1 byte halves everything.
- Units check: layers $\times$ numbers-per-layer $\times$ bytes $=$ bytes per token.

**In numbers.** Toy: a tiny model with 2 layers, 4 KV heads of size 8, FP16: $2\cdot2\cdot4\cdot8\cdot2=256$ bytes per token, so 100 tokens take 25.6 kB. Real scale, the paper's OPT-13B: $2\cdot5120\cdot40\cdot2=819{,}200$ bytes $=800$ KiB per token, so a 2048-token request needs $819{,}200\cdot2048=1.68\times10^9$ bytes, i.e. 1.56 GiB (the paper rounds to "1.6 GB"). In plain words: one long conversation eats about a tenth of a 16 GB GPU, and a 40 GB A100 that already holds 26 GB of weights has room for only about 12 GB of cache, which is 7.7 such requests (our arithmetic).

### MHA, GQA, MQA as one family

The GQA paper [1] defines: GQA divides query heads into $G$ groups, each sharing a key head and a value head; GQA-$G$ with $G=1$ is MQA and GQA-$H$ is MHA. Going from MHA to MQA "reducing $H$ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of $H$" [1]. For GQA the factor is $H/G$.

$$\text{cache}_{\text{GQA-}G}=\frac{G}{H}\;\text{cache}_{\text{MHA}},\qquad o_h=\operatorname{softmax}\!\Big(\frac{q_h\,K_{g(h)}^{\top}}{\sqrt{d_h}}\Big)V_{g(h)},\quad g(h)=\Big\lfloor \frac{h}{H/G}\Big\rfloor .$$

**Reading it like a sentence:**

- The first equation is the saving: with $G$ cached heads instead of $H$, the cache scales by $G/H$.
- $g(h)$ is the group of query head $h$ (a labelling convention of ours; the paper says only that groups share a key and value head). All heads with the same $g$ read the same $K_g,V_g$.
- Take away the sharing ($G=H$) and you get ordinary MHA again; push to $G=1$ and every head reads one key/value, the MQA extreme.
- Shapes: $q_h\in\mathbb R^{d_h}$, $K_g,V_g\in\mathbb R^{T\times d_h}$, $o_h\in\mathbb R^{d_h}$.

**In numbers.** Toy: $H=8,G=2$ gives groups $\{0,1,2,3\}$ and $\{4,5,6,7\}$ and a cache $2/8=1/4$ the size. Real scale (head count 40 is my assumption for an OPT-13B-sized model with $d_h=128$): MHA 800 KiB/token, GQA-8 $=2\cdot40\cdot8\cdot128\cdot2=163{,}840$ B $=160$ KiB, MQA $=20$ KiB. So GQA-8 is 5 times thinner and the 12 GiB budget goes from 7.7 to 38.4 full 2048-token requests. A different example, "70B-style" (80 layers, 64 query heads, 8 KV heads, head size 128 from public model cards, not verified in the papers I read; the Llama 2 paper [4] confirms only 8 KV projections for GQA and 4k context): 320 KiB/token with GQA versus 2560 KiB with MHA, i.e. a 4096-token request needs 1.25 GiB instead of 10 GiB.

### Uptraining: turning an MHA checkpoint into GQA

The paper's recipe has two steps: convert the checkpoint, then continue pre-training for a small fraction $\alpha$ of the original steps. Conversion is by mean pooling the projection matrices of the heads in each group:

$$W_K^{(g)}=\frac{1}{H/G}\sum_{h\in\text{group }g}W_K^{(h)},\qquad W_V^{(g)}=\frac{1}{H/G}\sum_{h\in\text{group }g}W_V^{(h)} .$$

**Reading it like a sentence:**

- Each new shared head is the average of the old heads it replaces. The paper says mean pooling "works better than selecting a single key and value head or randomly initializing new key and value heads from scratch", and gives the intuition that the results are "ordered by the degree to which information is preserved from the pre-trained model" [1].
- Choosing just one head ("First") is the next best; random initialisation (throwing everything away) is worst.
- After conversion, the model is pre-trained for a proportion $\alpha$ of its original steps; the paper uses $\alpha=0.05$ (about 600 TPUv3 chip-days for T5-XXL) [1].
- Shapes: if each $W^{(h)}\in\mathbb R^{d\times d_h}$ then the pooled matrix is also $d\times d_h$, and there are $G$ of them.

**In numbers.** Toy: two heads have a weight entry of $1$ and $3$; the pooled head has entry $2$. Real scale: the paper's Table 1 on T5 [1] (encoder-decoder, summarisation, translation and QA datasets) reports inference time per sample 1.51 s for MHA-XXL, 0.24 s for MQA-XXL and 0.28 s for GQA-8-XXL, with average scores 47.2, 46.6 and 47.1. In plain words: on that benchmark, GQA-8 took about 19% of the MHA time (0.28/1.51) and MQA about 16% (0.24/1.51) and lost 0.1 point of the average score, whereas MQA lost 0.6 points. Our arithmetic from the table; the paper's caveats are that Rouge is a flawed metric and encoder-decoder models were tested.

### Decoding is memory-bound

Generating one token with batch size $B_s$ (we write $B_s$ for the number of concurrent requests, not to be confused with the block size $B$) needs about $2P$ floating-point operations per request for the weights ($P$ parameters) and must read all weights once plus every request's cache:

$$\text{FLOPs per step}\approx 2P\,B_s,\qquad \text{bytes per step}\approx P\,b+B_s\,c\,T,\qquad \text{intensity}=\frac{\text{FLOPs}}{\text{bytes}}=\frac{2P\,B_s}{P\,b+B_s\,c\,T}$$

where $c$ is the cache bytes per token and $T$ the context length.

**Reading it like a sentence:**

- The $2P$ rule of thumb (two operations per weight per token) is our standard approximation, not a number from these papers.
- The weights are read once per step and shared by all requests in the batch, which is why batching helps: $P\,b$ is divided among $B_s$ requests.
- The cache term $B_s\,c\,T$ is read per request, so batching cannot amortise it.
- As $B_s\to\infty$, intensity tends to $2P/(c\,T)$: a ceiling set by cache size per sequence. Shrink $c$ with GQA and the ceiling rises by $H/G$.

**In numbers.** For OPT-13B in FP16 ($P=13\times10^9$, weights 26 GB as in the paper's Table 1, context 2048, $c=800$ KiB): at $B_s=1$, bytes per step are $26+1.7$ GB, intensity $0.94$ FLOPs per byte; at $B_s=16$, intensity $7.9$; at $B_s=64$, $12.5$ (the 40 GB card could not actually hold 64 caches, so memory capacity limits you before that). The large-batch ceiling is $26\times10^9/1.68\times10^9=15.5$ for MHA and $77.5$ for GQA-8 (our arithmetic, same 40-head assumption). An A100 needs roughly 200 FLOPs per byte to be compute-bound (about 312 TFLOP/s over 1.5 TB/s; spec-sheet recollection, not from the papers). In plain words: even at huge batch sizes the GPU is mostly waiting for memory, and shrinking the cache helps both capacity and speed. At 1.5 TB/s, one step at batch 1 needs at least $27.7\,\text{GB}/1.5\,\text{TB/s}\approx18.5$ ms.

### Block-wise attention (PagedAttention's formula)

The vLLM paper's Equation 3 [2] is ordinary causal attention; its Equation 4 rewrites it per block. With block size $B$, key block $K_j=(k_{(j-1)B+1},\dots,k_{jB})$ and similarly $V_j$:

$$\begin{aligned}
a_{it}&=\frac{\exp(q_i^{\top}k_t/\sqrt d)}{\sum_{u=1}^{i}\exp(q_i^{\top}k_u/\sqrt d)},\qquad o_i=\sum_{t=1}^{i}a_{it}\,v_t \quad\text{(paper Eq. 3)}\\
A_{ij}&=\frac{\exp(q_i^{\top}K_j/\sqrt d)}{\sum_{j'=1}^{\lceil i/B\rceil}\exp(q_i^{\top}K_{j'}\mathbf 1/\sqrt d)},\qquad o_i=\sum_{j=1}^{\lceil i/B\rceil}V_jA_{ij}^{\top}\quad\text{(paper Eq. 4)}
\end{aligned}$$

**Reading it like a sentence:**

- $A_{ij}$ is a row vector of the $B$ attention weights belonging to block $j$; $\mathbf 1$ is a column of ones that sums the exponentials inside a block, so the denominator is still the total over all tokens.
- The two formulas are the same numbers grouped differently: block $j$ contributes the partial sum of its own tokens. Take away the grouping and nothing changes mathematically; the point is only that each block can be read from anywhere.
- Shapes: $K_j,V_j\in\mathbb R^{d\times B}$ (the $B$ key or value vectors of the block as columns, as in the paper's definition), $A_{ij}\in\mathbb R^{1\times B}$, $V_jA_{ij}^\top\in\mathbb R^{d}$, so $o_i\in\mathbb R^{d}$.

**In numbers.** Toy: context of 10 tokens, $B=4$: three blocks of 4, 4 and 2 tokens. Real scale: a 2048-token context at $B=16$ is $2048/16=128$ blocks, which is 128 separate reads in the kernel. The paper chose $B=16$ as "large enough to efficiently utilize the GPU and small enough to avoid significant internal fragmentation" [2].

## A tiny worked example by hand

**GQA by hand.** One group, $d_h=2$, three cached tokens. Keys $K_0=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}$, values $V_0=\begin{pmatrix}1&0\\0&2\\3&1\end{pmatrix}$. Two query heads in the group: $q_A=(1,0)$ and $q_B=(0,1)$.

Head A: scores $q_AK_0^\top/\sqrt2=(0.7071,\,0,\,0.7071)$. Exponentials $(2.0281,\,1,\,2.0281)$ with sum $5.0562$, weights $(0.4011,\,0.1978,\,0.4011)$. Output $=0.4011(1,0)+0.1978(0,2)+0.4011(3,1)=(1.6044,\,0.7967)$.

Head B: scores $(0,\,0.7071,\,0.7071)$, weights $(0.1978,\,0.4011,\,0.4011)$, output $=(1.4011,\,1.2033)$.

The two heads got different answers from the same cached keys and values: only the queries differed. In plain words: sharing the keys and values does not force the heads to look at the same thing. The cache holds 3 keys and 3 values for the group rather than 6 and 6.

**Block table by hand** (the paper's Figure 6 setting: block size 4, 7-token prompt, free blocks in the order 7, 1, 3). Prefill takes blocks 7 and 1: table $[7,1]$, filled $[4,3]$. First decoded token fills the last slot of block 1: filled $[4,4]$. Second decoded token has no room, so block 3 is allocated: table $[7,1,3]$, filled $[4,4,1]$. Fork a second sample from the 7-token prompt (before decoding): both tables point to $[7,1]$, counts $\{7:2,\,1:2\}$. Sample A1 writes first: block 1 has count 2, so it is copied to a new block 3, A1's table becomes $[7,3]$ and count of block 1 falls to 1; A2 then writes into block 1 directly. Final counts $\{7:2,1:1,3:1\}$: three physical blocks serve two samples instead of four.

**Parallel sampling at real size** (our arithmetic): prompt 1000 tokens, 4 samples each generating 200 tokens, $B=16$. Without sharing each sample holds $\lceil1200/16\rceil=75$ blocks, total 300. With sharing, the 62 full prompt blocks are stored once; each sample owns its copy of the 63rd block (8 prompt tokens plus 8 generated) and 12 more blocks: $62+4\cdot13=114$ blocks, a 62% reduction.

## Derive it step by step

### 1. Why batching alone cannot make decoding compute-bound

We derive the intensity ceiling above, every line.

1. FLOPs for one decoding step of a batch of $B_s$ requests: each request needs a matrix-vector product with all weights, about $2P$ operations. Total $2PB_s$ (attention FLOPs are ignored; they add about $1$ FLOP per cached byte, which changes the OPT-13B ceiling from 15.5 to about 16.5).
2. Bytes moved: the weights are loaded once for all $B_s$ requests (matrix times $B_s$ vectors): $Pb$ bytes. Each request's cache must be read in full: $c\,T$ bytes, total $B_s\,c\,T$.
3. Intensity $I(B_s)=\dfrac{2PB_s}{Pb+B_scT}$.
4. Divide numerator and denominator by $B_s$: $I=\dfrac{2P}{Pb/B_s+cT}$.
5. As $B_s\to\infty$ the term $Pb/B_s\to0$, so $I\to\dfrac{2P}{cT}$.
6. Since $I(B_s)$ is increasing in $B_s$ (the denominator shrinks), $2P/(cT)$ is an upper bound. If this bound is below the GPU's balance point (about 200 FLOP/B), decoding is memory-bound for every batch size.
7. With GQA, $c\to c\,G/H$, so the bound rises by $H/G$: $15.5\to77.5$ for $G/H=1/5$.

### 2. Block-wise attention equals ordinary attention

1. Start from $o_i=\sum_{t\le i}a_{it}v_t$ with $a_{it}=e^{s_t}/Z$, $s_t=q_i^\top k_t/\sqrt d$, $Z=\sum_{u\le i}e^{s_u}$.
2. Split the index set $\{1,\dots,i\}$ into blocks $\mathcal B_j=\{(j-1)B+1,\dots,\min(jB,i)\}$. A sum over all indices is the sum over blocks of sums inside blocks, so $Z=\sum_j\sum_{t\in\mathcal B_j}e^{s_t}$ (this is the paper's $\sum_jq_i^\top K_j\mathbf 1$ term).
3. Likewise $o_i=\sum_j\sum_{t\in\mathcal B_j}a_{it}v_t=\sum_jV_jA_{ij}^\top$ where $A_{ij}=(a_{it})_{t\in\mathcal B_j}$.
4. Nothing was approximated: only the order of summation changed, so the output equals the contiguous result up to floating-point rounding. The same grouping idea underlies FlashAttention (Chapter 54), which additionally keeps running maxima for numerical safety.

### 3. How much memory a paged allocator wastes

1. A request with $n$ tokens needs $\lceil n/B\rceil$ blocks, i.e. $B\lceil n/B\rceil$ slots, so wasted slots $w=B\lceil n/B\rceil-n\in\{0,\dots,B-1\}$.
2. If $n\bmod B$ is roughly uniform, $\mathbb E[w]\approx(B-1)/2$. For $B=16$ that is $7.5$ slots.
3. Relative to a request of length $n$ the waste fraction is $7.5/(n+7.5)$: $1.5\%$ at $n=500$, $7.0\%$ at $n=100$.
4. A contiguous allocator that reserves $T_{\max}=2048$ slots wastes $T_{\max}-n$: for $n=500$, $1548$ slots, i.e. $75.6\%$ of the reservation is empty. These are our arithmetic; the paper measures $20.4$-$38.2\%$ of KV memory actually in use for the baseline systems [2].

### Try to reconstruct it yourself

A 70B-style model has 80 layers, 8 KV heads, head size 128, FP16 (hypothetical config as above). A GPU node has 160 GiB free for the cache. (a) How many bytes per token? (b) How many 4096-token requests fit with a contiguous max-length reservation of 4096? (c) If the average real length is 1024 and the block size is 16, roughly how many fit with paging, ignoring all other overheads?

<details><summary>Show solution</summary>

(a) $2\cdot80\cdot8\cdot128\cdot2=327{,}680$ bytes $=320$ KiB. (b) Each request reserves $4096\times320\text{ KiB}=1.25$ GiB, so $160/1.25=128$ requests. (c) A paged request of 1024 tokens uses $1024$ slots (exactly 64 full blocks; in general at most $15$ extra), i.e. $0.3125$ GiB, so $160/0.3125=512$ requests, 4 times as many. The ratio is simply $4096/1024$; the paging gain is $T_{\max}/\bar n$ when requests are short.

</details>

## What actually changed vs. before

| | Multi-head attention | MQA | GQA-8 (uptrained) | Contiguous KV cache | PagedAttention (vLLM) |
|---|---|---|---|---|---|
| KV heads | $H$ | 1 | 8 | - | - |
| Cache per token | $\times1$ | $\times1/H$ | $\times8/H$ | reserved for max length | allocated per block on demand |
| Quality (paper) | best | lower (needs uptraining) | close to MHA | - | accuracy unchanged |
| Speed (paper) | 1.51 s per sample (T5-XXL) | 0.24 s | 0.28 s | - | 2-4x throughput vs FasterTransformer and Orca at same latency |
| Memory waste | - | - | - | only 20.4-38.2% of KV memory holds tokens | waste only in the last block of each request |

Sources: GQA paper Table 1 (times and scores are for T5-XXL, 5% uptraining) and the vLLM abstract and Figure 2.

## Run it yourself

```
python3 book/code/ch62_kv_cache.py
```

The script (numpy only, well under a second) prints:

1. A KV-cache calculator: it reproduces the paper's 800 KiB per token for OPT-13B, 1.6 GB for 2048 tokens and the 15.7K slots in 12 GB, then compares MHA, GQA-8 and MQA.
2. The memory-bound table: bytes per step, milliseconds at 1.5 TB/s and FLOPs per byte for several batch sizes, plus the large-batch ceilings 15.5 / 77.5 / 619.9.
3. A toy GQA layer that matches an MHA layer whose key and value heads are copies, with cache $H/G$ times smaller, and the mean-pooling conversion.
4. A toy paged allocator (block table, free list, reference counts, copy-on-write) replaying the paper's Figure 6 and Figure 8 examples, followed by contiguous max-length reservation versus paging on random request lengths (these lengths are assumptions of ours, not from the paper).

## Why it matters / what to remember

- Decoding is limited by memory traffic: every new token re-reads the weights and the whole KV cache.
- Cache bytes per token $=2\cdot\text{layers}\cdot n_{\text{kv}}\cdot d_h\cdot b$; memory per request grows linearly with context.
- GQA keeps all query heads but shares key and value heads in groups of $H/G$, cutting the cache by $H/G$; MHA and MQA are its two ends.
- Uptraining an MHA checkpoint: mean-pool the heads of each group, then continue pre-training briefly (5% in the paper).
- PagedAttention stores the cache in fixed-size blocks behind a block table, so waste is at most one block per request, and shared prompts or beams use reference counts and copy-on-write.

## Common misunderstandings

- "GQA reduces the number of attention heads." No: the query heads remain; only keys and values are shared.
- "GQA speeds up training." The paper's motivation is inference memory bandwidth; it targets decoder inference.
- "PagedAttention changes the attention result." It reorders memory, not maths; vLLM says it does so "without affecting the model accuracy at all" [2].
- "The KV cache is something GQA or paging eliminates." It still exists and still grows with context; both techniques only make it smaller or less wasted.
- "The 2-4x vLLM speed-up comes from a faster kernel." It comes mostly from fitting more requests into memory per batch.

## Check your understanding

**1. Cache size.** A model has 32 layers, 32 query heads with head size 128, FP16. How many KiB per token with MHA and with GQA-8? How many GiB for one 8192-token request in each case?

<details><summary>Show solution</summary>

MHA: $2\cdot32\cdot32\cdot128\cdot2=524{,}288$ B $=512$ KiB per token; $8192\cdot512\text{ KiB}=4$ GiB. GQA-8: $2\cdot32\cdot8\cdot128\cdot2=131{,}072$ B $=128$ KiB; $1$ GiB. Ratio $H/G=4$. (Config chosen for the exercise, not a claim about a specific released model.)

</details>

**2. Pooling heads.** Two key-projection heads have rows $(2,4)$ and $(6,0)$. What is the mean-pooled head and what would "First" give?

<details><summary>Show solution</summary>

Mean: $((2+6)/2,\,(4+0)/2)=(4,2)$. "First" selects $(2,4)$. The paper reports mean pooling worked best, then first, then random initialisation.

</details>

**3. Block counts.** A request has 100 prompt tokens and generates 30 more. With $B=16$, how many blocks and how many wasted slots at the end? With a contiguous reservation of 2048 slots?

<details><summary>Show solution</summary>

130 tokens need $\lceil130/16\rceil=9$ blocks $=144$ slots, wasted $14$ ($9.7\%$ of the allocation). Contiguous: $2048-130=1918$ empty slots ($93.7\%$ of the reservation).

</details>

**4. Copy-on-write.** Three samples share a prompt that ends halfway through a block. The block has reference count 3. After all three write their first generated token, what are the counts and how many blocks exist for that position?

<details><summary>Show solution</summary>

The first writer sees count 3, copies (new block, original count 2). The second sees count 2, copies (original count 1). The third sees count 1 and writes in place. Final: three blocks for that position, each with count 1. Only blocks written by several sequences get copied, and only the final partial one needs it.

</details>

**5. Why is decoding not helped by a bigger GPU alone?** A GPU doubles FLOPs but keeps bandwidth. What happens to decoding speed at batch 1?

<details><summary>Show solution</summary>

Almost nothing: time per step is about bytes divided by bandwidth ($27.7$ GB at 1.5 TB/s is 18.5 ms in the OPT-13B example), and FLOPs hardly enter. (The vLLM paper makes a related point about capacity: from A100 to H100 the FLOPS increase by more than 2x while GPU memory stays at 80 GB maximum, so memory becomes the bigger bottleneck [2].)

</details>

## Source papers

- arXiv 2305.13245, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, Sumit Sanghai (Google Research). First submitted 22 May 2023; text read here is v3 (23 Dec 2023). Used: Sections 1, 2.1-2.2, 3.1-3.3, Table 1, Limitations.
- arXiv 2309.06180, "Efficient Memory Management for Large Language Model Serving with PagedAttention", Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica (UC Berkeley and others); SOSP 2023. Submitted 12 Sep 2023 (v1, the version read). Used: Sections 1-4 (4.1-4.5), Table 1, Figures 2, 6, 8, Section 7.2 (block size).
- Background only: the Llama 2 paper (arXiv 2307.09288 [4]) states that its 34B and 70B models use GQA with 8 KV projections and a 4k context; layer and head counts used in our "70B-style" example come from public model cards and were not verified in the papers read.

Reading order: GQA abstract and Figure 2, then Section 2.2; vLLM Figure 1 and 2, Section 3, then Sections 4.1-4.3 with Figures 5-6, then 4.4 for copy-on-write.

**Not independently verified:** speed-up figures for specific hardware beyond the paper's tables; the A100 compute peak (312 TFLOP/s) and the 2P-FLOPs rule are standard approximations, not from these papers; the 40-head assumption for OPT-13B.

## What's next

Chapter 63, **RoPE and Long Context**, covers the other thing that grows when you serve long inputs: how the model knows positions, and how to stretch a trained context window. Chapter 54 (FlashAttention) is the companion on the compute side of the same memory-bound story.

## References

[1] Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*. arXiv:2305.13245 (v3 read). <https://arxiv.org/abs/2305.13245>

[2] Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP 2023)*. arXiv:2309.06180 (v1 read). <https://arxiv.org/abs/2309.06180>

[3] Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv preprint arXiv:1911.02150. <https://arxiv.org/abs/1911.02150>

[4] Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., et al. (2023). Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv preprint arXiv:2307.09288. <https://arxiv.org/abs/2307.09288>
