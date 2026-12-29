# Chapter 54: FlashAttention Explained - Exact Attention Without the Memory Wall

## ELI5 (the one-minute version)

Imagine you are a cook in a huge restaurant. The ingredients you need live in a giant warehouse across the street. Your kitchen counter is tiny, but you can grab things from it instantly. The slow part of cooking is not chopping - it is walking to the warehouse.

A careless cook makes a recipe in three trips. Trip one: carry a huge tray of ingredients to the counter, do step one, and carry the whole finished tray back to the warehouse. Trip two: fetch the tray again, do step two, carry it back. Trip three: fetch it again, do step three. Almost all of the time goes into walking, and the tray is enormous.

A smart cook takes a small basket of ingredients to the counter and does step one, step two, and step three on that basket without leaving. Then the cook sets aside the finished bit and grabs the next basket. When the last basket is done, the cook adds all the pieces together, with a small correction so the portions come out right. The dish is exactly the same. The walking is a small fraction of what it was.

FlashAttention does this for the attention step of a Transformer. It gives the same answer as before, to the last decimal, but it never builds the giant tray.

**What problem did the authors have?** Attention was slow and memory-hungry on long inputs, and earlier "approximate" fixes cut the arithmetic but often did not make real programs faster, because the arithmetic was never the slow part - moving data was.

## Where the analogy breaks

The kitchen picture gets one thing right: the cost that matters is the walking, not the chopping, and a smart schedule can keep the cook at the counter. What it hides is that a GPU is not one cook but thousands of threads working at once, and that "the counter" (SRAM, 192 KB per streaming multiprocessor on an A100 according to the paper [1]) is tiny and shared in strict ways. It also hides the trickiest part: a recipe can be split into baskets only if the pieces can be added back together correctly. For softmax that is not obvious, because the last ingredient can change the portion size of everything cooked before it. The "small correction so the portions come out right" in the story is the rescaling factor derived below, and the whole chapter is really about why it works.

## What you need first

- **Matrix multiplication and shapes** (Chapter 19, linear algebra): attention is three matrix products, and every size argument below counts rows and columns.
- **Attention and softmax** (Chapter 29): the $\mathbf{Q},\mathbf{K},\mathbf{V}$ roles and why each output row is a weighted average of value rows.
- **Exponentials, logs and the log-sum-exp idea** (Chapter 21, information theory): softmax is $e^{x}$ divided by a sum, and the "subtract the max" trick is a log-sum-exp identity.
- **Backpropagation and the chain rule** (Chapter 25, statistics in neural networks): the backward section differentiates through a softmax.
- **Expectation as a weighted average** (Chapter 7): each attention output is an expected value of the value vectors under the softmax distribution.

## The backstory

Chapter 29 introduced attention [2]: for a sequence of $N$ tokens, every token looks at every other token, which creates an $N\times N$ table of scores. Doubling the context makes that table four times larger. This quadratic cost is the standard complaint about Transformers on long inputs.

The paper (arXiv 2205.14135) [1] opens by noting that many approximate attention methods (sparse, low-rank, and combinations) reduce the *arithmetic* to linear or near-linear in $N$, but "many of them do not display wall-clock speedup against standard attention." The authors' diagnosis: those methods count FLOPs (arithmetic operations) and ignore reads and writes of memory, which they call IO.

The key hardware fact, as the paper states it [1]: on modern GPUs, compute has out-paced memory speed, so most Transformer operations are bottlenecked by memory accesses. The paper gives the A100 as an example: 40-80 GB of high bandwidth memory (HBM) at 1.5-2.0 TB/s, versus 192 KB of on-chip SRAM per streaming multiprocessor (108 of them) at a bandwidth estimated around 19 TB/s. SRAM is about an order of magnitude faster than HBM and many orders of magnitude smaller.

The authors' proposal: make attention **IO-aware**. Count reads and writes between the slow big memory and the fast small memory, and design the algorithm to minimise them. The result is exact attention, not an approximation.

## The core idea in plain words

Standard attention does three separate jobs, and each one writes its result to slow memory before the next job reads it back:

```
Standard attention (paper's Algorithm 0)         FlashAttention (Algorithm 1)

HBM: Q K V                                       HBM: Q K V
  |  load                                          |  load a block of K,V
  v                                                |  then loop over blocks of Q
compute S = Q K^T  --> write S (N x N) to HBM      v
  |                                              on chip: S_ij = Q_i K_j^T
read S, softmax    --> write P (N x N) to HBM      on chip: exp, running max/sum
  |                                                on chip: O_i updated with P_ij V_j
read P, O = P V    --> write O to HBM              |  write only O_i, m_i, l_i back
                                                   v
(two N x N tables travel to and fro)             (the N x N table never leaves the chip)
```

Two obstacles had to be overcome, in the paper's words [1]: (i) "computing the softmax reduction without access to the whole input", and (ii) "not storing the large intermediate attention matrix for the backward pass". They use two established techniques (tiling and recomputation, Section 3.1 of [1]):

1. **Tiling.** Split the input into blocks and make several passes over them, finishing the softmax incrementally. The trick that makes this possible is the "online softmax" bookkeeping below, a decomposition the paper takes from earlier work [3, 4].
2. **Recomputation.** Do not save the big matrix for the backward pass. Save only the output and two small statistics per row, and rebuild the matrix block by block on chip when it is needed. This is a form of gradient checkpointing [5], and it does *more* arithmetic but *less* memory traffic.

All steps are fused into a single GPU kernel, so that intermediate values stay on chip.

## The architecture, as two diagrams

The first diagram shows why standard attention is slow: three separate kernels, with two $N\times N$ tables written to and read from slow memory. The second shows what FlashAttention does instead. Click any block in either diagram for its shapes, math and a number example.

{{diagram:54_standard_vs_flash|Standard attention (top) makes three kernels and two N x N round trips through HBM; FlashAttention (bottom) fuses everything into one kernel and writes only O, m and l.}}

### Walking through the first diagram, block by block

1. **Inputs in HBM.** $\mathbf{Q},\mathbf{K},\mathbf{V}$ are three $N\times d$ matrices, small compared with what follows (for $N=1024$, $d=64$ each is 128 KiB in 16-bit numbers).
2. **Kernel 1 - scores.** The GPU multiplies $\mathbf{Q}\mathbf{K}^\top$ and has an $N\times N$ result. A matrix multiply does a lot of arithmetic per byte, so this step is fine on its own.
3. **Score table to HBM.** The result is written out, 2 MiB per head at $N=1024$, 512 MiB at $N=16384$, 8 GiB at $N=65536$ (our arithmetic, 16-bit numbers). This table is the quadratic memory.
4. **Kernel 2 - softmax.** Reads that table back and normalises each row. Softmax does almost no arithmetic per number moved, so it is memory-bound; this is where the time goes.
5. **Probability table to HBM.** A second table of the same size is written.
6. **Kernel 3 - weighted values.** Reads the table once more, multiplies by $\mathbf{V}$, writes the $N\times d$ output.
7. **FlashAttention inputs.** Same inputs; only blocks are ever moved.
8. **The fused kernel.** One kernel does matmul, softmax bookkeeping and the second matmul on tiles held in SRAM.
9. **Output and statistics.** Only $\mathbf{O}$ plus two numbers per row come back to HBM.
10. **The benchmark.** In the paper's measurement (Figure 2, left, of [1]) the fused version does 13% more FLOPs (75.2 vs 66.6 G) but moves 9.2 times less data (40.3 vs 4.4 GB) and finishes 5.7 times sooner (41.7 vs 7.3 ms).

Now the inside of the fused kernel.

{{diagram:54_flash_tiling|The FlashAttention forward pass: an outer loop over K/V blocks, an inner loop over Q blocks, all arithmetic on SRAM tiles, and only O, l and m written back.}}

### Walking through the tiling diagram, block by block

1. **HBM.** Holds $\mathbf{Q},\mathbf{K},\mathbf{V}$, the output $\mathbf{O}$ being built, and per-row $m$ (running max) and $\ell$ (running denominator). Initially $\mathbf{O}=0$, $\ell=0$, $m=-\infty$.
2. **Outer loop over $j$.** Chooses the next block of $B_c$ keys and values. With the illustrative SRAM of 50,000 numbers and $d=64$, $B_c=196$ and $T_c=6$.
3. **Load $\mathbf{K}_j,\mathbf{V}_j$.** These two blocks stay in SRAM for the entire inner loop. That reuse is the saving: each block is fetched once instead of once per query block.
4. **Inner loop over $i$.** Walks over the $T_r=16$ query blocks of $B_r=64$ rows.
5. **Load $\mathbf{Q}_i,\mathbf{O}_i,\ell_i,m_i$.** The query block and the answer-so-far for those rows. The partial output must be re-read because a later K/V block can change its scale.
6. **Score tile.** $\mathbf{S}_{ij}=\mathbf{Q}_i\mathbf{K}_j^\top$ is a $64\times196$ tile, 24.5 KiB, which never leaves the chip.
7. **Block statistics.** Row maximum $\tilde m$, exponentials $\tilde{\mathbf P}$ relative to that maximum, and row sums $\tilde\ell$.
8. **Merge.** New running max and new denominator, shrinking the side with the smaller maximum by $e^{m-m^{\text{new}}}$ or $e^{\tilde m-m^{\text{new}}}$.
9. **Rescale and accumulate.** Old output is un-normalised, rescaled, added to $\tilde{\mathbf P}\mathbf{V}_j$, and divided by the new denominator.
10. **Write back.** $\mathbf{O}_i,\ell_i,m_i$ go to HBM. The dashed arrow "next i" returns to the inner loop; when the queries run out, "next j" returns to the outer loop.
11. **Result.** After $T_c\cdot T_r$ steps $\mathbf{O}$ is exactly $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top)\mathbf{V}$.

**How the pieces fit together.** Follow one query row through the whole algorithm. It starts with an empty notebook ($m=-\infty$, $\ell=0$, $\mathbf{o}=0$). Outer step 1 brings keys 1-196: the row's scores against them are computed on chip, the first maximum and denominator are recorded, the output becomes the softmax-weighted average of the first 196 value rows. Outer step 2 brings keys 197-392: if one of these scores is the new maximum, everything in the notebook is shrunk; otherwise the new block is shrunk. Either way the notebook is a correct softmax over keys seen so far. After six steps it is the correct softmax over all 1024 keys. At no point did a $1024\times1024$ table exist anywhere, only $64\times196$ tiles on chip. For training, the backward pass keeps only $\mathbf{O}$ and $(m,\ell)$ and rebuilds tiles the same way.


## The math, simplified

### Standard attention

Paper version (their Section 2.2 [1]), with $\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d}$ ($N$ = sequence length, $d$ = head dimension):

$$\begin{aligned}
\mathbf{S} &= \mathbf{Q}\mathbf{K}^{\top} \in \mathbb{R}^{N\times N}, \\
\mathbf{P} &= \mathrm{softmax}(\mathbf{S}) \in \mathbb{R}^{N\times N}, \\
\mathbf{O} &= \mathbf{P}\mathbf{V} \in \mathbb{R}^{N\times d}.
\end{aligned}$$

**Reading it like a sentence:**

- $\mathbf{S}$ - the score table; entry $(i,j)$ says how much query $i$ matches key $j$. Its size is $N\times N$, the source of the quadratic memory.
- $\mathrm{softmax}$ is applied to each row separately, turning scores into weights that sum to 1. Note the paper omits the usual $1/\sqrt d$ scale in this section; in the appendix it appears as a constant $\tau$ (typically $1/\sqrt d$). We follow the main text and fold the scale into $\mathbf{Q}$.
- $\mathbf{O}$ - each output row is a weighted average of the value rows. Remove the softmax and the weights would not be positive or sum to 1, so it would no longer be an average.
- Standard implementations write $\mathbf{S}$ and $\mathbf{P}$ to HBM: $O(N^2)$ memory.

**In numbers.** Toy: one head, $N=4$ tokens, $d=2$: $\mathbf{S}$ is $4\times4=16$ numbers. Real scale (our arithmetic, 16-bit numbers, 2 bytes each): $N=1024$ gives $1024^2\cdot2=2$ MiB per table per head per sequence; the paper's GPT-2 medium benchmark has 16 heads and batch 64, so $\mathbf{S}$ alone is $2\text{ MiB}\cdot16\cdot64=2$ GiB and $\mathbf{S}$ plus $\mathbf{P}$ is 4 GiB. Writing $\mathbf{S}$, reading it, writing $\mathbf{P}$ and reading it is 8 GiB of traffic just for the forward pass, which at the paper's quoted 1.5-2.0 TB/s of HBM bandwidth takes at least 4.3-5.7 ms. In plain words: before any useful arithmetic, a few milliseconds are spent just moving a table that FlashAttention never builds.

### The numerically stable softmax and how to split it

For a vector $x\in\mathbb{R}^{B}$ the paper defines [1] (this is the paper's notation, which we keep):

$$\begin{aligned}
m(x) &:= \max_i x_i, \\
f(x) &:= \big[\,e^{x_1-m(x)}\ \ \dots\ \ e^{x_B-m(x)}\,\big], \\
\ell(x) &:= \sum_i f(x)_i, \\
\mathrm{softmax}(x) &:= \frac{f(x)}{\ell(x)}.
\end{aligned}$$

**Reading it like a sentence:**

- $m(x)$ is the running "biggest score so far". Subtracting it makes the largest exponent exactly $e^0=1$, so nothing overflows. Remove it and scores in the hundreds give $e^{800}=\infty$.
- $f(x)$ are the un-normalised weights, all in $(0,1]$.
- $\ell(x)$ is the denominator, the sum of un-normalised weights.
- The softmax is "numerators over denominator". Subtracting $m$ does not change the answer, because the factor $e^{-m}$ cancels between the top and the bottom.

**In numbers.** Scores $x=[1,3]$: $m=3$, $f=[e^{-2},e^{0}]=[0.1353,1]$, $\ell=1.1353$, softmax $=[0.1192,0.8808]$. Scores $[1000,1001]$: $m=1001$, $f=[e^{-1},1]$, softmax $=[0.2689,0.7311]$; without the subtraction $e^{1000}$ overflows. Plain meaning: the maximum score always gets exponent 0, so the largest weight before normalising is exactly 1.

Now glue two pieces together. For $x=[x^{(1)}\ x^{(2)}]$ the paper writes:

$$\begin{aligned}
m(x) &= \max\big(m(x^{(1)}),\, m(x^{(2)})\big), \\
f(x) &= \big[\, e^{m(x^{(1)})-m(x)} f(x^{(1)})\ \ \ e^{m(x^{(2)})-m(x)} f(x^{(2)}) \,\big], \\
\ell(x) &= e^{m(x^{(1)})-m(x)}\,\ell(x^{(1)}) + e^{m(x^{(2)})-m(x)}\,\ell(x^{(2)}).
\end{aligned}$$

**Reading it like a sentence:**

- Each half computed its own maximum, and therefore used a different "zero point". To combine, bring both onto the common (bigger) maximum.
- The factor $e^{m(x^{(j)})-m(x)}\le 1$ is the **rescaling factor**: it shrinks a half's weights because the true maximum is at least as big as that half's maximum.
- If a half already contains the global maximum its factor is $e^0=1$ and nothing changes. This is what happens to the old running state in block 2 of our worked example below.
- Drop the rescaling and the two halves are on different scales; the result would be wrong whenever the maxima differ.

**In numbers.** Halves $x^{(1)}=[1,3]$ and $x^{(2)}=[0,2]$: $m(x^{(1)})=3$, $m(x^{(2)})=2$, so $m(x)=3$. Factors: $e^{3-3}=1$ and $e^{2-3}=0.3679$. $\ell(x)=1\cdot1.1353+0.3679\cdot1.1353=1.5530$, which equals $e^{-2}+1+e^{-3}+e^{-1}=1.5530$ computed directly. Real scale: a row of $N=1024$ keys with $B_c=196$ is merged in $T_c=6$ pieces, i.e. 5 merges per row, each costing a handful of exponentials per row of the tile, against one huge exponential pass in the standard way.

### Derivation of the online update (carefully)

Fix one query row. Suppose after processing some keys we hold three running quantities: the maximum $m$, the denominator $\ell=\sum_{i\le t}e^{s_i-m}$, and the *already normalised* output $\mathbf{o}=\sum_{i\le t}\frac{e^{s_i-m}}{\ell}\,\mathbf{v}_i$. A new block of keys arrives with scores $\mathbf{s}^{\text{blk}}$ and values $\mathbf{V}_j$. On chip we compute the block's own statistics:

$$\tilde m=\max(\mathbf{s}^{\text{blk}}),\qquad \tilde{\mathbf{p}}=e^{\mathbf{s}^{\text{blk}}-\tilde m},\qquad \tilde\ell=\sum\tilde{\mathbf{p}}.$$

Define the new maximum $m^{\text{new}}=\max(m,\tilde m)$. Each old term was stored relative to $m$ and must be re-expressed relative to $m^{\text{new}}$: since $e^{s_i-m^{\text{new}}}=e^{m-m^{\text{new}}}\,e^{s_i-m}$, every old term is multiplied by $e^{m-m^{\text{new}}}$. In the same way every block term is multiplied by $e^{\tilde m-m^{\text{new}}}$. Adding up the denominators gives

$$\ell^{\text{new}} = e^{m-m^{\text{new}}}\,\ell + e^{\tilde m-m^{\text{new}}}\,\tilde\ell .$$

The old numerator is $\ell\,\mathbf{o}=\sum e^{s_i-m}\mathbf{v}_i$ (un-normalised), so after rescaling and adding the block's numerator $\tilde{\mathbf{p}}\mathbf{V}_j$ we get the paper's line 12 of Algorithm 1 (written here for one row):

$$\mathbf{o}^{\text{new}} = \frac{1}{\ell^{\text{new}}}\Big( \ell\, e^{m-m^{\text{new}}}\,\mathbf{o} \;+\; e^{\tilde m-m^{\text{new}}}\,\tilde{\mathbf{p}}\,\mathbf{V}_j \Big).$$

**Reading it like a sentence:**

- $\ell\,\mathbf{o}$ - undo the old normalisation to get back the raw weighted sum of values.
- $e^{m-m^{\text{new}}}$ - the *old-state* rescaling factor. It equals 1 if the new block did not raise the maximum, and is below 1 if it did.
- $e^{\tilde m-m^{\text{new}}}\tilde{\mathbf{p}}\mathbf{V}_j$ - the new block's contribution, put on the same scale.
- $1/\ell^{\text{new}}$ - divide by the new, bigger denominator to renormalise.
- At the first block, $m=-\infty$ and $\ell=0$, so the old factor is $e^{-\infty}=0$ and the old state vanishes. After the last block the result is exactly $\mathrm{softmax}(\mathbf{s})\mathbf{V}$, which is the paper's Theorem 1 [1]. In the paper $\mathbf{o},\ell,m$ are stored per row for all rows, in vectors in HBM.

The "simple version": keep a running max and running denominator; whenever the max grows, shrink everything accumulated so far by $e^{\text{(old max)}-\text{(new max)}}$.

**In numbers.** One query row, blocks $[1,3]$ then $[0,2]$ with values $(1,0),(0,1)$ then $(1,1),(2,0)$: after block 1 $\mathbf{o}=(0.1192,0.8808)$, $\ell=1.1353$, $m=3$. In block 2: $\ell^{\text{new}}=1.5530$, the old part $\ell\,\mathbf{o}=(0.1353,1.0)$, the block part $0.3679\cdot(2.1353,0.1353)=(0.7855,0.0498)$, total $(0.9209,1.0498)$, divided by $1.5530$ gives $(0.5930,0.6760)$, equal to the naive answer. If block 2 had held a score of 5 instead, the old state would be multiplied by $e^{3-5}=0.1353$: a late high score pushes the earlier tiles down to 13.5% of their old weight.

### The tiling loops and block sizes

Paper's Algorithm 1 [1] sets block sizes from the SRAM size $M$:

$$B_c=\Big\lceil \frac{M}{4d}\Big\rceil,\qquad B_r=\min\Big(\Big\lceil \frac{M}{4d}\Big\rceil,\ d\Big),\qquad T_c=\Big\lceil \frac{N}{B_c}\Big\rceil,\quad T_r=\Big\lceil \frac{N}{B_r}\Big\rceil .$$

**Reading it like a sentence:**

- $B_c$ keys/values per block and $B_r$ queries per block, chosen so that blocks of $\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{O}$ fit in SRAM (my reading of the factor 4; the paper does not belabour it).
- The outer loop runs over the $T_c$ blocks of $\mathbf{K},\mathbf{V}$ and the inner loop over the $T_r$ blocks of $\mathbf{Q}$ (the picture in the paper's Figure 1).
- Make blocks bigger and you make fewer passes over $\mathbf{Q}$ and fewer HBM accesses; the paper's Figure 2 (middle) shows the runtime falling until about block size 256 and then being limited by other costs.

**In numbers.** With $M=50{,}000$ numbers of SRAM (about 100 KB in 16-bit; our assumption) and $d=64$: $B_c=\lceil50000/256\rceil=196$, $B_r=\min(196,64)=64$. For $N=1024$: $T_c=\lceil1024/196\rceil=6$ and $T_r=1024/64=16$. One score tile is $64\cdot196=12{,}544$ numbers (24.5 KiB) instead of $1{,}048{,}576$ numbers for the full table. Plain meaning: the on-chip piece is about 84 times smaller than the table.

### IO complexity, as the paper states it

With $M$ the SRAM size and $d\le M\le Nd$ (Theorem 2 of [1]):

$$\begin{aligned}
\text{Standard attention (Theorem 2):}\quad & \Theta\big(Nd+N^{2}\big)\ \text{HBM accesses}, \\
\text{FlashAttention (Theorem 2):}\quad & \Theta\big(N^{2}d^{2}M^{-1}\big)\ \text{HBM accesses}.
\end{aligned}$$

**Reading it like a sentence:**

- Standard attention must shuffle the $N\times N$ tables through HBM, hence the $N^2$.
- FlashAttention loads $\Theta(M)$-sized blocks of $\mathbf{K},\mathbf{V}$, and for each one makes a pass over $\mathbf{Q}$. The paper's proof sketch: there are $\Theta(NdM^{-1})$ passes and each pass loads $\Theta(Nd)$ elements, so $\Theta(N^2d^2M^{-1})$ in total.
- "For typical values of $d$ (64-128) and $M$ (around 100KB), $d^2$ is many times smaller than $M$", so the factor $d^2/M$ is small and FlashAttention touches HBM many times fewer times. The paper reports up to 9x fewer in its Figure 2.
- The paper also proves (Proposition 3 of [1]) a lower bound: no exact attention algorithm can have $o(N^2d^2M^{-1})$ HBM accesses for *all* $M$ in $[d,Nd]$. In other words, one cannot asymptotically beat it across all SRAM sizes.
- Theorem 1: Algorithm 1 uses $O(N^2d)$ FLOPs and only $O(N)$ additional memory beyond inputs and output. The memory is linear in $N$ because only $m,\ell$ (one number each per row) are stored, not the $N\times N$ table.

**In numbers.** Counting only the leading terms (the paper's claim is asymptotic, constants hidden): for $N=1024$, $d=64$, $M=50{,}000$, standard attention has $Nd+N^2=65{,}536+1{,}048{,}576=1{,}114{,}112$ and FlashAttention $N^2d^2/M=85{,}899$, a 13.0-fold reduction in this idealised count; the paper's own measured traffic ratio for its benchmark is $40.3/4.4=9.2$. For $N=4096$: standard $Nd+N^2=262{,}144+16{,}777{,}216=17{,}039{,}360$ against $N^2d^2/M=1{,}374{,}390$, a 12.4-fold reduction. In words: the ratio hovers around $M/d^2\approx12$ for any large $N$, so FlashAttention does not change the quadratic shape, it divides it by a constant that depends on how big the on-chip memory is.

### The backward pass: recomputation

What the backward pass needs, from the paper's Appendix B.2 [1]. Let $\mathbf{dO}$ be the gradient of the loss with respect to the output. With $L_i$ the row-$i$ softmax denominator:

$$\begin{aligned}
dv_j &= \sum_i P_{ij}\,do_i, \qquad P_{ij}=\frac{e^{q_i^{\top}k_j}}{L_i}, \\
dP_{ij} &= do_i^{\top} v_j, \\
D_i &= \sum_j P_{ij}\,dP_{ij} = do_i^{\top} o_i, \\
dS_{ij} &= P_{ij}\,\big(dP_{ij}-D_i\big), \\
dq_i &= \sum_j dS_{ij}\,k_j, \qquad dk_j=\sum_i dS_{ij}\,q_i .
\end{aligned}$$

**Reading it like a sentence:**

- $P_{ij}$ is never read from memory: it is *recomputed* on chip from the blocks of $\mathbf{Q},\mathbf{K}$ and the saved row statistic $L_i$.
- $D_i=do_i^\top o_i$ is the trick that avoids a pass over all of $j$: summing $P_{ij}\,dP_{ij}$ over $j$ collapses to a dot product with the saved output row.
- $dS_{ij}=P_{ij}(dP_{ij}-D_i)$ is the softmax Jacobian $\mathrm{diag}(y)-yy^\top$ applied to $dP$, written out.
- The backward pass is $O(N^2)$ FLOPs with $O(N)$ extra memory, and the paper's Theorem 5 [1] gives the same IO result as the forward pass: $\Theta(Nd+N^2)$ for standard versus $\Theta(N^2d^2M^{-1})$ for FlashAttention.
- Cost: the forward $\mathbf{S}$ is recomputed, so the FLOP count rises. The paper's benchmark (Figure 2, left [1]; forward + backward, GPT-2 medium, sequence length 1024, head dimension 64, 16 heads, batch 64, A100) shows 66.6 GFLOPs for standard vs 75.2 for FlashAttention, but 40.3 GB vs 4.4 GB of HBM reads/writes and 41.7 ms vs 7.3 ms.

**In numbers.** Toy: one row has probabilities $P=(0.25,0.75)$ over two keys, values $v_1=(1,0)$, $v_2=(0,1)$, so $o=(0.25,0.75)$. Upstream gradient $do=(1,2)$. Then $dP=(do\cdot v_1,do\cdot v_2)=(1,2)$, $D=\sum_jP_jdP_j=0.25+1.5=1.75$ and also $do\cdot o=0.25+1.5=1.75$. $dS=P\circ(dP-D)=(0.25\cdot(-0.75),\ 0.75\cdot0.25)=(-0.1875,\ 0.1875)$; they sum to 0, as they must for a softmax (shifting all scores equally changes nothing). $dv_1=P_1do=(0.25,0.5)$, $dv_2=(0.75,1.5)$. Real scale: recomputing the $\mathbf{S}$ tile costs one extra matmul pass (the 13% FLOP increase, 75.2 vs 66.6 GFLOPs), and saves storing $\mathbf{P}$, 2 MiB per head at $N=1024$.

### Block-sparse extension (briefly)

Given a block mask, skip all-zero blocks. The paper's Proposition 4 [1] states $\Theta(Nd+N^2d^2M^{-1}s)$ HBM accesses, where $s$ is the fraction of nonzero blocks. This is an *approximate* method, unlike the main algorithm.

**In numbers.** Take $N=4096$, $d=64$, $M=50{,}000$. Dense: $Nd+N^2d^2/M=262{,}144+1{,}374{,}390=1{,}636{,}534$. With a quarter of the blocks non-zero ($s=0.25$, our choice): $262{,}144+0.25\cdot1{,}374{,}390=605{,}741$, a 2.7-fold reduction; the first term $Nd$ does not shrink, which is why the saving is "proportional to the sparsity" only for the large term.

## Derive it step by step: the backward-pass shortcut $D_i=do_i^\top o_i$

The most surprising line in Appendix B.2 is that a sum over all keys collapses into one dot product. Here is every step for one row $i$. Write $p_k=P_{ik}$ and $s_k=S_{ik}$.

1. Softmax: $p_k=e^{s_k}/L$ with $L=\sum_ke^{s_k}$.
2. Differentiate: $\partial p_k/\partial s_j=p_k(\delta_{kj}-p_j)$, where $\delta_{kj}$ is 1 if $k=j$ and 0 otherwise (quotient rule: the numerator moves only when $k=j$; the denominator moves for every $k$).
3. Chain rule from the loss: $ds_j=\sum_k dp_k\,\partial p_k/\partial s_j=\sum_k dp_k\,p_k(\delta_{kj}-p_j)$.
4. Split the sum: $ds_j=p_j\,dp_j-p_j\sum_kp_k\,dp_k$.
5. Name the second sum $D=\sum_kp_k\,dp_k$, so $ds_j=p_j(dp_j-D)$. This is the paper's $dS_{ij}=P_{ij}(dP_{ij}-D_i)$.
6. Evaluate $D$ without the table: $dp_k=do^\top v_k$ (because $o=\sum_kp_kv_k$), so $D=\sum_kp_k\,do^\top v_k=do^\top\sum_kp_kv_k=do^\top o$.
7. So $D$ needs only the saved output row $o$ and the incoming gradient $do$: an $O(d)$ dot product, no pass over all keys.

Check with the toy above: step 6 gives $do^\top o=1.75$, step 5's sum $\sum_kp_kdp_k=0.25\cdot1+0.75\cdot2=1.75$. They agree.

**Try to reconstruct it yourself.** Without looking back: (a) why does shifting every score $s_k$ by a constant not change the loss, and what does that say about $\sum_jds_j$? (b) Using only $o$ and $do$, what single number replaces the row-sum over keys? (c) Which quantities must the forward pass save so that $p_k=e^{s_k-L_{\text{lse}}}$ can be rebuilt tile by tile?

<details><summary>Show solution</summary>

(a) Softmax is invariant to adding a constant to all scores, so the loss does not change and the gradients $ds_j$ must sum to zero (the toy gives $-0.1875+0.1875=0$). (b) $D=do^\top o$. (c) The row statistic $L_{\text{lse}}=m+\log\ell$ (or $m$ and $\ell$ separately, as in the original paper) together with $\mathbf{O}$; the scores are recomputed from $\mathbf{Q},\mathbf{K}$ blocks.

</details>

## A tiny worked example by hand

Four tokens, head dimension $d=2$. One query $q=(1,1)$ and keys and values

$$\mathbf{K}=\begin{bmatrix}1&0\\1&2\\0&0\\1&1\end{bmatrix},\qquad \mathbf{V}=\begin{bmatrix}1&0\\0&1\\1&1\\2&0\end{bmatrix}.$$

Scores: $s=qK^\top=[1,\,3,\,0,\,2]$. (All numbers below are printed by the script.)

**Naive:** $e^{s-3}=[0.1353,\,1,\,0.0498,\,0.3679]$; sum $=1.5530$; weights $=[0.0871,\,0.6439,\,0.0321,\,0.2369]$; output $=(0.592969,\ 0.675973)$.

**Tiled, two keys per block.**

*Block 1* (scores $[1,3]$). $\tilde m=3$, $\tilde{\mathbf{p}}=[e^{-2},1]=[0.1353,1]$, $\tilde\ell=1.135335$. Old state is empty ($m=-\infty$, $\ell=0$), so old factor $=0$, new factor $=e^{3-3}=1$:

$$m=3,\quad \ell=1.135335,\quad \mathbf{o}=\tfrac{1}{1.135335}\big(0.1353\,(1,0)+1\,(0,1)\big)=(0.119203,\ 0.880797).$$

*Block 2* (scores $[0,2]$). $\tilde m=2$, $\tilde{\mathbf{p}}=[e^{-2},1]$, $\tilde\ell=1.135335$. New maximum $m^{\text{new}}=\max(3,2)=3$. Here the max did not change, so the old factor is $e^{3-3}=1$, while the block is shrunk by $e^{2-3}=0.367879$:

$$\ell^{\text{new}}=1\cdot 1.135335+0.367879\cdot1.135335=1.553002.$$

The block's raw numerator is $\tilde{\mathbf{p}}\mathbf{V}_2=0.1353(1,1)+1\,(2,0)=(2.135335,\ 0.135335)$; times $0.367879$ gives $(0.785547,\ 0.049787)$. The old part is $\ell\,\mathbf{o}=1.135335\,(0.119203,0.880797)=(0.135335,\ 1.0)$. Therefore

$$\begin{aligned}\mathbf{o}^{\text{new}}&=\frac{(0.135335+0.785547,\ 1.0+0.049787)}{1.553002}\\&=(0.592969,\ 0.675973),\end{aligned}$$

the same as the naive answer. If instead block 2 had contained a score of, say, 5, the maximum would jump to 5 and the *old* state would be multiplied by $e^{3-5}=0.1353$, shrinking it. The script also prints the logsumexp $L=m+\log\ell=3.44019$, the single number per row the backward pass needs.

## What actually changed vs. before

| | Standard attention | FlashAttention (paper) |
|---|---|---|
| Result | exact | exact (same output) |
| Extra memory beyond inputs/output | $O(N^2)$ for $\mathbf{S},\mathbf{P}$ | $O(N)$ (Theorem 1) |
| HBM accesses | $\Theta(Nd+N^2)$ | $\Theta(N^2d^2M^{-1})$ |
| FLOPs (GPT-2 medium benchmark) | 66.6 G | 75.2 G (recomputation) |
| HBM read/write (same benchmark) | 40.3 GB | 4.4 GB |
| Runtime (same benchmark) | 41.7 ms | 7.3 ms |
| Backward pass stores | the matrices $\mathbf{S},\mathbf{P}$ | $\mathbf{O}$ and the statistics $(m,\ell)$ |

Paper-reported end-to-end results (reported by the authors [1], not independently reproduced here): 15% faster than the MLPerf 1.1 training record on BERT-large (sequence length 512), 3x on GPT-2 (sequence length 1K), 2.4x on long-range arena (1K-4K), and up to 7.6x on the attention computation alone for GPT-2 (their Introduction and Figure 1). Longer context made possible by the speed brought 0.7 better perplexity on GPT-2 and enabled better-than-chance performance on Path-X (sequence length 16K, 61.4%).

### FlashAttention-2 (arXiv 2307.08691), only what the paper's text says

The follow-up abstract [6] says FlashAttention reaches only 25-40% of the theoretical maximum FLOPs/s, which the authors attribute to suboptimal work partitioning between thread blocks and warps. FlashAttention-2 (1) reduces non-matmul FLOPs, (2) parallelises over the sequence dimension even for a single head, and (3) splits work between warps to reduce shared-memory traffic, giving "around 2x speedup compared to FlashAttention" and 50-73% of the theoretical maximum on an A100, with GPT-style training at up to 225 TFLOPs/s per A100 (72% model FLOPs utilization). Two algebraic tweaks in its Section 3.1.1 [6] concern the formulas of this chapter: keep the output "un-scaled" and divide by $\ell$ only at the very end (our script's second printout shows this), and save only the logsumexp $L=m+\log\ell$ instead of both $m$ and $\ell$. Its stated motivation: on an A100 non-matmul FP32 runs at 19.5 TFLOPs/s versus 312 TFLOPs/s for FP16/BF16 matmul, so each non-matmul FLOP is far more expensive than a matmul FLOP [6].

## Run it yourself

```
python3 book/code/ch54_flashattention.py
```

The script (numpy only, runs in well under a second) does four things:

1. Reproduces the 4-token example above and prints each rescaling step (old factor, new factor, $\ell$, running output), plus the un-normalised variant.
2. Implements naive attention and the tiled Algorithm 1 and checks that outputs agree (differences around $10^{-15}$, comfortably below the $10^{-12}$ tolerance), including a stress test with scores in the thousands.
3. Verifies the backward identities ($D_i=do_i^\top o_i$, $dS=P(dP-D)$) against finite differences, using only $\mathbf{O}$ and $L$.
4. Prints a toy count of memory traffic. It is a counting model, not a measurement; the paper's measured numbers are the ones in the table above.

## Why it matters / what to remember

- Attention is **memory-bound**, not compute-bound: the bottleneck is how often you shuttle the $N\times N$ table between slow and fast memory.
- The **online softmax** (running max $m$, running denominator $\ell$, rescale old state by $e^{m_{\text{old}}-m_{\text{new}}}$) turns a "needs the whole row" operation into a streaming one.
- FlashAttention is **exact**; it is a different schedule for the same maths, not an approximation.
- **Recomputation** can be faster than storage when memory access is the bottleneck: more FLOPs, fewer bytes moved, shorter runtime.
- Memory drops from quadratic to linear in $N$ (extra memory); runtime is still quadratic in FLOPs, only faster in practice. This is why Chapter 55 asks whether the quadratic cost can be removed altogether.

## Common misunderstandings

- "FlashAttention makes attention linear-time." No: FLOPs remain $O(N^2d)$ (Theorem 1). It reduces memory to linear and HBM traffic by a factor, but is still quadratic compute.
- "It is an approximation like sparse or low-rank attention." No, the main algorithm gives the same output as standard attention. Only the block-sparse extension is approximate.
- "Online softmax means the model forgets." No, the rescaling is bookkeeping for an exact sum; nothing is dropped.
- "Recomputation is always a trade of speed for memory." The paper stresses the opposite here: classical gradient checkpointing trades speed for memory, whereas here recomputation speeds up the backward pass because it avoids HBM reads.
- "It needs a special type of attention." Masks, dropout and the scale $\tau$ are handled in the paper's Algorithm 2 and Appendix B.

## Check your understanding

**1. Merge two blocks.** One row of scores $[2,4,5,1]$ is split into blocks $[2,4]$ and $[5,1]$. Compute each block's $(\tilde m,\tilde\ell)$, then merge to get the global $m$ and $\ell$. Check against the direct computation.

<details><summary>Show solution</summary>

Block 1: $\tilde m_1=4$, $\tilde\ell_1=e^{-2}+1=1.135335$. Block 2: $\tilde m_2=5$, $\tilde\ell_2=1+e^{-4}=1.018316$. Merge: $m=\max(4,5)=5$, $\ell=e^{4-5}\cdot1.135335+e^{5-5}\cdot1.018316=0.367879\cdot1.135335+1.018316=0.417667+1.018316=1.435982$. Directly: $\sum e^{s-5}=1.435982$. Logsumexp: $5+\ln1.435982=5.361849$, which equals $\ln\sum e^{s}$.

</details>

**2. Why subtract the maximum?** A row has scores $[1000,1001]$. What goes wrong without the subtraction, and what does the stable form give?

<details><summary>Show solution</summary>

$e^{1000}$ overflows in double precision (the largest double is about $e^{709}$), giving infinity, so you would compute $\infty/\infty$. With the maximum subtracted: $e^{-1}$ and $e^{0}$, weights $\frac{0.3679}{1.3679}=0.2689$ and $0.7311$. The factor $e^{-1001}$ cancels between numerator and denominator, so the answer is unchanged mathematically.

</details>

**3. Why does the rescaling factor never exceed 1?** In $e^{m-m^{\text{new}}}$, what is the sign of the exponent, and what does that imply for numerical stability?

<details><summary>Show solution</summary>

$m^{\text{new}}=\max(m,\tilde m)\ge m$, so $m-m^{\text{new}}\le0$ and the factor is in $(0,1]$ (or exactly 0 when $m=-\infty$ at the first block). Rescaling can only shrink existing terms, never inflate them, so intermediate quantities cannot overflow.

</details>

**4. Memory of the score table.** For $N=16384$ in 16-bit numbers (2 bytes each), how large is one $N\times N$ score table for a single head and batch element? How much does FlashAttention need for the same table?

<details><summary>Show solution</summary>

$16384^2\cdot2=536{,}870{,}912$ bytes $=512$ MiB for $\mathbf{S}$ and another 512 MiB for $\mathbf{P}$ if both are materialised. FlashAttention never materialises the table in HBM; it keeps only $B_r\times B_c$ tiles on chip, plus $m,\ell$ ($2N$ numbers, i.e. $O(N)$ extra memory).

</details>

**5. IO ratio in the idealised regime.** The paper compares $\Theta(N^2)$ with $\Theta(N^2d^2/M)$. For $d=64$ and an SRAM holding about $50{,}000$ 16-bit numbers (100 KB), what is $M/d^2$, and what does it suggest? Why is it only a rough guide?

<details><summary>Show solution</summary>

$d^2=4096$, so $M/d^2=50000/4096\approx12.2$. Dropping constants, the HBM traffic is lower by roughly that factor. It is rough because $\Theta(\cdot)$ hides constants and the lower-order $Nd$ term, and real GPUs have more effects. The paper's measured ratio for GPT-2 medium is about $40.3/4.4\approx9.2$.

</details>

**6. The $D_i$ trick.** For one row, $do=(1,2)$ and the saved output is $o=(0.5,0.25)$. Compute $D_i$. Then, if $P_{ij}=0.4$ and $dP_{ij}=1.3$, compute $dS_{ij}$.

<details><summary>Show solution</summary>

$D_i=do^\top o=1\cdot0.5+2\cdot0.25=1.0$. $dS_{ij}=P_{ij}(dP_{ij}-D_i)=0.4\cdot(1.3-1.0)=0.12$. The point is that $D_i$ comes from the saved output row, not from a sum over all keys $j$ of the full probability matrix.

</details>

## Source papers

- arXiv 2205.14135, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Re (Stanford and University at Buffalo). First submitted 27 May 2022; text read here is version v2 (23 Jun 2022). Equations quoted from its Sections 2.2, 3.1-3.3, Appendix B.2 and Theorems 1, 2, 5, Propositions 3, 4.
- arXiv 2307.08691, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", Tri Dao; submitted 17 Jul 2023 (v1). Only the abstract and Section 3.1 were consulted for this chapter.

Reading order: the abstract and Figure 1, then Section 2.1 (the memory hierarchy), then Algorithm 1 with Section 3.1, then Theorem 2 and Figure 2, and only then the appendix proofs and the backward pass in Appendix B.

## What's next

Chapter 55, **Mamba and Selective State Space Models Explained**, attacks the other half of the problem: instead of making quadratic attention cheaper to run, replace it with a recurrence whose cost grows linearly in the sequence length. Chapter 29 is the place to revisit the attention basics.

## References

[1] Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. arXiv:2205.14135 (version 2, 23 June 2022). <https://arxiv.org/abs/2205.14135>

[2] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. <https://arxiv.org/abs/1706.03762>

[3] Milakov, M., Gimelshein, N. (2018). Online normalizer calculation for softmax. arXiv preprint arXiv:1805.02867. <https://arxiv.org/abs/1805.02867>

[4] Rabe, M. N., Staats, C. (2021). Self-attention Does Not Need $O(n^2)$ Memory. arXiv preprint arXiv:2112.05682. <https://arxiv.org/abs/2112.05682>

[5] Chen, T., Xu, B., Zhang, C., Guestrin, C. (2016). Training Deep Nets with Sublinear Memory Cost. arXiv preprint arXiv:1604.06174. <https://arxiv.org/abs/1604.06174>

[6] Dao, T. (2024). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *International Conference on Learning Representations (ICLR 2024)*. arXiv:2307.08691 (version 1, 17 July 2023, the version read). <https://arxiv.org/abs/2307.08691>
