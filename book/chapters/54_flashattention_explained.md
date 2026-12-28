# Chapter 54: FlashAttention Explained - Exact Attention Without the Memory Wall

## ELI5 (the one-minute version)

Imagine you are a cook in a huge restaurant. The ingredients you need live in a giant warehouse across the street. Your kitchen counter is tiny, but you can grab things from it instantly. The slow part of cooking is not chopping - it is walking to the warehouse.

A careless cook makes a recipe in three trips. Trip one: carry a huge tray of ingredients to the counter, do step one, and carry the whole finished tray back to the warehouse. Trip two: fetch the tray again, do step two, carry it back. Trip three: fetch it again, do step three. Almost all of the time goes into walking, and the tray is enormous.

A smart cook takes a small basket of ingredients to the counter and does step one, step two, and step three on that basket without leaving. Then the cook sets aside the finished bit and grabs the next basket. When the last basket is done, the cook adds all the pieces together, with a small correction so the portions come out right. The dish is exactly the same. The walking is a small fraction of what it was.

FlashAttention does this for the attention step of a Transformer. It gives the same answer as before, to the last decimal, but it never builds the giant tray.

**What problem did the authors have?** Attention was slow and memory-hungry on long inputs, and earlier "approximate" fixes cut the arithmetic but often did not make real programs faster, because the arithmetic was never the slow part - moving data was.

## The backstory

Chapter 29 introduced attention: for a sequence of $N$ tokens, every token looks at every other token, which creates an $N\times N$ table of scores. Doubling the context makes that table four times larger. This quadratic cost is the standard complaint about Transformers on long inputs.

The paper (arXiv 2205.14135) opens by noting that many approximate attention methods (sparse, low-rank, and combinations) reduce the *arithmetic* to linear or near-linear in $N$, but "many of them do not display wall-clock speedup against standard attention." The authors' diagnosis: those methods count FLOPs (arithmetic operations) and ignore reads and writes of memory, which they call IO.

The key hardware fact, as the paper states it: on modern GPUs, compute has out-paced memory speed, so most Transformer operations are bottlenecked by memory accesses. The paper gives the A100 as an example: 40-80 GB of high bandwidth memory (HBM) at 1.5-2.0 TB/s, versus 192 KB of on-chip SRAM per streaming multiprocessor (108 of them) at a bandwidth estimated around 19 TB/s. SRAM is about an order of magnitude faster than HBM and many orders of magnitude smaller.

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

Two obstacles had to be overcome, in the paper's words: (i) "computing the softmax reduction without access to the whole input", and (ii) "not storing the large intermediate attention matrix for the backward pass". They use two classical tools:

1. **Tiling.** Split the input into blocks and make several passes over them, finishing the softmax incrementally. The trick that makes this possible is the "online softmax" bookkeeping below.
2. **Recomputation.** Do not save the big matrix for the backward pass. Save only the output and two small statistics per row, and rebuild the matrix block by block on chip when it is needed. This is a form of gradient checkpointing, and it does *more* arithmetic but *less* memory traffic.

All steps are fused into a single GPU kernel, so that intermediate values stay on chip.

## The math, simplified

### Standard attention

Paper version (their Section 2.2), with $\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d}$ ($N$ = sequence length, $d$ = head dimension):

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

### The numerically stable softmax and how to split it

For a vector $x\in\mathbb{R}^{B}$ the paper defines (this is the paper's notation, which we keep):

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
- At the first block, $m=-\infty$ and $\ell=0$, so the old factor is $e^{-\infty}=0$ and the old state vanishes. After the last block the result is exactly $\mathrm{softmax}(\mathbf{s})\mathbf{V}$, which is the paper's Theorem 1. In the paper $\mathbf{o},\ell,m$ are stored per row for all rows, in vectors in HBM.

The "simple version": keep a running max and running denominator; whenever the max grows, shrink everything accumulated so far by $e^{\text{(old max)}-\text{(new max)}}$.

### The tiling loops and block sizes

Paper's Algorithm 1 sets block sizes from the SRAM size $M$:

$$B_c=\Big\lceil \frac{M}{4d}\Big\rceil,\qquad B_r=\min\Big(\Big\lceil \frac{M}{4d}\Big\rceil,\ d\Big),\qquad T_c=\Big\lceil \frac{N}{B_c}\Big\rceil,\quad T_r=\Big\lceil \frac{N}{B_r}\Big\rceil .$$

**Reading it like a sentence:**

- $B_c$ keys/values per block and $B_r$ queries per block, chosen so that blocks of $\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{O}$ fit in SRAM (my reading of the factor 4; the paper does not belabour it).
- The outer loop runs over the $T_c$ blocks of $\mathbf{K},\mathbf{V}$ and the inner loop over the $T_r$ blocks of $\mathbf{Q}$ (the picture in the paper's Figure 1).
- Make blocks bigger and you make fewer passes over $\mathbf{Q}$ and fewer HBM accesses; the paper's Figure 2 (middle) shows the runtime falling until about block size 256 and then being limited by other costs.

### IO complexity, as the paper states it

With $M$ the SRAM size and $d\le M\le Nd$:

$$\begin{aligned}
\text{Standard attention (Theorem 2):}\quad & \Theta\big(Nd+N^{2}\big)\ \text{HBM accesses}, \\
\text{FlashAttention (Theorem 2):}\quad & \Theta\big(N^{2}d^{2}M^{-1}\big)\ \text{HBM accesses}.
\end{aligned}$$

**Reading it like a sentence:**

- Standard attention must shuffle the $N\times N$ tables through HBM, hence the $N^2$.
- FlashAttention loads $\Theta(M)$-sized blocks of $\mathbf{K},\mathbf{V}$, and for each one makes a pass over $\mathbf{Q}$. The paper's proof sketch: there are $\Theta(NdM^{-1})$ passes and each pass loads $\Theta(Nd)$ elements, so $\Theta(N^2d^2M^{-1})$ in total.
- "For typical values of $d$ (64-128) and $M$ (around 100KB), $d^2$ is many times smaller than $M$", so the factor $d^2/M$ is small and FlashAttention touches HBM many times fewer times. The paper reports up to 9x fewer in its Figure 2.
- The paper also proves (Proposition 3) a lower bound: no exact attention algorithm can have $o(N^2d^2M^{-1})$ HBM accesses for *all* $M$ in $[d,Nd]$. In other words, one cannot asymptotically beat it across all SRAM sizes.
- Theorem 1: Algorithm 1 uses $O(N^2d)$ FLOPs and only $O(N)$ additional memory beyond inputs and output. The memory is linear in $N$ because only $m,\ell$ (one number each per row) are stored, not the $N\times N$ table.

### The backward pass: recomputation

What the backward pass needs, from the paper's Appendix B.2. Let $\mathbf{dO}$ be the gradient of the loss with respect to the output. With $L_i$ the row-$i$ softmax denominator:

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
- The backward pass is $O(N^2)$ FLOPs with $O(N)$ extra memory, and the paper's Theorem 5 gives the same IO result as the forward pass: $\Theta(Nd+N^2)$ for standard versus $\Theta(N^2d^2M^{-1})$ for FlashAttention.
- Cost: the forward $\mathbf{S}$ is recomputed, so the FLOP count rises. The paper's benchmark (forward + backward, GPT-2 medium, sequence length 1024, head dimension 64, 16 heads, batch 64, A100) shows 66.6 GFLOPs for standard vs 75.2 for FlashAttention, but 40.3 GB vs 4.4 GB of HBM reads/writes and 41.7 ms vs 7.3 ms.

### Block-sparse extension (briefly)

Given a block mask, skip all-zero blocks. The paper's Proposition 4 states $\Theta(Nd+N^2d^2M^{-1}s)$ HBM accesses, where $s$ is the fraction of nonzero blocks. This is an *approximate* method, unlike the main algorithm.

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

$$\mathbf{o}^{\text{new}}=\frac{(0.135335+0.785547,\ 1.0+0.049787)}{1.553002}=(0.592969,\ 0.675973),$$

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

Paper-reported end-to-end results (reported by the authors, not independently reproduced here): 15% faster than the MLPerf 1.1 training record on BERT-large (sequence length 512), 3x on GPT-2 (sequence length 1K), 2.4x on long-range arena (1K-4K), and up to 7.6x on the attention computation alone for GPT-2 (their Introduction and Figure 1). Longer context made possible by the speed brought 0.7 better perplexity on GPT-2 and enabled better-than-chance performance on Path-X (sequence length 16K, 61.4%).

### FlashAttention-2 (arXiv 2307.08691), only what the paper's text says

The follow-up abstract says FlashAttention reaches only 25-40% of the theoretical maximum FLOPs/s, which the authors attribute to suboptimal work partitioning between thread blocks and warps. FlashAttention-2 (1) reduces non-matmul FLOPs, (2) parallelises over the sequence dimension even for a single head, and (3) splits work between warps to reduce shared-memory traffic, giving "around 2x speedup compared to FlashAttention" and 50-73% of the theoretical maximum on an A100, with GPT-style training at up to 225 TFLOPs/s per A100 (72% model FLOPs utilization). Two algebraic tweaks in its Section 3.1.1 concern the formulas of this chapter: keep the output "un-scaled" and divide by $\ell$ only at the very end (our script's second printout shows this), and save only the logsumexp $L=m+\log\ell$ instead of both $m$ and $\ell$. Its stated motivation: on an A100 non-matmul FP32 runs at 19.5 TFLOPs/s versus 312 TFLOPs/s for FP16/BF16 matmul, so each non-matmul FLOP is far more expensive than a matmul FLOP.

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
