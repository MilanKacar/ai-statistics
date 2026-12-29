# Chapter 69: ZeRO and Distributed Training - How Giant Models Fit on GPUs

## ELI5 (the one-minute version)

Imagine 64 students who all have to write the same huge group report, and the teacher's rule is that every student must keep a complete copy of everything on their own desk: the final draft, the list of edits, and a thick folder of the teacher's notes on how to apply edits. The desks are small. The report is so large that one copy does not even fit, so nobody can start, even though the classroom as a whole has plenty of table space: 64 desks, each holding the *same* 64 copies.

The ZeRO trick is to notice that nobody needs the whole folder all the time. Cut the report into 64 equal pieces and give each student exactly one piece to keep: "you are the keeper of section 17". Whenever a student needs another section for a moment (to check something), they ask its keeper, read it, and hand it back. And when edits come in, each keeper applies them only to their own section. Every desk is now nearly empty, but the group as a whole still produces the same report, because every page still has exactly one keeper and the borrowing is organised so that it adds only a modest amount of walking around.

**What problem did the authors have?** Training a language model keeps several full copies of numbers per parameter on every GPU, so an ordinary data-parallel job runs out of memory at around 1.4 billion parameters on 32 GB GPUs, even when hundreds of GPUs sit in the cluster. They wanted to use the cluster's *total* memory, not one GPU's, without making the program much slower.

## Where the analogy breaks

The classroom picture gets the essential idea: stop storing identical copies, store one copy in total and share it. What it hides is that the "borrowing" is not free: pieces travel over wires of limited speed, and the paper's whole second half is about making that travel cost at most 50% more than before (and nothing more for the first two stages). It also hides that GPUs do not just *store* the report, they all compute on different examples at the same time (data parallelism), and that each student is not allowed to apply their own edits independently: the edits (gradients) must first be averaged over all students. Finally, the analogy suggests nothing about numerical precision; in real training a master copy of the weights is kept in higher precision than the working copy, and that is where most of the memory goes.

## What you need first

- **Matrices and parameter counts** (Chapter 19): a model with $\Psi$ parameters stores $\Psi$ numbers per tensor, and every memory number below is bytes per number times $\Psi$.
- **Gradient descent and training neural networks** (Chapter 25): each step uses a gradient; Adam, defined in section 3 below, adds two more numbers per parameter, which is why optimizer state is large.
- **Averages and expectation** (Chapter 7): data-parallel training averages gradients across GPUs; averaging is the only communication it needs.
- **The transformer's cost structure** (Chapter 29): activations and attention matter for the "residual" memory the paper handles with a second set of tricks.
- **Fine-tuning with fewer trainable parameters** (Chapter 56): a different way to fit a big model into little memory; compare it with ZeRO's "keep everything but split it".

## The backstory

By 2019 models had grown from BERT-large (0.3B) to GPT-2 (1.5B), Megatron-LM (8.3B) and T5 (11B) [1]. Training them across many GPUs used three families of parallelism, which are worth separating because ZeRO is an answer to the weaknesses of each:

- **Data parallelism (DP).** Every GPU holds a full copy of the model and processes different training examples. At the end of the backward pass the GPUs average their gradients (an *all-reduce*) and each applies the same optimizer step. It is simple and scales well, but memory per GPU does not shrink at all: the paper says plain DP runs out of memory beyond about 1.4 billion parameters on 32 GB GPUs [1].
- **Model (tensor) parallelism (MP).** Split each layer's weight matrices across GPUs so each holds a slice, and exchange activations inside every layer. Memory does shrink, but the cost is a lot of communication every layer. The paper measured a 40B model with Megatron-LM across two DGX-2 nodes at about 5 Tflops per V100 GPU, under 5% of hardware peak, and notes that bandwidth drops from 300 GB/s per link inside a node (NVSwitch) to 12.5 GB/s per link between nodes (InfiniBand EDR) [1, 2].
- **Pipeline parallelism (PP).** Split the model horizontally by layers, one group of layers per GPU, and stream micro-batches through to hide the idle "pipeline bubble". The paper notes drawbacks: features like tied weights and batch normalization become awkward, GPipe [3] needs a batch size proportional to the number of pipeline stages (which can hurt convergence), and PipeDream [4] keeps stale parameter copies (less memory efficient and not equivalent to standard training) [1].

Rajbhandari, Rasley, Ruwase and He at Microsoft [1] (arXiv 1910.02054, first submitted 4 October 2019; revised version v3 of 13 May 2020) ask a sharper question: *where does the memory actually go?* A 1.5B-parameter GPT-2 needs only 3 GB for its weights in 16-bit numbers but cannot be trained on a 32 GB GPU with the standard frameworks [1]. Their answer is the accounting in the next sections, and then a scheme that keeps DP's good scaling while getting MP's memory saving.

## The core idea in plain words

Per parameter you must store: a working copy, a gradient, and optimizer state. Plain data parallelism stores all of them on every GPU. ZeRO ("Zero Redundancy Optimizer") partitions them, stage by stage, so that each piece lives on exactly one GPU:

```
stage 0 (plain DP)  every GPU:  [ params ][ grads ][ optimizer states ]   (all replicated)
ZeRO-1  (Pos)       every GPU:  [ params ][ grads ][ 1/Nd of opt. states ]
ZeRO-2  (Pos+g)     every GPU:  [ params ][ 1/Nd of grads ][ 1/Nd of opt. states ]
ZeRO-3  (Pos+g+p)   every GPU:  [ 1/Nd params ][ 1/Nd grads ][ 1/Nd opt. states ]
```

The insight behind each step is "not everything is needed all the time": the optimizer states are touched only at the very end of a step, the gradient of a layer is needed only to update that layer, and a layer's parameters are needed only while that layer runs. So ZeRO shards each of them and moves pieces just in time.

## The architecture, as two diagrams

The first diagram shows the memory per GPU for the paper's example: a 7.5-billion-parameter model on 64 GPUs, as stacked bars drawn to scale. The second shows the data flow of one ZeRO-3 training step. Click any block for the shapes, formulas and a number example.

{{diagram:69_zero_memory_stages|Per-GPU model-state memory for 7.5B parameters on 64 GPUs: baseline 120 GB, ZeRO-1 31.4 GB, ZeRO-2 16.6 GB, ZeRO-3 1.9 GB, with the communication volume of each stage.}}

### Walking through the memory diagram, block by block

1. **Optimizer states (baseline), 90 GB.** Adam [5] keeps three fp32 arrays per parameter: a master copy of the weights, the momentum and the variance, 4 bytes each, so $K=12$ bytes per parameter. For 7.5B parameters that is 90 GB per GPU, on every GPU, identical.
2. **Gradients (baseline), 15 GB.** One fp16 value (2 bytes) per parameter, produced by the backward pass and averaged across GPUs.
3. **Parameters (baseline), 15 GB.** The fp16 working copy used by forward and backward, 2 bytes per parameter. Together the three blocks are $2+2+12=16$ bytes per parameter, 120 GB. The label "120 GB" is the whole bar.
4. **ZeRO-1: partition optimizer states.** The 90 GB block is split in 64 pieces: 1.4 GB each. Parameters and gradients (30 GB) stay replicated, so the bar is 31.4 GB: the saving is large because the biggest block is the one that is partitioned.
5. **ZeRO-2: also partition gradients.** Each GPU keeps only the gradients of the slice it updates: 15 GB becomes 0.23 GB. The bar drops to 16.6 GB.
6. **ZeRO-3: also partition parameters.** Now even the 15 GB of weights is split, 0.23 GB per GPU. The bar is 1.9 GB, a 64-fold reduction, and it keeps falling as GPUs are added.
7. **Communication volume.** Plain DP moves $2\Psi$ numbers per GPU per step. ZeRO-1 and ZeRO-2 still move $2\Psi$; ZeRO-3 moves $3\Psi$.
8. **Residual memory.** Activations, temporary buffers and fragmented free space are not model states. The paper treats them with a separate set of optimizations (ZeRO-R) and they become the next bottleneck.

**How the pieces fit together.** Read the diagram left to right as a sequence of deletions: each stage removes one replicated block from every GPU and leaves one shard behind. The saving is largest where the block is largest (optimizer states), and the price rises only at the last step (an extra all-gather).

{{diagram:69_zero3_step|One ZeRO-3 training step: all-gather each layer's weights, compute, discard; repeat in backward with a reduce-scatter of the gradients; update only the owned shard.}}

### Walking through the ZeRO-3 data flow, block by block

1. **My shard of everything.** GPU $i$ owns the $i$-th equal slice of the flat parameter vector, with its fp32 master weights, momentum and variance. At 7.5B parameters and 64 GPUs that is $1.17\times10^{8}$ parameters per GPU.
2. **All-gather layer $l$.** Just before layer $l$ runs, the owners of its slices send them to everybody, so every GPU briefly holds the full weights of this single layer.
3. **Forward layer $l$.** Ordinary computation on the GPU's own micro-batch (different GPUs hold different examples). Activations are saved for backward.
4. **Discard layer $l$ weights.** Right after use, each GPU deletes the slices it does not own. At most about one layer is ever fully present.
5. **Loss.** The forward pass ends with a loss on the local micro-batch and backward begins.
6. **All-gather layer $l$ again.** Backward needs the weights, which were discarded; they are gathered once more, in reverse layer order. This second gather is the whole extra 50% of communication over plain DP.
7. **Backward layer $l$.** Each GPU computes a full-size gradient for layer $l$ from its own data.
8. **Reduce-scatter gradients.** The local gradients are summed across GPUs, but each slice of the sum is delivered only to the GPU that owns that slice (and divided by the number of GPUs to get the average).
9. **Discard weights and non-owned gradients.** Each GPU frees the borrowed weights and its local full-size gradient and keeps only its averaged slice.
10. **Adam on my shard.** Each GPU updates only the slice it owns, with its own fp32 master weights, momentum and variance.
11. **Updated shard.** The fp32 shard is converted to the fp16 working shard. The dashed arrow returns to the start of the next step.

**How the pieces fit together.** One step, one GPU: gather, compute, forget; gather, compute, send gradients to owners, forget; update the part you own. The cluster behaves like one big data-parallel job whose memory is spread out, and the only new cost is the extra traffic, which can be overlapped with computation.

## The math, simplified

### 1. Where the memory goes: the $16\Psi$ rule

Mixed-precision training [6] with Adam [5] (Section 3.1 of [1]) keeps fp16 parameters and gradients for the fast forward and backward passes, and fp32 copies for the update. For a model with $\Psi$ parameters:

$$\underbrace{2\Psi}_{\text{fp16 params}}+\underbrace{2\Psi}_{\text{fp16 grads}}+\underbrace{K\Psi}_{\text{optimizer states}},\qquad K=\underbrace{4}_{\text{fp32 params}}+\underbrace{4}_{\text{momentum}}+\underbrace{4}_{\text{variance}}=12$$

so the total is $2\Psi+2\Psi+12\Psi=16\Psi$ bytes.

**Reading it like a sentence:**
- $2\Psi$ and $2\Psi$ - 2 bytes per fp16 number for the weights and again for the gradients.
- $K\Psi$ - the part the optimizer needs between steps. $K=12$ for mixed-precision Adam: three fp32 arrays (master weights, first moment, second moment).
- If you drop the fp32 master copy the update loses precision (small updates vanish when added to fp16 weights), which is why it is there. If you use plain SGD without momentum, $K$ shrinks and ZeRO's stage 1 matters less.

**In numbers.** The paper's own example: GPT-2 with $\Psi=1.5\times10^{9}$. Weights alone: $2\Psi=3$ GB. Model states: $16\Psi=24$ GB, which is the "at least 24 GB" the paper quotes; with activations (the paper says about 60 GB for sequence length 1K and batch 32, or about 8 GB with activation checkpointing) [1] it does not fit in a 32 GB GPU. At 7.5B parameters: $16\times7.5\times10^{9}=120$ GB; at 1 trillion, $16$ TB. On a 32 GB GPU the maximum from model states alone is $32/16=2$ billion parameters (the paper's "less than 1.5B" is lower because activations and buffers also need room).

### 2. The three ZeRO-DP stages

With $N_d$ data-parallel GPUs, the model-state memory per GPU is (Figure 1 and Section 5 of [1]):

$$\begin{aligned}
\text{baseline:}\quad & (2+2+K)\Psi=16\Psi\\
P_{os}\ (\text{ZeRO-1}):\quad & 2\Psi+2\Psi+\frac{K\Psi}{N_d}=4\Psi+\frac{12\Psi}{N_d}\\
P_{os+g}\ (\text{ZeRO-2}):\quad & 2\Psi+\frac{(2+K)\Psi}{N_d}=2\Psi+\frac{14\Psi}{N_d}\\
P_{os+g+p}\ (\text{ZeRO-3}):\quad & \frac{(2+2+K)\Psi}{N_d}=\frac{16\Psi}{N_d}
\end{aligned}$$

**Reading it like a sentence:**
- Each stage divides *one more* block by $N_d$: first the $K\Psi$ block, then the $2\Psi$ of gradients, then the $2\Psi$ of parameters.
- Limits for large $N_d$: ZeRO-1 tends to $4\Psi$ (a 4x saving), ZeRO-2 to $2\Psi$ (8x), ZeRO-3 to $16\Psi/N_d$ (linear in $N_d$).
- Remove the $N_d$ from any term and you have replicated that block again. These formulas count model states only; activations and buffers are extra.

**In numbers.** $\Psi=7.5\times10^{9}$ and $N_d=64$ (the paper's Figure 1): baseline $120$ GB; ZeRO-1 $30+90/64=31.41$ GB; ZeRO-2 $15+105/64=16.64$ GB; ZeRO-3 $120/64=1.875$ GB. These reproduce the paper's 31.4, 16.6 and 1.88 [1]. For a 1-trillion-parameter model on $N_d=1024$ GPUs, ZeRO-3 needs $16\,\text{TB}/1024=15.6$ GB per GPU, which is within a 32 GB card (the paper says "16 GB"). Table 1 of the paper [1] (which the script regenerates, 54 entries) in excerpt:

| $N_d$ | 7.5B: $P_{os}$ / $P_{os+g}$ / $P_{os+g+p}$ | 128B: same three | 1T: same three |
|---|---|---|---|
| 1 | 120 / 120 / 120 | 2048 / 2048 / 2048 | 16000 / 16000 / 16000 |
| 16 | 35.6 / 21.6 / 7.5 | 608 / 368 / 128 | 4750 / 2875 / 1000 |
| 64 | 31.4 / 16.6 / 1.88 | 536 / 284 / 32 | 4187 / 2218 / 250 |
| 1024 | 30.1 / 15.1 / 0.12 | 513 / 257 / 2 | 4011 / 2013 / 15.6 |

(GB per GPU, model states only.) The paper [1] reads this table as: with 64 GPUs, models up to 7.5B, 14B and 128B parameters fit in 32 GB with the three stages; with 1024 GPUs the full ZeRO-3 fits 1 trillion.

**Real-world cost/benefit (our arithmetic).** A 13B model, which the paper trains without model parallelism on 128 GPUs [1]: baseline needs $16\times13=208$ GB per GPU, impossible. ZeRO-2 ($P_{os+g}$) gives $2\times13+14\times13/128=26+1.42=27.4$ GB, which fits a 32 GB GPU (leaving about 4.6 GB for activations); ZeRO-1 gives $53.2$ GB, which does not. ZeRO-3 would need only $208/128=1.6$ GB for the states.

### 3. Why partitioning does not change the training result

Adam [5] updates each parameter from its own gradient and its own two moments:

$$\begin{aligned}
m_j&\leftarrow\beta_1 m_j+(1-\beta_1)g_j\\
v_j&\leftarrow\beta_2 v_j+(1-\beta_2)g_j^{2}\\
\theta_j&\leftarrow\theta_j-\eta\,\frac{m_j/(1-\beta_1^{t})}{\sqrt{v_j/(1-\beta_2^{t})}+\epsilon}
\end{aligned}$$

**Derive it step by step.** Claim: if GPU $i$ applies these three lines only to the index set $S_i$ it owns (with the averaged gradient on $S_i$), and the sets $S_1,\dots,S_{N_d}$ partition $\{1,\dots,\Psi\}$, then after the all-gather the parameter vector is identical to what a replicated optimizer would produce.

1. In the three lines above, the update of coordinate $j$ uses only $g_j$, $m_j$, $v_j$, $\theta_j$ and the step counter $t$. No other coordinate appears (Adam is element-wise; this is exactly what "diagonal preconditioner" means).
2. In baseline DP every GPU holds the averaged gradient $\bar g_j=\frac1{N_d}\sum_{i'}g^{(i')}_j$ for all $j$ (all-reduce), and updates all coordinates.
3. In ZeRO, reduce-scatter delivers to GPU $i$ exactly the values $\bar g_j$ for $j\in S_i$. They are computed by the same sums as in step 2, so they are the same numbers (up to floating-point summation order, which the toy script keeps identical).
4. GPU $i$ updates $j\in S_i$ with the same inputs $(\bar g_j,m_j,v_j,\theta_j,t)$ as in baseline and therefore gets the same outputs.
5. Every $j$ belongs to exactly one $S_i$, so every coordinate is updated exactly once. The all-gather copies each updated slice to everybody. The final vector equals the baseline's. $\blacksquare$

**Reading it like a sentence:** ZeRO does not change the algorithm, only where each coordinate's bookkeeping lives. It would *not* work for an optimizer that mixes coordinates (a full-matrix preconditioner needs more thought); for Adam it is exact.

**In numbers.** Take 4 GPUs and 8 parameters, with shards $S_1=\{1,2\}$, $S_2=\{3,4\}$, and so on. The averaged gradient of parameter 3 is the mean of 4 local numbers, say $0.2,0.4,0.6,0.2$, whose mean is $0.35$; GPU 2 receives it, updates $m_3,v_3,\theta_3$, and sends the new $\theta_3$ to the others. GPU 1 never sees $g_3$. The script trains a 72-parameter MLP for 30 steps with $N_d=4$ simulated workers and confirms the final parameters differ from baseline by exactly $0.0$ for all three stages.

### 4. Communication volume

An all-reduce can be written as a reduce-scatter followed by an all-gather. With a ring algorithm on $N_d$ GPUs, split a vector of $\Psi$ elements into $N_d$ chunks of $\Psi/N_d$. In each of $N_d-1$ rounds every GPU sends one chunk to its neighbour, so a collective moves

$$(N_d-1)\cdot\frac{\Psi}{N_d}=\Psi\Big(1-\frac1{N_d}\Big)\approx\Psi\ \text{elements per GPU}$$

Then:

$$\begin{aligned}
\text{baseline DP (all-reduce):}\quad&\Psi+\Psi=2\Psi\\
\text{ZeRO-1, ZeRO-2:}\quad&\underbrace{\Psi}_{\text{reduce-scatter grads}}+\underbrace{\Psi}_{\text{all-gather new params}}=2\Psi\\
\text{ZeRO-3:}\quad&\underbrace{\Psi}_{\text{gather in forward}}+\underbrace{\Psi}_{\text{gather in backward}}+\underbrace{\Psi}_{\text{reduce-scatter grads}}=3\Psi
\end{aligned}$$

**Reading it like a sentence:**
- ZeRO-1 and ZeRO-2 replace one all-reduce by its two halves with the optimizer step *between* them, which is free: the data moved is identical (Section 7.2.1 of [1]).
- ZeRO-3 gathers every layer's weights once in the forward pass and once in the backward pass, because they are discarded between (Section 7.2.2 of [1]), plus the gradient reduce-scatter: $3\Psi$, which is $1.5\times$ the baseline ("a maximum of 1.5x communication").
- The paper counts elements, not bytes; with fp16 elements the byte count is twice the element count.

**In numbers.** Ring on $N_d=4$ GPUs with $\Psi=8$ elements: chunks of 2; each of 3 rounds sends 2 elements; one collective moves $6=\Psi(1-1/4)$ elements per GPU, and an all-reduce $12$. In the toy script (72 parameters, 4 GPUs) the counted traffic per step is $1.5\Psi$ for baseline, ZeRO-1 and ZeRO-2, and $2.25\Psi$ for ZeRO-3, ratio $1.5$ exactly (the factor $(N_d-1)/N_d=0.75$ is the finite-$N_d$ correction). Real scale (our arithmetic): for $\Psi=7.5\times10^9$ fp16 elements, $2\Psi$ is $30$ GB and $3\Psi$ is $45$ GB moved per GPU per step; at 12.5 GB/s (the paper's quoted inter-node link [1]) that would be 2.4 s versus 3.6 s if nothing overlapped, so in practice the traffic has to be overlapped with computation (the paper pipelines the gathers across the forward pass rather than doing them all at once).

### 5. The residual memory (ZeRO-R), briefly

After the model states shrink, activations become the issue. The paper's three remedies: (1) partition activation checkpoints across model-parallel GPUs, since MP replicates them (for a 100B model with batch 32, sequence length 1024, MP degree 16, about 33 GB of checkpoints per GPU drops to about 2 GB, and the 2 GB can be moved to CPU memory at the price of extra transfers); (2) use fixed-size buffers rather than buffers that grow with the model (a fused fp32 buffer for 3B parameters needs 12 GB: $3\times10^9\times4$ bytes); (3) defragment memory on the fly, because the paper saw out-of-memory errors with over 30% of memory still nominally free [1].

## Derive it step by step: why the bars are what they are

The three stage formulas in section 2 all come from one rule: *a block of $b$ bytes per parameter costs $b\Psi$ if replicated and $b\Psi/N_d$ if sharded.* Here is the full chain for ZeRO-2.

1. Start from the replicated total: $2\Psi+2\Psi+K\Psi$ (parameters, gradients, optimizer states).
2. Shard the optimizer states: $K\Psi\to K\Psi/N_d$. This is ZeRO-1: $4\Psi+K\Psi/N_d$.
3. Shard the gradients too: $2\Psi\to2\Psi/N_d$. Now the total is $2\Psi$ (replicated params) $+\ 2\Psi/N_d+K\Psi/N_d$.
4. Factor: $2\Psi+(2+K)\Psi/N_d$, and with $K=12$, $2\Psi+14\Psi/N_d$.
5. Large-$N_d$ limit: the fraction goes to zero, leaving $2\Psi$, versus $16\Psi$ at the start, an $8\times$ reduction. For ZeRO-1 the limit is $4\Psi$: $16/4=4\times$. For ZeRO-3 no term is replicated: $16\Psi/N_d$.
6. Check with numbers, $\Psi=7.5\text{e}9$, $N_d=64$: $15+14\times7.5/64=15+1.64=16.64$ GB.

**Try to reconstruct it yourself.** (a) Write the formula for a hypothetical optimizer with $K=4$ (for example SGD with fp32 master weights and momentum) under ZeRO-1. (b) For $\Psi=7.5\text{e}9$, how many GPUs does the ZeRO-3 states formula need to fit 32 GB? (c) Why does the ZeRO-3 communication volume exceed ZeRO-2's by exactly one $\Psi$?

<details><summary>Show solution</summary>

(a) $2\Psi+2\Psi+K\Psi/N_d=4\Psi+4\Psi/N_d$. (b) $16\times7.5\text{e}9/N_d\le32\text{e}9$ gives $N_d\ge3.75$, so 4 GPUs (30 GB; the paper's Table 1 row for $N_d=4$). (c) ZeRO-2 keeps weights resident; ZeRO-3 discards them after each use, so they must be gathered a second time for the backward pass: one extra $\Psi$.

</details>

## A tiny worked example by hand

A "model" with $\Psi=8$ parameters, 2 GPUs ($N_d=2$), Adam with $K=12$ (so 4 + 4 + 4 bytes).

- **Baseline per GPU:** params $2\times8=16$ B, grads $16$ B, optimizer $12\times8=96$ B. Total $128=16\Psi$ bytes.
- **ZeRO-1:** $16+16+96/2=80$ B. Formula $4\Psi+12\Psi/2=32+48=80$..
- **ZeRO-2:** $16+(16+96)/2=72$ B. Formula $2\Psi+14\Psi/2=16+56=72$..
- **ZeRO-3:** $128/2=64$ B.

Communication per GPU per step, ring, in elements: all-reduce $2\Psi(1-\tfrac12)=8$; ZeRO-3: $3\Psi(1-\tfrac12)=12$, i.e. $1.5\times8$.

One update: parameter 5 belongs to GPU 2. Both GPUs compute gradients for it from their own data, say $0.4$ and $0.8$. The reduce-scatter gives GPU 2 the mean $0.6$. GPU 2's momentum $m_5=0$ becomes $0.1\times0.6=0.06$ (with $\beta_1=0.9$) and so on; GPU 1 holds no $m_5$ at all.

## What actually changed vs. before

| | Plain data parallel | ZeRO-DP |
|---|---|---|
| Model-state memory per GPU | $16\Psi$ | $4\Psi+12\Psi/N_d$, $2\Psi+14\Psi/N_d$, or $16\Psi/N_d$ |
| Communication per step | $2\Psi$ | $2\Psi$ (stages 1, 2) or $3\Psi$ (stage 3) |
| Largest trainable (paper, 32 GB V100) | about 1.4B (DP alone) | 13B without model parallelism, on 128 GPUs; 100B+ combined with MP |
| Needs model changes | no | no (wraps a standard module) |

Reported results (quoted from the paper [1], not reproduced): the implementation, called ZeRO-100B, includes $P_{os+g}$ and ZeRO-R (not $P_p$) and ran on a cluster of 400 V100 GPUs (25 DGX-2 nodes, 800 Gbps inter-node bandwidth). The authors report training models of up to 170B parameters, a sustained 15 petaflops (over 30% of peak) for 8B to 100B models, up to 10x speedup over the Megatron-LM baseline, super-linear scaling for a 60B model from 64 to 400 GPUs (more GPUs free memory for larger batches), and that ZeRO powered Turing-NLG, a 17B-parameter language model. The 1-trillion-parameter result is an analysis of memory and communication (Table 1), not a trained model: the paper states that actual training would still need exaflop-class compute (about 140 days for a Bert-Large-style data budget on the same hardware by their estimate, and in practice over a year).

## Run it yourself

`book/code/ch69_zero_memory.py` runs in about a second. Part 1 gets $2+2+12=16$ bytes per parameter. Part 2 implements the memory calculator, regenerates the paper's Table 1 (all 54 entries, asserting agreement within the paper's rounding) and Table 2 (the maximum model size on 32 GB GPUs: 2B baseline, 7.6B, 14.4B and 128B on 64 GPUs). Part 3 prints the communication volume with the exact $(N_d-1)/N_d$ factors. Part 4 is the toy: 4 simulated workers train a three-layer tanh network with manual backprop and Adam under baseline DP and ZeRO-1, -2, -3 (with real per-layer gathers and discards, counting the elements moved), and asserts the final parameters equal the baseline's.

```bash
python book/code/ch69_zero_memory.py
```

The toy has $\Psi=72$ parameters and models memory by counting elements with the paper's byte widths; the persistent bytes per worker come out $504,396,288$ versus baseline $1152$ for stages 1, 2, 3, i.e. $2.29\times,2.91\times,4.00\times$, equal to the formulas at $N_d=4$.

## Why it matters / what to remember

- **$16\Psi$ is the number to remember.** Mixed-precision Adam needs 16 bytes per parameter of model state: 2 for fp16 weights, 2 for fp16 gradients, 12 for the fp32 master copy and the two moments.
- **Replication is the waste.** Data parallelism keeps $N_d$ identical copies; ZeRO keeps one, in shards.
- **Stage by stage.** ZeRO-1 4x, ZeRO-2 up to 8x, ZeRO-3 a factor $N_d$ memory reduction (all for model states).
- **The price is small and known.** No extra communication for stages 1 and 2, 1.5x for stage 3.
- **It does not change the maths.** Adam is element-wise, so a sharded update gives bit-identical parameters; only the location of the state changes.

## Common misunderstandings

- "ZeRO is model parallelism." It is a data-parallel scheme: each GPU still processes its own examples with the full layer (gathered on demand), and the activations are not split across GPUs by ZeRO-DP.
- "ZeRO-3 communicates the model every step so it must be much slower." The extra traffic is $\Psi$ on top of $2\Psi$, spread over the forward and backward passes; the paper reports high throughput for the stages it implemented ($P_{os+g}$), and does not measure stage 3.
- "The paper trained a trillion-parameter model." It showed the memory analysis (Table 1) says it would fit on 1024 GPUs; the implementation covered $P_{os+g}$, with models up to 170B.
- "Partitioning optimizer states changes the optimizer." No: each coordinate is updated by the same formula with the same inputs, only on a different device.
- "ZeRO removes the activation problem." Activations, buffers and fragmentation are separate (ZeRO-R); a model whose states fit can still run out of memory.

## Check your understanding

### Exercise 1 - Memory accounting

A model has $\Psi=3\times10^{9}$ parameters. How much memory does mixed-precision Adam need per GPU for model states under plain data parallelism? Does it fit on a 32 GB GPU?

<details><summary>Show solution</summary>

$16\Psi=48\times10^{9}$ bytes $=48$ GB. It does not fit in 32 GB (before even counting activations). The paper makes a similar point: a fused fp32 buffer for 3B parameters alone is 12 GB.

</details>

### Exercise 2 - The stages for a 13B model

For $\Psi=13\times10^{9}$ and $N_d=64$ GPUs, compute the model-state memory per GPU under ZeRO-1, ZeRO-2 and ZeRO-3. Which stages fit in 32 GB?

<details><summary>Show solution</summary>

ZeRO-1: $4\times13+12\times13/64=52+2.44=54.4$ GB (no). ZeRO-2: $2\times13+14\times13/64=26+2.84=28.8$ GB (yes, barely, leaving about 3 GB for activations). ZeRO-3: $208/64=3.25$ GB (yes).

</details>

### Exercise 3 - Communication

For the same model in the ring model with $N_d=64$ and ignoring the $(N_d-1)/N_d$ factor, how many elements does each GPU move per step under plain DP, ZeRO-2 and ZeRO-3? What is the ratio ZeRO-3/DP?

<details><summary>Show solution</summary>

$2\Psi=26\times10^{9}$ for DP and ZeRO-2; $3\Psi=39\times10^{9}$ for ZeRO-3; ratio $1.5$. With the exact factor $63/64$ each count is multiplied by $0.984$ and the ratio is still $1.5$.

</details>

### Exercise 4 - Why gather twice?

Explain why ZeRO-3's forward and backward passes each need an all-gather of the parameters, while ZeRO-2's do not.

<details><summary>Show solution</summary>

ZeRO-2 keeps a full copy of the fp16 parameters on every GPU, so both passes read them locally. ZeRO-3 keeps only a shard, borrows each layer's weights for the forward pass and discards them (otherwise memory would not shrink); the backward pass needs them again in reverse order, so they are gathered a second time.

</details>

### Exercise 5 - A different optimizer

Plain SGD with fp16 weights and no master copy and no momentum has $K=0$. What are the model-state bytes per parameter under baseline DP, and what does ZeRO-1 save?

<details><summary>Show solution</summary>

Baseline: $2+2+0=4$ bytes per parameter. ZeRO-1 gives $4\Psi+0=4\Psi$ - it saves nothing, because there is no optimizer state to partition. ZeRO-2 would give $2\Psi+2\Psi/N_d$ and ZeRO-3 $4\Psi/N_d$. The stage 1 saving is proportional to $K$.

</details>

### Exercise 6 - Equivalence

Why does partitioning Adam's states give the same parameters as the unpartitioned version, but would not for an optimizer that multiplies the gradient by a full $\Psi\times\Psi$ matrix?

<details><summary>Show solution</summary>

Adam's update of coordinate $j$ depends only on $g_j,m_j,v_j,\theta_j$; a GPU that owns coordinate $j$ has everything needed. A full-matrix preconditioner computes each updated coordinate from *all* gradient coordinates, so a GPU owning only a slice could not compute its slice's update without receiving the rest of the gradient (extra communication).

</details>

## Source papers

- arXiv 1910.02054, *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He (Microsoft). First submitted 4 October 2019; I read version v3 (13 May 2020).

Read in this order: Section 3 (where the memory goes, with the $K=12$ accounting), Figure 1 and Section 5 (the three stages and Table 1), Section 7 (the communication analysis, $2\Psi$ versus $3\Psi$), then Section 10 for the measured results. Not independently verified: the experimental throughput, model-size and speedup claims quoted above (reported by the authors, not reproduced); the exact timing assumptions behind the 140-day estimate; and everything in the toy script, which models memory by counting elements rather than measuring a GPU.

## What's next

Chapter 56 showed how to fit a big model by training only a few extra parameters; this chapter showed how to fit it by sharing the states across many GPUs. Chapter 54 (FlashAttention) attacks the activation side of the memory problem, and Chapter 53 (MoE) makes models bigger without making each token pay for all the parameters.

## References

[1] Rajbhandari, S., Rasley, J., Ruwase, O., He, Y. (2020). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. arXiv preprint arXiv:1910.02054 (read: v3, 13 May 2020). <https://arxiv.org/abs/1910.02054>

[2] Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., Catanzaro, B. (2019). Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv preprint arXiv:1909.08053. <https://arxiv.org/abs/1909.08053>

[3] Huang, Y., Cheng, Y., Bapna, A., Firat, O., Chen, D., Chen, M., Lee, H., Ngiam, J., Le, Q. V., Wu, Y., Chen, Z. (2019). GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. <https://arxiv.org/abs/1811.06965>

[4] Harlap, A., Narayanan, D., Phanishayee, A., Seshadri, V., Devanur, N., Ganger, G., Gibbons, P. (2018). PipeDream: Fast and Efficient Pipeline Parallel DNN Training. arXiv preprint arXiv:1806.03377. <https://arxiv.org/abs/1806.03377>

[5] Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. *International Conference on Learning Representations (ICLR 2015)*. <https://arxiv.org/abs/1412.6980>

[6] Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., Wu, H. (2018). Mixed Precision Training. *International Conference on Learning Representations (ICLR 2018)*. <https://arxiv.org/abs/1710.03740>
