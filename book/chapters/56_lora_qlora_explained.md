# Chapter 56: LoRA and QLoRA Explained - Fine-Tuning With a Tiny Sticky Note

## ELI5 (the one-minute version)

Imagine your school has a gigantic, beautifully printed encyclopedia. Everyone agrees it is great, but now your class needs a version that is good at football facts. You have two options. Option one: reprint the entire encyclopedia with football corrections. That costs a fortune, takes a truck to move, and if ten classes want ten different versions you need ten encyclopedias. Option two: keep the one big book untouched and stick a small note on a few pages saying "when you read this page, also remember this." The notes are tiny, you can make them in an afternoon, and you can swap the football notes for cooking notes in a second. LoRA is option two.

QLoRA adds a second trick. The big book is so heavy that you cannot even lift it onto your desk. So you photocopy it in a coarser, lower-quality ink that takes a quarter of the space. You do not write on the photocopy - you only write on your sticky notes, and you read the photocopy while you do. The clever part is how to choose the coarse ink: instead of spacing the shades evenly, you put more shades where most of the text actually lives. That "where it lives" is a bell curve, and this book already knows bell curves well.

**What problem did the authors have?** Fine-tuning a giant model means storing and updating a second giant copy for every task, which is slow, huge, and expensive - they wanted to train a few thousand numbers instead of billions, and (for QLoRA) to do it on a single GPU.

## The backstory

By 2021, GPT-3 had about 175 billion parameters. The LoRA paper states the cost problem plainly: full fine-tuning learns a separate set of parameters $\Delta\Phi$ whose size equals the size of the original model, so storing and deploying many independently fine-tuned instances is "challenging, if at all feasible." Per task, a full copy.

People had already tried cheaper routes. **Adapter layers** insert small extra modules into the network, but they add depth and so add inference latency. **Prefix tuning** adds trainable tokens to the input, which eats into the usable sequence length. LoRA's authors wanted something that adds no extra latency at inference and also reduces memory.

Their motivating observation came from earlier work (Aghajanyan et al., 2020): pretrained language models have a low **intrinsic dimension** - they can still learn efficiently even if you only let them move inside a randomly chosen small subspace. LoRA's authors hypothesized that the weight *update* during adaptation also has a low intrinsic rank.

Two years later, the QLoRA authors (Dettmers, Pagnoni, Holtzman, Zettlemoyer) attacked the other bottleneck: even with LoRA, you still have to hold the frozen 16-bit base model in memory. They report that regular 16-bit finetuning of a 65B model needs more than 780 GB of GPU memory, and that QLoRA brings the requirement below 48 GB, so one GPU is enough.

## The core idea in plain words

**LoRA.** Take a big weight matrix $W_0$ (say 12288 by 12288). Freeze it. Learn the *change* to it, but force that change to be the product of two skinny matrices:

```
        d x k  (huge, frozen)                  d x r   r x k  (tiny, trained)
   x --> [ W0 ] ------------------+--> h        [ B ]   [ A ]
   |                              |
   +---> [ A ] --> [ B ] --(x a/r)+
          k->r      r->d
```

The input flows down two roads. The big road is the original layer. The small road squeezes the input down to $r$ numbers (matrix $A$) and expands it back (matrix $B$). The two outputs are added. Because $r$ is tiny (the paper uses values like 1, 2, 4, 8), the small road has very few parameters.

**QLoRA.** Store $W_0$ in 4 bits per number, but whenever you need to compute with it, convert a block back to 16-bit for the matrix multiplication. Gradients flow *through* the frozen 4-bit weights into the 16-bit LoRA matrices. Only the LoRA matrices are updated.

## The math, simplified

### 1. The objective and the low-rank update

Full fine-tuning (LoRA paper, Eq. 1) maximizes the conditional language-modeling log-likelihood over all parameters $\Phi$:

$$\max_{\Phi}\ \sum_{(x,y)\in\mathcal Z}\ \sum_{t=1}^{|y|}\log P_{\Phi}\big(y_t \mid x, y_{<t}\big)$$

**Reading it like a sentence:**
- $\mathcal Z$ - the fine-tuning dataset of (context $x$, target $y$) pairs, for example (question, SQL query).
- $\sum_t \log P_\Phi(y_t\mid x,y_{<t})$ - how likely the model finds each next target token given the context and the target so far. This is the log-likelihood of Chapter 10.
- $\max_\Phi$ - change every parameter to make the correct answers more likely. In full fine-tuning $\Phi$ starts at $\Phi_0$ and moves to $\Phi_0+\Delta\Phi$, and $|\Delta\Phi|=|\Phi_0|$. That equality is the problem.

LoRA (Eq. 2) replaces $\Delta\Phi$ by a function of a much smaller parameter set $\Theta$:

$$\max_{\Theta}\ \sum_{(x,y)\in\mathcal Z}\ \sum_{t=1}^{|y|}\log p_{\Phi_0+\Delta\Phi(\Theta)}\big(y_t \mid x, y_{<t}\big)$$

**Reading it like a sentence:**
- $\Theta$ - the only things we train, with $|\Theta|\ll|\Phi_0|$. The paper says it can be as small as 0.01% of $|\Phi_0|$ for GPT-3 175B.
- $\Phi_0$ - the frozen pretrained weights. Removing the freeze gives back full fine-tuning.

### 2. The low-rank forward pass

For a pretrained weight $W_0\in\mathbb R^{d\times k}$, LoRA constrains the update (paper Eq. 3 and the surrounding text):

$$\begin{aligned}
W &= W_0 + \Delta W = W_0 + BA, \qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\ r\ll\min(d,k)\\[2pt]
h &= W_0x + \Delta W x = W_0x + BAx
\end{aligned}$$

The paper additionally multiplies $\Delta Wx$ by $\alpha/r$, giving the version people actually implement:

$$h \;=\; W_0x \;+\; \frac{\alpha}{r}\,B\,(A\,x)$$

**Reading it like a sentence:**
- $W_0x$ - what the frozen model would have output. Delete the other term and you have the original model.
- $A x$ - squeeze the $k$-dimensional input into $r$ numbers. This is the "bottleneck."
- $B(Ax)$ - expand those $r$ numbers back to $d$ outputs. The update can only point in directions spanned by the $r$ columns of $B$, so $\Delta W$ has rank at most $r$.
- $\alpha/r$ - a fixed scale. The paper says $\alpha$ is a constant in $r$, that tuning it is roughly like tuning the learning rate (with Adam), and that the scaling reduces the need to retune hyperparameters when you change $r$. The authors simply set $\alpha$ to the first $r$ they tried and did not tune it. (This chapter uses the LoRA paper's $A, B$; the QLoRA paper writes the same idea as $s\,\mathbf X\mathbf L_1\mathbf L_2$ with a scalar $s$ - a rename, not a change.)

**Why $B=0$?** The paper uses a random Gaussian initialization for $A$ and zero for $B$, so $\Delta W=BA=0$ at the start. Reading it: step zero of training is *exactly* the pretrained model - you start from a good place and move away from it. If both were zero, the gradients to each would be zero (each gradient is multiplied by the other matrix) and nothing would ever move; if both were random, you would begin with a random perturbation of a good model. One zero, one random avoids both.

### 3. Parameter counts

A full matrix has $d\cdot k$ parameters; the LoRA pair has $r(d+k)$:

$$\underbrace{dk}_{\text{full update}} \quad\text{vs.}\quad \underbrace{r\,(d+k)}_{\text{LoRA}}, \qquad \text{ratio}=\frac{r(d+k)}{dk}$$

**Reading it like a sentence:**
- For a square matrix $d=k$ the ratio is $2r/d$. With $d=12288$ and $r=4$ that is $8/12288\approx0.065\%$ per matrix.
- Make $r$ equal to the full rank and the LoRA pair has *more* parameters than a plain update ($2d^2>d^2$). The saving only exists because $r\ll d$.

The paper's budget experiment: GPT-3 175B has 96 layers and $d_{\text{model}}=12288$. Adapting $W_q$ and $W_v$ with $r=4$ gives $2\times96\times4\times(12288+12288)=18{,}874{,}368$ trainable parameters, the "18M" budget in the paper's Table 5.

### 4. Merging at inference

$$W = W_0 + \frac{\alpha}{r}BA \quad\Longrightarrow\quad h = Wx$$

**Reading it like a sentence:**
- After training, compute the sum once and store $W$. Inference then has the same shape and cost as the original model - "no additional inference latency."
- To switch tasks, subtract $\frac{\alpha}{r}BA$ and add another task's pair. A fix-up of a few megabytes, not a reload of hundreds of gigabytes.
- The limitation the paper names: if you merge, you cannot batch requests for *different* tasks in one forward pass, because each would need a different $W$.

### 5. Why would a low rank be enough? (intrinsic dimension)

Think of the weight space as a huge room, and fine-tuning as walking from the pretrained point to a good task-specific point. Aghajanyan et al. found that you can restrict the walk to a randomly oriented low-dimensional flat slice of the room and still reach a good place. LoRA's bet is the matrix version of this: the *difference* matrix $\Delta W$ lives close to a low-dimensional family of matrices.

The paper checks this in Section 7. With the budget fixed at 18M, spreading rank 4 over $W_q$ and $W_v$ beat putting rank 8 into a single matrix type (WikiSQL 73.7 vs 70.4 for $W_q$ alone and 73.0 for $W_v$ alone; each $\pm0.5$). And for $\{W_q,W_v\}$ on WikiSQL, $r=1$ gave 73.4, $r=8$ gave 73.8 and $r=64$ gave 73.5, all within noise of each other. Reading it: a very small rank already captures what the task needs.

*Honest caveat:* low intrinsic rank is an empirical finding about these tasks and models, not a theorem. A task that needs to inject a lot of new knowledge may need a larger $r$.

### 6. QLoRA: block-wise quantization (the baseline)

QLoRA paper Eq. 1-2 describe plain absmax quantization of a tensor $\mathbf X$ to 8-bit integers:

$$\begin{aligned}
\mathbf X^{\text{Int8}} &= \operatorname{round}\!\Big(\tfrac{127}{\operatorname{absmax}(\mathbf X)}\,\mathbf X\Big)=\operatorname{round}(c\cdot\mathbf X)\\[2pt]
\operatorname{dequant}(c,\mathbf X^{\text{Int8}}) &= \mathbf X^{\text{Int8}}/c
\end{aligned}$$

**Reading it like a sentence:**
- $c$ - the quantization constant: stretch the tensor so its largest-magnitude entry hits the end of the integer range.
- One huge outlier makes $c$ small and squeezes every other value into a few bins. The cure is to chop the tensor into blocks and give each block its own $c$. QLoRA uses a block size of 64 for the weights.

### 7. 4-bit NormalFloat (NF4)

Here is the idea carefully, in four steps.

**Step 1 - what should a 4-bit code do?** Four bits give 16 values. We must choose *which* 16 numbers to snap weights to. A good choice puts values where many weights are. A **quantile quantizer** makes each of the 16 bins catch the *same fraction* of the data: $1/16$ of the weights per bin. The paper calls this information-theoretically optimal: every one of the 16 codes is used equally often, so no code is wasted (Chapter 21's entropy is maximal when the 16 outcomes are equally likely).

**Step 2 - why can we compute the quantiles in advance?** Estimating quantiles of an arbitrary tensor is expensive. But the paper observes that trained weights are usually zero-centered and roughly normal with some standard deviation $\sigma$ (their Appendix F). If you divide a block by a scale, every block looks like the *same* shape of distribution, so the quantiles of $N(0,1)$ (Chapter 6) can be computed once and reused for every block. Standardizing by dividing by a scale is exactly the z-score idea of Chapter 6.

**Step 3 - the formula.** The paper defines the $2^k$ data type values (their Eq. 4) as midpoints between neighboring quantiles of the standard normal:

$$q_i \;=\; \tfrac12\Big(Q_X\!\big(\tfrac{i}{2^k+1}\big) + Q_X\!\big(\tfrac{i+1}{2^k+1}\big)\Big)$$

**Reading it like a sentence:**
- $Q_X$ - the quantile function (inverse CDF) of $N(0,1)$. $Q_X(0.5)=0$, $Q_X(0.975)\approx1.96$.
- $q_i$ - the average of two neighboring quantile cut-points, i.e. the center of one bin.
- Dense in the middle (where the normal curve is tall), sparse in the tails. Replace this by evenly spaced values and you get a uniform grid, which wastes codes on the sparse tails.

A plain symmetric version has no exact zero, and zero matters (padding and zero-valued weights should round-trip exactly). So the paper builds an asymmetric data type: $2^{k-1}$ quantile values for the negative side, $2^{k-1}+1$ for the positive side, merge, and remove the duplicate zero. For $k=4$ that is $8+9=17$ values with two zeros; dropping one zero leaves 16 values (7 negative, an exact 0, and 8 positive), which are then normalized into $[-1,1]$. The paper lists the exact NF4 values in its Appendix E; the first few are $-1.0,\,-0.696,\,-0.525,\,-0.395,\ldots$ and the last few are $\ldots,\,0.440,\,0.563,\,0.723,\,1.0$, with an exact $0.0$ in the middle.

**Step 4 - using it.** For each block of 64 weights: divide by the block's absmax so everything is in $[-1,1]$; replace each entry by the nearest of the 16 NF4 values and store its 4-bit index; store the absmax as the block's constant. To use the weights, look up the values and multiply by the constant.

*A note on my toy:* the paper text and Eq. 4 use the $2^k+1$ denominators, but the paper text I read does not spell out how the outermost quantiles (probability 0 and 1, which are infinite for a normal) are kept finite. In `ch56_lora.py` I build the same asymmetric quantile table with `scipy.stats.norm.ppf` and an end-point probability of $0.9677$, a constant I chose because it reproduces the paper's Appendix E list to three decimals (maximum difference printed as $0.000$). Treat 0.9677 as my fitted constant, not as a quote from the paper.

### 8. Double quantization and the memory arithmetic

Block size 64 means one 32-bit constant per 64 weights:

$$\frac{32}{64}=0.5\ \text{bits per parameter}$$

Double quantization quantizes those constants again (8-bit floats, block size 256, with a second-level 32-bit constant per 256 first-level constants):

$$\frac{8}{64}+\frac{32}{64\cdot256}=0.125+0.00195\approx0.127\ \text{bits per parameter}$$

**Reading it like a sentence:**
- $8/64$ - each first-level constant now costs 8 bits and is shared by 64 weights.
- $32/(64\cdot256)$ - one 32-bit second-level constant is shared by $256$ blocks of $64$ weights.
- Saving $=0.5-0.127=0.373$ bits per parameter, which the paper says is about 3 GB for a 65B model. (Check: $0.373\times65\times10^9/8\approx3.0\times10^9$ bytes.)

### 9. The QLoRA layer and paged optimizers

For one linear layer with one adapter, the QLoRA paper writes (Eq. 5-6):

$$\begin{aligned}
\mathbf Y^{\text{BF16}} &= \mathbf X^{\text{BF16}}\,\operatorname{doubleDequant}\!\big(c_1^{\text{FP32}},c_2^{\text{k-bit}},\mathbf W^{\text{NF4}}\big) + \mathbf X^{\text{BF16}}\mathbf L_1^{\text{BF16}}\mathbf L_2^{\text{BF16}}
\end{aligned}$$

**Reading it like a sentence:**
- $\mathbf W^{\text{NF4}}$ - the frozen base weights stored in 4 bits. The doubleDequant step turns them back into 16-bit values just in time for the multiplication.
- $\mathbf L_1\mathbf L_2$ - the LoRA pair (our $A$ and $B$ up to transposition and naming), kept in 16-bit BrainFloat and the only trainable part.
- Remove the second term and this is quantized inference. Remove the quantization and this is ordinary LoRA.
- Only gradients with respect to the adapters are needed. They still have to be propagated *through* the dequantized weights.

**Paged optimizers.** Gradient checkpointing causes occasional memory spikes on long sequences. Paged optimizers store optimizer states in NVIDIA unified memory, which automatically moves pages to CPU RAM when the GPU runs out and back when needed - the same idea as an operating system swapping memory to disk - so a spike slows things briefly instead of crashing the run.

## A tiny worked example by hand

**LoRA with $r=1$.** Let the frozen layer and a trained pair be

$$W_0=\begin{pmatrix}1&2&0\\0&1&1\\1&0&1\end{pmatrix},\quad B=\begin{pmatrix}1\\0\\2\end{pmatrix},\quad A=\begin{pmatrix}1&-1&0.5\end{pmatrix},\quad \alpha=2,\ r=1,\ \tfrac{\alpha}{r}=2,\quad x=\begin{pmatrix}2\\1\\2\end{pmatrix}.$$

Unmerged path:

$$\begin{aligned}
Ax &= 1\cdot2 + (-1)\cdot1 + 0.5\cdot2 = 2\\
W_0x &= (2+2+0,\ 1+2,\ 2+2)=(4,3,4)\\
\tfrac{\alpha}{r}B(Ax) &= 2\cdot(1,0,2)\cdot 2=(4,0,8)\\
h &= (4,3,4)+(4,0,8)=(8,3,12)
\end{aligned}$$

Merged path: $\tfrac{\alpha}{r}BA=\begin{pmatrix}2&-2&1\\0&0&0\\4&-4&2\end{pmatrix}$, so $W=\begin{pmatrix}3&0&1\\0&1&1\\5&-4&3\end{pmatrix}$ and $Wx=(6+0+2,\ 1+2,\ 10-4+6)=(8,3,12)$. Same answer.

Parameters: the pair has $r(d+k)=1\cdot(3+3)=6$ numbers versus $dk=9$. The update matrix has rank 1 (every row is a multiple of the same row $A$), and the middle row is zero simply because the middle entry of $B$ is $0$. At $d=k=12288$ and $r=4$ the same arithmetic gives $98{,}304$ versus $150{,}994{,}944$.

**One block of NF4.** Take four weights $w=(0.03,-0.05,0.01,0.02)$. Absmax $=0.05$, so normalized $z=(0.6,-1,0.2,0.4)$. Nearest NF4 values (from the paper's Appendix E list): $0.6\to0.5626$, $-1\to-1$, $0.2\to0.1609$, $0.4\to0.4407$. Dequantized (times $0.05$): $(0.02813,\,-0.05,\,0.00805,\,0.02204)$. Errors: $(0.00187,\,0,\,0.00195,\,-0.00204)$, mean squared error $2.86\times10^{-6}$. Note that the absmax element $-1$ is stored exactly. (For this particular 4-number block a uniform 16-level grid happens to do slightly *better*, $2.78\times10^{-6}$ - one block proves nothing; the advantage of NF4 is an average over thousands of normal-ish weights, measured below.)

## What actually changed vs. before

Facts below are the ones the papers state (LoRA numbers are for GPT-3 175B).

| | Full fine-tuning | LoRA / QLoRA |
|---|---|---|
| Trainable parameters per task | all, $\approx175$B | as small as 0.01% of that |
| Checkpoint per task ($r=4$, $W_q,W_v$) | 350 GB | about 35 MB (roughly 10,000x smaller) |
| Training VRAM (Adam) | 1.2 TB | 350 GB |
| Training throughput | 32.5 tokens/s per V100 | 43.1 tokens/s per V100 (the paper says 25% speedup) |
| Extra inference latency | none | none once merged |
| 65B finetuning memory (QLoRA) | more than 780 GB | under 48 GB |
| Quantization constants | 0.5 bits/param | 0.127 bits/param with double quantization |

LoRA's authors also report on-par or better quality than full fine-tuning on several benchmarks; QLoRA reports that 4-bit NF4 with double quantization recovers the 16-bit LoRA MMLU performance, and that FP4 lags the 16-bit baseline by about one percentage point. I read those claims in the paper's text; I did not reproduce the benchmarks.

## Run it yourself

`book/code/ch56_lora.py` prints every number in this chapter: the parameter-count table for GPT-3-sized matrices, the singular values and best rank-$r$ approximation error of a perturbation, a tiny LoRA trained by gradient descent from $B=0$ (and the merge/un-merge check, which agrees to about $10^{-15}$), the toy NormalFloat table versus uniform 4-bit and int4 quantizers, bin occupancy, and the double-quantization arithmetic. It runs headless in about ten seconds.

```bash
python book/code/ch56_lora.py
```

Measured results to look for: the best rank-3 fit of a perturbation built from three directions plus noise leaves a relative error of $0.0109$ while rank 1 leaves $0.7359$; the trained LoRA ($r=4$) reaches relative error $0.0109$ versus $0.0106$ for the SVD optimum; and on Gaussian weights with block size 64 the mean squared quantization error is $4.07\times10^{-6}$ (uniform 16 levels), $4.63\times10^{-6}$ (symmetric int4) and $3.37\times10^{-6}$ (NF4), a ratio of $1.21$ and $1.38$ to NF4. Bin occupancy is more even for NF4 than for uniform but not perfectly equal, because absmax normalization of finite blocks is not the same as exact standard-normal standardization.

## Why it matters / what to remember

- **Fine-tuning is mostly a small move.** The update $\Delta W$ is well approximated by a low-rank matrix, so you train $r(d+k)$ numbers instead of $dk$.
- **$B=0$ makes training start exactly at the pretrained model**, and merging $W_0+\frac{\alpha}{r}BA$ makes inference free of extra latency.
- **NF4 is just "quantiles of a normal distribution."** Put codes where the weights are; it is the Chapter 6 bell curve plus a z-score-like rescale per block.
- **Quantization constants cost real memory**: 0.5 bits per parameter at block size 64, which double quantization cuts to 0.127.
- **QLoRA's trick is separation of roles**: storage in 4-bit, computation in 16-bit, learning only in the adapters.

## Common misunderstandings

- "LoRA is quantization." No. LoRA changes *what is trained*; quantization changes *how the frozen part is stored*. QLoRA combines both.
- "Rank $r$ means the model has rank $r$." No. $W_0$ keeps full rank; only the *update* $BA$ has rank at most $r$.
- "Low rank means low accuracy." The paper's results show rank 1-8 already works on the studied tasks, but it is an empirical finding, not a guarantee for every task.
- "4-bit training means gradients are 4-bit." No. Weights are stored in 4 bits, dequantized to BFloat16 for compute, and the trainable adapter weights and gradients are 16-bit.
- "NF4 is optimal for all weights." It is optimal (equal-mass bins) for *normally distributed* data; the paper argues real weights are close to normal and shows empirical gains over FP4 and Int4, but outliers still exist.

## Check your understanding

### Exercise 1 - Count the parameters

A layer has $d=4096$ and $k=4096$. How many trainable parameters does a LoRA update with $r=8$ have, and what fraction of the full $dk$ matrix is that?

<details><summary>Show solution</summary>

$r(d+k)=8\times(4096+4096)=65{,}536$. Full matrix: $4096^2=16{,}777{,}216$. Fraction $=65{,}536/16{,}777{,}216=1/256\approx0.39\%$. (Equivalently $2r/d=16/4096$.)

</details>

### Exercise 2 - The zero start

Why does LoRA initialize $B=0$ but $A$ random, and what would happen if both were zero?

<details><summary>Show solution</summary>

With $B=0$ the update $BA$ is zero, so training starts from the exact pretrained function. If both were zero, the gradient with respect to $B$ is proportional to $A$ (zero) and the gradient with respect to $A$ is proportional to $B$ (zero), so neither would ever move. With $A$ random and $B=0$, the gradient to $B$ is nonzero immediately, and after one step $B$ is nonzero, which then lets $A$ learn too.

</details>

### Exercise 3 - Merge by hand

With $W_0=\begin{pmatrix}1&0\\0&1\end{pmatrix}$, $B=\begin{pmatrix}1\\2\end{pmatrix}$, $A=\begin{pmatrix}3&-1\end{pmatrix}$, $\alpha/r=0.5$ and $x=(1,1)^\top$, compute $h$ unmerged and then merged.

<details><summary>Show solution</summary>

Unmerged: $Ax=3-1=2$; $0.5\cdot B\cdot2=(1,2)$; $W_0x=(1,1)$; $h=(2,3)$.
Merged: $BA=\begin{pmatrix}3&-1\\6&-2\end{pmatrix}$, times $0.5$ gives $\begin{pmatrix}1.5&-0.5\\3&-1\end{pmatrix}$, so $W=\begin{pmatrix}2.5&-0.5\\3&0\end{pmatrix}$ and $Wx=(2,3)$. Same.

</details>

### Exercise 4 - Quantile bins

For a standard normal, what is the probability mass of each of 16 equal-mass bins, and where is the cut point between the 8th and 9th bin? Use the symmetry of the normal (Chapter 6).

<details><summary>Show solution</summary>

Each bin has mass $1/16=0.0625$. The 8th/9th cut point is the 50% quantile, which is $0$. The outermost cut points are the $1/16=6.25\%$ and $15/16=93.75\%$ quantiles, which are about $\mp1.534$. So the central bins are narrow and the outer bins reach far into the tail - the opposite of a uniform grid.

</details>

### Exercise 5 - Double quantization

If the second-level constants use block size 128 instead of 256 (8-bit first-level constants, 32-bit second-level, weight block 64), what is the bits-per-parameter cost?

<details><summary>Show solution</summary>

$\frac{8}{64}+\frac{32}{64\cdot128}=0.125+0.00390625=0.12890625\approx0.129$ bits per parameter, slightly more than 0.127 for block size 256. The saving over the 0.5 baseline is $0.371$.

</details>

### Exercise 6 - Why not just quantize without adapters?

Name one thing QLoRA gets from the adapters that plain 4-bit quantization cannot.

<details><summary>Show solution</summary>

The ability to *learn* the task. A 4-bit model alone is frozen and slightly degraded from quantization error. The paper reports that adapter finetuning on top of the quantized model recovers the performance that quantization lost, so 4-bit QLoRA matches 16-bit LoRA on the tested setups.

</details>

## Source papers

- arXiv 2106.09685, *LoRA: Low-Rank Adaptation of Large Language Models*, Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. First submitted 17 Jun 2021; I read version v2 (16 Oct 2021).
- arXiv 2305.14314, *QLoRA: Efficient Finetuning of Quantized LLMs*, Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. Submitted 23 May 2023 (version v1 listed).

Read in this order: LoRA Section 4 (method), then Section 7.2 (the rank experiments); QLoRA Section 3 (NF4, double quantization, paged optimizers) and Appendix E (the exact NF4 values) and F (normality of weights). Notation note: I use the LoRA paper's $A$, $B$, $\alpha$, $r$; the QLoRA paper calls the pair $\mathbf L_1,\mathbf L_2$ with scale $s$. Not independently verified: the choice of the constant $0.9677$ in my toy (see Step 4 note), and the benchmark numbers (quoted, not reproduced).

## What's next

Chapter 57, *Speculative Decoding Explained: Draft Fast, Verify Once*, moves from making training cheap to making generation fast - and uses a Metropolis-like accept/reject rule (Chapter 24) with a proof that the output distribution does not change at all.
