# Chapter 67: Beyond Softmax Attention: Linear Attention, RWKV and Gated DeltaNet

## ELI5 (the one-minute version)

Imagine you are a student taking notes during a very long lecture. There are two ways to do it.

**Way one: the wall of sticky notes.** Every sentence the teacher says goes on its own sticky note, and all notes stay on the wall forever. Whenever you need to answer a question, you walk along the wall and look at every note, decide which ones matter, and combine them. Your answers are excellent, but the wall grows with every minute and the walk gets longer and longer. After a three-hour lecture you need a whole building.

**Way two: one small whiteboard.** You only have a whiteboard of a fixed size. Each time the teacher says something, you write it onto the board in a clever compressed way, adding it on top of what is there. When a question comes, you look at the board once. It never grows, and answering takes the same time in minute 1 and in hour 3. The danger: after enough writing, the board is a mess of overlapping scribbles.

The three papers in this chapter are three ways of keeping the whiteboard tidy. **Linear attention** shows the whiteboard trick is mathematically the same as attention, if you change the scoring rule a little. **RWKV** lets old ink fade at a rate the model learns for every column of the board. **Gated DeltaNet** adds two skills: before writing, it reads what the board already says for this topic and erases exactly that (the "delta rule"), and it has a lever that can wipe the board quickly when the subject changes (the "gate").

**What problem did the authors have?** Softmax attention costs time that grows with the square of the sequence length and a memory (the KV cache) that grows with every token. They wanted something with a fixed-size memory, like a recurrent network, that still trains in parallel like a transformer, and that does not forget or mangle the facts it needs.

## Where the analogy breaks

The whiteboard picture is right about the fixed size and about "adding on top". It hides one important thing: the board is not a set of separate spots for separate facts. It is a matrix of numbers in which every fact is spread over the whole board as an overlay, and a fact is read back by a "key" that works like a combination lock. Facts with unrelated keys hardly disturb each other; facts with similar keys blur together. How many facts fit is limited by the dimension of the keys, not by how large the room is. Second, "erasing" is not rubbing out a place on the board; it is subtracting the old overlay for one key direction. Third, in real models there are many boards (one per head, per layer) running side by side.

## What you need first

- **Chapter 29 (transformers and attention).** Queries, keys, values, softmax weights, the causal mask. Linear attention is a change to exactly one formula there.
- **Chapter 52 (MLA and the KV cache).** Why softmax attention must store keys and values of all earlier tokens, and what that costs in memory. This chapter removes the growth instead of compressing it.
- **Chapter 54 (FlashAttention).** An exact but still quadratic-compute way to run softmax attention. Here the compute itself becomes linear, but with a different function.
- **Chapter 55 (Mamba).** The other fixed-size-state family: a state-space recurrence with input-dependent gates. Section "Comparison with Mamba" below connects the two.
- **Chapter 19 (linear algebra essentials).** Matrix multiplication is associative, and an outer product $uv^\top$ builds a matrix from two vectors. Both facts carry the whole chapter.
- **Chapter 25 (statistics in neural networks).** Mean squared error and gradient descent steps; the delta rule is one such step.

## The backstory

A transformer layer (Chapter 29) lets token $i$ look at all tokens $j\le i$, which costs $O(N^2)$ time for a sequence of $N$ tokens, and generating one more token needs the keys and values of everything before it [1]. Linear attention began with a simple observation in "Transformers are RNNs" (arXiv 2006.16236, Katharopoulos et al., 2020 [2]): softmax attention is just one choice of a "similarity function" between a query and a key. If you choose a similarity that can be written as a product of a function of the query and a function of the key, the sum over earlier tokens can be collected once into a running total instead of recomputed for every new query. The causal version becomes a recurrent neural network with a fixed-size state. The paper reports that such a model is competitive on its tasks while generating much faster, for example "more than 300 times" faster on MNIST image generation (their Table 1: 142.8 against 0.45 images per second) [2].

The catch, as the later paper (arXiv 2412.06464) puts it: "vanilla linear attention underperforms Transformers in language modeling by a large margin", and fixed-size memory has a hard limit: when more key-value pairs arrive than the key dimension, "memory collisions" become inevitable, hindering exact retrieval [3].

RWKV (arXiv 2305.13048, 2023) took a different route to a similar goal. Inspired by the Attention Free Transformer (AFT) [4], it replaced the pairwise attention matrix with a learned per-channel decay and showed that a model built this way can be scaled to 14 billion parameters and trained on 330 billion tokens, with performance reported as comparable to similarly sized transformers on the paper's evaluations [5].

Gated Delta Networks (arXiv 2412.06464, Dec 2024, MIT CSAIL and NVIDIA) combine two repairs that had been developed separately: the **gate** that Mamba2 uses to forget quickly, and the **delta rule** of DeltaNet that corrects a stored association instead of piling a new one on top [3, 6, 7].

## The core idea in plain words

```
SOFTMAX ATTENTION
 keep every (key, value) pair
 t=1: k1v1   t=2: k1v1 k2v2   ... grows
 answer = weighted average of ALL values

LINEAR ATTENTION
 keep ONE table S of size D x M
 t=1: S = phi(k1) v1^T
 t=2: S = S + phi(k2) v2^T  (fixed size)
 answer = phi(q)^T S

REPAIRS TO THE PLAIN SUM
 RWKV   : old terms fade by e^(-w) per
          step, bonus u for the newest
 Mamba2 : S = alpha S + v k^T
 Delta  : S = S - beta (S k) k^T
                + beta v k^T
 Gated  : S = alpha (S - beta (S k) k^T)
                + beta v k^T
```

{{diagram:67_attention_vs_state|Softmax attention keeps a growing KV cache; linear attention keeps a fixed-size state matrix. Tap a block to see shapes, formulas and costs.}}

## Walking through the diagram, layer by layer

1. **New token.** At inference time one token arrives per step. Training sees all tokens at once, but the memory question is the same.
2. **Projections.** The token vector is multiplied by three learned matrices to get a query $q_t$, a key $k_t$ and a value $v_t$. Linear attention also passes $q$ and $k$ through a positive feature map $\phi$.
3. **Append to the cache (softmax path).** The new key and value become a new row at the bottom of the cache.
4. **KV cache.** A table with $t$ rows. Nothing is ever dropped, because any future query might need any row.
5. **Softmax read-out.** The query is scored against all $t$ keys, the scores become weights, and the output is the weighted average of all $t$ values. Cost for this token: proportional to $t$.
6. **State update (linear path).** The outer product $\phi(k_t)v_t^\top$ (a $D\times M$ table) is added to the running state, and $\phi(k_t)$ is added to a running normaliser.
7. **State.** One table $S$ plus one vector $z$, with the same size whether 10 or 10 million tokens have passed.
8. **Linear read-out.** One vector-matrix product $\phi(q_t)^\top S$ divided by $\phi(q_t)^\top z$. Cost independent of $t$.
9. **Output.** Both paths hand back one vector of the same shape, so the rest of the network is unchanged.
10. **Memory price (softmax).** $2td$ numbers per layer and growing.
11. **Memory price (linear).** $DM+D$ numbers per head, constant.

**How the pieces fit together.** One generated token: project it, append it to the cache and sweep over the whole cache, or add it to the state and read the state once. The whole sequence of Chapter 29's formula and the recurrence below give the same output; that equality is the content of the first paper.

## The math, simplified

### Softmax attention as one choice of similarity

Paper notation (Section 3.1 of 2006.16236 [2]). With $x\in\mathbb R^{N\times F}$ a sequence of $N$ feature vectors and learned $W_Q\in\mathbb R^{F\times D}$, $W_K\in\mathbb R^{F\times D}$, $W_V\in\mathbb R^{F\times M}$:

$$\begin{aligned}
Q&=xW_Q,\quad K=xW_K,\quad V=xW_V,\\
V'&=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt D}\Big)V,
\end{aligned}$$

and, written row by row for any similarity function $\mathrm{sim}$,

$$V'_i=\frac{\sum_{j=1}^{N}\mathrm{sim}(Q_i,K_j)\,V_j}{\sum_{j=1}^{N}\mathrm{sim}(Q_i,K_j)}.$$

Softmax is the special case $\mathrm{sim}(q,k)=\exp(q^\top k/\sqrt D)$.

**Reading it like a sentence:**

- Row $i$ of the output is a weighted average of all value rows; the weight of row $j$ is how similar query $i$ is to key $j$.
- The only requirement for this to be a legitimate attention (paper) is that the similarity is non-negative.
- Replace $\exp$ with another non-negative function and you get a different attention mechanism.
- Shape check: $Q,K:(N,D)$, $V:(N,M)$, output $(N,M)$.

**In numbers.** Take one query $q=(1,1)$ and two keys $k_1=(1,0)$, $k_2=(0,1)$ with $D=2$ and values $v_1=(1,0)$, $v_2=(0,1)$. Softmax similarities: $e^{1/\sqrt2}=2.028$ for each (both dot products are 1), weights $(0.5,0.5)$, output $(0.5,0.5)$. The formula would work unchanged with any other non-negative similarity in place of the exponential; only the weights would differ.

### The kernel trick: replace exp by a product of features

Suppose $\mathrm{sim}(q,k)=\phi(q)^\top\phi(k)$ for a feature map $\phi$ with non-negative values (a "kernel"). Then (paper's equations 4 to 6)

$$V'_i=\frac{\phi(Q_i)^\top\sum_{j=1}^{N}\phi(K_j)V_j^\top}{\phi(Q_i)^\top\sum_{j=1}^{N}\phi(K_j)},\qquad
\big(\phi(Q)\phi(K)^\top\big)V=\phi(Q)\big(\phi(K)^\top V\big).$$

**Reading it like a sentence:**

- Because $\phi(Q_i)$ does not depend on $j$, it can be pulled out of the sum over $j$. What remains, $\sum_j\phi(K_j)V_j^\top$, is the same for every query and is computed once.
- That sum is a $D\times M$ matrix, the "whiteboard". The second formula says: multiply from the right ($\phi(K)^\top V$ first) and never form the $N\times N$ matrix.
- The paper states the cost of softmax attention as $O(N^2\max(D,M))$ and that of the linearised version with the feature map below as $O(NDM)$ [2].
- If $\phi$ could output negative numbers, denominators could be zero or negative: hence "non-negative".
- The exponential kernel has an infinite-dimensional feature map, so exact softmax cannot be linearised this way (the paper says this explicitly [2]); linear attention is a different attention function, not an approximation trick for softmax.

**In numbers.** Take $N=65{,}536$ tokens and $D=M=64$ (illustrative sizes of ours). Softmax: about $N^2D=2.75\times10^{11}$ multiply-adds; linear: $ND^2=2.7\times10^{8}$; the ratio is $N/D=1024$. For $N=1024$ the ratio is only 16: the trick pays off for long sequences. For $D=128$ at the same length the ratio is 512. In plain words: linear attention replaces "compare every pair" by "update one small table", and the saving grows with the length.

### The feature map the paper uses

$$\phi(x)=\mathrm{elu}(x)+1 .$$

**Reading it like a sentence:**

- $\mathrm{elu}(x)=x$ for $x>0$ and $e^x-1$ for $x\le0$, so $\phi(x)=x+1$ for $x>0$ and $e^x$ for $x\le0$: always strictly positive.
- The paper prefers it to ReLU "to avoid setting the gradients to 0 when $x$ is negative" [2].
- It is applied element by element to the query and key vectors.

**In numbers.** $\phi(0)=1$, $\phi(1)=2$, $\phi(-1)=e^{-1}=0.368$, $\phi(-3)=0.050$. So a query entry of $-3$ still contributes a little weight; with ReLU it would contribute nothing and get no gradient.

### The causal form is a recurrent network

For language modelling, token $i$ may only look at $j\le i$. Define (equations 10, 11 and 16 to 20 of [2])

$$\begin{aligned}
S_i&=\sum_{j=1}^{i}\phi(K_j)V_j^\top,\qquad Z_i=\sum_{j=1}^{i}\phi(K_j),\\
S_i&=S_{i-1}+\phi(K_i)V_i^\top,\qquad Z_i=Z_{i-1}+\phi(K_i),\qquad S_0=0,\ Z_0=0,\\
V'_i&=\frac{\phi(Q_i)^\top S_i}{\phi(Q_i)^\top Z_i}.
\end{aligned}$$

**Reading it like a sentence:**

- $S_i$ is the whiteboard after $i$ tokens: the sum of one outer product per token. $Z_i$ is the matching sum of key features, used to normalise.
- The update adds one outer product per token, so memory is constant and time per token is constant (about $DM$ operations).
- The output of token $i$ reads the board with the query and divides by the total weight, so weights still sum to one.
- Remove the denominator ($Z$) and outputs would grow with the sequence length. (The newer Gated DeltaNet paper drops the normaliser and the activations in its "plain" version and relies on other devices for stability.)
- Shape check: $S:(D,M)$, $Z:(D)$, $\phi(Q_i):(D)$, output $(M)$.

**In numbers (by hand).** $D=M=2$, three tokens, $\phi=\mathrm{elu}+1$. Keys $(0,1),(1,0),(0.5,-1)$ give $\phi(k)=(1,2),(2,1),(1.5,0.368)$. Values $(1,0),(0,1),(2,2)$. Queries $(1,0),(0,1),(1,1)$ give $\phi(q)=(2,1),(1,2),(2,2)$.

- Step 1: $S_1=\binom{1}{2}(1,0)=\begin{pmatrix}1&0\\2&0\end{pmatrix}$, $Z_1=(1,2)$. Numerator $\phi(q_1)^\top S_1=(2\cdot1+1\cdot2,\ 0)=(4,0)$; denominator $2\cdot1+1\cdot2=4$; output $(1,0)$.
- Step 2: add $\binom{2}{1}(0,1)=\begin{pmatrix}0&2\\0&1\end{pmatrix}$: $S_2=\begin{pmatrix}1&2\\2&1\end{pmatrix}$, $Z_2=(3,3)$. Numerator $(1\cdot1+2\cdot2,\ 1\cdot2+2\cdot1)=(5,4)$, denominator $1\cdot3+2\cdot3=9$; output $(0.556,0.444)$.
- Step 3: add $\binom{1.5}{0.368}(2,2)=\begin{pmatrix}3&3\\0.736&0.736\end{pmatrix}$: $S_3=\begin{pmatrix}4&5\\2.736&1.736\end{pmatrix}$, $Z_3=(4.5,3.368)$. Numerator $(2\cdot4+2\cdot2.736,\ 2\cdot5+2\cdot1.736)=(13.47,13.47)$, denominator $2\cdot4.5+2\cdot3.368=15.74$; output $(0.856,0.856)$.

The quadratic form gives the same: for token 3 the weights are $\phi(q_3)\cdot\phi(k_j)=6,\,6,\,3.736$ (sum 15.736), and $(6\,(1,0)+6\,(0,1)+3.736\,(2,2))/15.736=(0.856,0.856)$. In plain words: the recurrence keeps the same running totals that the quadratic sum would recompute from scratch. The script checks parallel and recurrent forms on a random example of 12 tokens: maximal difference $2\times10^{-16}$.

### Real-world memory arithmetic

Per token, a softmax-attention layer stores a key and a value of width $d$: $2d$ numbers, and a model with $L$ layers stores $2dL$.

**In numbers (real scale; the dimensions are RWKV's 7B configuration from its Table 2 [5], 32 layers and width 4096, the arithmetic is ours).** A transformer of these dimensions caches $2\cdot4096\cdot32=262{,}144$ numbers per token. For one sequence in 16-bit that is $0.54$ GB at 1024 tokens, $4.3$ GB at 8192 tokens and $68.7$ GB at 131,072 tokens. RWKV's own state for this size is, per its Appendix D, five vectors of $D$ numbers per layer [5]: $5\cdot4096\cdot32=655{,}360$ numbers, $1.3$ MB, whatever the length. At 8192 tokens the cache is about $3300$ times the RWKV state.

A matrix-state linear-attention layer has a larger state: with 32 heads of $128\times128$ in 32 layers the script counts $16.8$ million numbers, $33.6$ MB in 16-bit. That is more than the KV cache for the first 64 tokens (since the state per head is $d_h^2$ against $2d_h$ per token), and at 131,072 tokens the cache is 2048 times larger than the state. In plain words: a fixed memory loses against a growing one at the start and wins by orders of magnitude at long length; whether it remembers well enough is a quality question, taken up below.

### RWKV: time-mixing with a learned decay

RWKV (paper 2305.13048 [5]) keeps the recurrent idea but changes the algebra of the memory. Its time-mixing block uses four ingredients, named by the paper $R$ (receptance), $W$ (a trainable positional decay), $K$ and $V$. Notation as in the paper, per channel and with $\odot$ meaning elementwise product:

$$\begin{aligned}
r_t&=W_r\cdot\big(\mu_r\odot x_t+(1-\mu_r)\odot x_{t-1}\big),\\
k_t&=W_k\cdot\big(\mu_k\odot x_t+(1-\mu_k)\odot x_{t-1}\big),\\
v_t&=W_v\cdot\big(\mu_v\odot x_t+(1-\mu_v)\odot x_{t-1}\big).
\end{aligned}$$

**Reading it like a sentence:**

- "Token shift": each of $r,k,v$ is computed from a per-channel mix of the current input $x_t$ and the previous input $x_{t-1}$. The mixing weights $\mu\in[0,1]$ are learned.
- With $\mu=1$ a channel looks only at the current token; with $\mu=0$ only at the previous one. This gives every layer a one-token look back for free.
- The paper implements the shift as a one-step offset in time.

**In numbers.** Take $x_{t-1}=(2,0)$, $x_t=(0,4)$ and $\mu=(0.75,0.25)$: the mixed input is $(0.75\cdot0+0.25\cdot2,\ 0.25\cdot4+0.75\cdot0)=(0.5,\ 1)$. The first channel mostly looks at the new token (but the new token's value there is 0), the second mostly at the old one.

Then the heart of the model, the WKV operator (equation 16 of [5]), per channel:

$$wkv_t=\frac{\sum_{i=1}^{t-1}e^{-(t-1-i)w+k_i}\,v_i\;+\;e^{u+k_t}\,v_t}{\sum_{i=1}^{t-1}e^{-(t-1-i)w+k_i}\;+\;e^{u+k_t}},\qquad w\ge0 .$$

**Reading it like a sentence:**

- It is again a weighted average of values, like attention: $e^{k_i}$ says how much token $i$ wants to be remembered.
- The factor $e^{-(t-1-i)w}$ is a decay with distance: each extra step into the past multiplies the weight by $e^{-w}$, so older tokens count less. The decay rate $w$ is a learned non-negative number per channel; the paper requires $w\ge0$ so that weights shrink backwards in time.
- The current token gets a special weight $e^{u+k_t}$ with its own learned bonus $u$, so the model can treat "now" differently from "the past" (the paper says this is to avoid degrading $W$).
- There is no query inside this average and no pairwise matrix: all channels are independent of each other. The query's job is taken over by the **receptance** $r_t$, which gates the result.

**In numbers.** One channel, $k=0$ at all three steps (so every token wants equal attention), values $v=(1,2,4)$, $w=\ln2$ (each step back halves the weight), $u=0$:
- $t=1$: only the current token, $wkv_1=1$.
- $t=2$: previous token has weight $e^0=1$, current $e^0=1$: $(1\cdot1+1\cdot2)/(1+1)=1.5$.
- $t=3$: token 2 has weight $1$, token 1 has weight $e^{-w}=0.5$, current $1$: $(0.5\cdot1+1\cdot2+1\cdot4)/(0.5+1+1)=6.5/2.5=2.6$.
With a bonus $u=1$ for the current token (weight $e\approx2.718$): $(0.5+2+2.718\cdot4)/(0.5+1+2.718)=13.37/4.218=3.17$. In plain words: the average leans toward recent values, more so when the model asks for it.

The output gate and the channel-mixing block (the paper's equations 17 and 18) are

$$\begin{aligned}
o_t&=W_o\cdot\big(\sigma(r_t)\odot wkv_t\big),\\
o'_t&=\sigma(r'_t)\odot\Big(W'_v\cdot\max(k'_t,0)^2\Big).
\end{aligned}$$

**Reading it like a sentence:**

- $\sigma(r_t)\in(0,1)$ is a gate per channel: how much of the retrieved average to let through. This replaces the explicit query.
- The channel-mixing block is a feed-forward network with a squared-ReLU nonlinearity ($\max(k,0)^2$) and the same kind of sigmoid gate on its output. It plays the role of the MLP of a transformer.
- Remove the gate and every channel's average is passed on regardless of whether the current token cares.

**In numbers.** A receptance of $r=0$ gives $\sigma(0)=0.5$, so half of the average passes; $r=3$ gives $\sigma=0.953$; $r=-3$ gives $0.047$. A key activation $k'=2$ in the channel-mixing block becomes $2^2=4$, and a negative $k'=-1$ becomes exactly 0.

### RWKV as an RNN and what it remembers

Appendix D of [5] gives the recurrent form: with $a_0=b_0=0$,

$$\begin{aligned}
wkv_t&=\frac{a_{t-1}+e^{u+k_t}v_t}{b_{t-1}+e^{u+k_t}},\\
a_t&=e^{-w}a_{t-1}+e^{k_t}v_t,\\
b_t&=e^{-w}b_{t-1}+e^{k_t}.
\end{aligned}$$

**Reading it like a sentence:**

- $a_t$ is the running numerator (a decayed, key-weighted sum of past values) and $b_t$ the running denominator. They are the entire memory of the time-mixing block.
- Each step multiplies both by $e^{-w}$ (fade) and adds the new token's contribution.
- The current token enters the output with the bonus $u$ but enters the memory without it.
- This is the same structure as the recurrence $S_t=S_{t-1}+\phi(k_t)v_t^\top$, with two changes: a fade factor, and the interaction between key and value is elementwise per channel (no outer product), so the "board" is just two vectors.
- For numerical safety the official implementation tracks a shared exponent $p_t$ (equations 23 to 28 of [5]) so that $e^{k_t}$ never overflows.

**In numbers (toy, continuing above).** $a_1=1\cdot1=1$, $b_1=1$. $a_2=0.5\cdot1+1\cdot2=2.5$, $b_2=0.5\cdot1+1=1.5$. Then $wkv_3=(2.5+1\cdot4)/(1.5+1)=2.6$, the same as the closed form. The script compares closed form, recurrence and the overflow-safe version: all agree to $10^{-16}$, and with the keys multiplied by 400 the plain recurrence overflows while the safe version stays finite. **Real scale:** the paper counts the state per layer as five vectors of $D$ numbers (the last inputs of the time-mix and channel-mix blocks, $a'_t$, $b'_t$ and $p_t$), $5DL$ in total. For the 7B model ($D=4096$, $L=32$) that is $655{,}360$ numbers, about 1.3 MB in 16-bit; the paper also says that with infinite precision $p_t$ could be dropped, giving $4DL$.

**Parameter count, verified.** The paper gives $\#\text{params}=2VD+13D^2L+D(11L+4)$ with vocabulary $V=50277$ [5]. For the 169M model ($D=768$, $L=12$): $2\cdot50277\cdot768+13\cdot768^2\cdot12+768\cdot136=77.2\text{M}+92.0\text{M}+0.1\text{M}=169.3$ M, matching its Table 2. For the 7B model ($D=4096$, $L=32$) we get $7.393\times10^9$, also matching. One inconsistency we found: the text says forward FLOP per token is $2(2VD+13D^2L)$, but the table values are reproduced by $2(VD+13D^2L)$ (for 7B: $1.437\times10^{10}$ in the table, $1.478\times10^{10}$ by the text formula). We treat the table as the intended number.

### The Mamba-style decay and the comparison with Mamba (Chapter 55)

The Gated DeltaNet paper [3] writes the "decayed linear attention" that includes Mamba2 [6] as

$$S_t=\alpha_tS_{t-1}+v_tk_t^\top,\qquad o_t=S_tq_t,\qquad \alpha_t\in(0,1),$$

with $S_t\in\mathbb R^{d_v\times d_k}$, and (their Section 2.1) the equivalent parallel form $\mathbf O=\big((\mathbf Q\mathbf K^\top)\odot\Gamma\big)\mathbf V$ with $\Gamma_{ij}=\gamma_i/\gamma_j$ for $i\ge j$ and $\gamma_j=\prod_{i\le j}\alpha_i$.

**Reading it like a sentence:**

- Same board as linear attention (without normaliser), but every step first multiplies it by a number $\alpha_t$ below 1 that depends on the token: a fade that the model can speed up or slow down.
- The parallel form multiplies the pairwise scores by the accumulated fade between the two positions: token $j$'s contribution to token $i$ has been shrunk by $\gamma_i/\gamma_j$.
- If $\alpha_t$ does not depend on the token you get fixed-decay models (RetNet-style, as the paper mentions).
- The paper says that this recurrence is Mamba2 "up to specific parameterization".

**In numbers.** $\alpha=(0.9,0.8,0.5)$ gives $\gamma=(0.9,0.72,0.36)$. The weight of token 1's contribution at position 3 is $\gamma_3/\gamma_1=0.36/0.9=0.4=0.8\cdot0.5$: the product of the fades it lived through. The script verifies recurrent against parallel on a random 10-token example (difference $10^{-15}$).

**Relation to Chapter 55.** Chapter 55's Mamba [8] is a selective state-space model: for each channel a state $h_t\in\mathbb R^N$ updated by a discretised recurrence $h_t=\bar A_th_{t-1}+\bar B_tx_t$ where the step size $\Delta_t$, $B_t$, $C_t$ depend on the token, so the fade $\bar A_t=e^{\Delta_tA}$ is input-dependent. Three similarities: a fixed-size state, token-dependent forgetting, linear-time training by a parallel scan. Three differences as we read the papers: Mamba (Chapter 55) keeps a small vector state $N$ per channel, where linear attention and the delta rules keep a $d_v\times d_k$ matrix per head, so the state is shaped differently; the Gated DeltaNet paper builds on Mamba2's matrix form rather than on Mamba's; and the delta rule adds a read-before-write step that neither Mamba nor RWKV has. We do not claim a quality ranking beyond what the Gated DeltaNet paper reports (below).

### The delta rule

DeltaNet [7] (the version the Gated DeltaNet paper builds on) replaces blind addition by a correction. In the paper's notation, with $k_t$ of unit length (L2-normalised) and writing strength $\beta_t\in(0,1)$:

$$\begin{aligned}
S_t&=S_{t-1}-\underbrace{(S_{t-1}k_t)}_{v^{\text{old}}_t}k_t^\top+\underbrace{\big(\beta_tv_t+(1-\beta_t)S_{t-1}k_t\big)}_{v^{\text{new}}_t}k_t^\top\\
&=S_{t-1}\big(I-\beta_tk_tk_t^\top\big)+\beta_tv_tk_t^\top .
\end{aligned}$$

**Reading it like a sentence:**

- $S_{t-1}k_t$ asks the memory: what do you currently store under this key?
- First erase that old association, then write a blend of the new value and the old one; $\beta_t$ says how far to move toward the new value.
- $\beta=1$: full replacement. $\beta=0$: nothing happens. In between: a partial update.
- Remove the erase step and you are back to plain linear attention, where a second write under the same key adds to the first.
- Shape check: $S:(d_v,d_k)$, $k:(d_k)$, $v:(d_v)$.

**In numbers.** Keys are unit vectors in 4 dimensions. Store $k_1=(1,0,0,0)\mapsto v=(1,0)$. Now the same key arrives with a new value $(0,1)$. Plain linear attention: $Sk_1=(1,0)+(0,1)=(1,1)$, a blend in which the old value is never removed. Delta rule with $\beta=1$: $Sk_1=(0,1)$, a clean overwrite. With $\beta=0.5$: $(0.5,0.5)$, halfway. With $\beta=0$: $(1,0)$, unchanged. A second memory stored under the perpendicular key $k_2=(0,1,0,0)\mapsto(5,5)$ stays exactly $(5,5)$ after overwriting $k_1$. In plain words: the delta rule changes only what the key points to.

The same update is one gradient-descent step. With the loss $\mathcal L(S)=\tfrac12\|Sk_t-v_t\|^2$, the gradient is $(Sk_t-v_t)k_t^\top$, so

$$S_t=S_{t-1}-\beta_t\,(S_{t-1}k_t-v_t)\,k_t^\top=S_{t-1}\big(I-\beta_tk_tk_t^\top\big)+\beta_tv_tk_t^\top .$$

**Reading it like a sentence:**

- The state is treated as the weights of a tiny linear model that is trained while the sequence is read ("fast weights", "test-time regression" in the paper).
- $\beta_t$ is the learning rate; the error $S k_t-v_t$ is how wrong the memory is about this key right now.
- Remove the error term (use $v_tk_t^\top$ alone) and you recover the plain sum, which never learns from its own mistakes.

**In numbers.** $S=\begin{pmatrix}1&0&0&0\\0&0&0&0\end{pmatrix}$, $k=(1,0,0,0)$, $v=(0,1)$, $\beta=0.5$: error $Sk-v=(1,-1)$; update $S-0.5\cdot(1,-1)^\top k^\top$ gives first column $(1-0.5,\ 0+0.5)=(0.5,0.5)$. The script checks that this and the erase-and-write form agree to $10^{-16}$.

### The gated delta rule

The proposal of paper 2412.06464 [3] (its equation 10) is

$$S_t=S_{t-1}\Big(\alpha_t\big(I-\beta_tk_tk_t^\top\big)\Big)+\beta_tv_tk_t^\top,\qquad \alpha_t,\beta_t\in(0,1),\qquad o_t=S_tq_t .$$

**Reading it like a sentence:**

- Take the delta-rule step (erase, then write), but first shrink the old table by $\alpha_t$; the new write $\beta_tv_tk_t^\top$ is not shrunk.
- $\alpha_t\to1$: no global fading, you are back to the pure delta rule. $\alpha_t\to0$: the whole table is cleared in one step (the paper [3]: "promptly clear memory by setting $\alpha_t\to0$").
- $\beta_t\to0$ with $\alpha_t<1$: pure decay, as in Mamba2. So the rule contains all of the previous ones as special cases.
- Why both? The gate cannot decide what to forget (it fades everything equally); the delta rule overwrites one key at a time but cannot clear an outdated context quickly. The paper's case study: Mamba2 degrades beyond 2K tokens on a retrieval test because it fades history too quickly, DeltaNet suffers when memory is crowded because it lacks quick clearing, and the combination does better on harder variants.
- Shape check: $S:(d_v,d_k)$, update cost per token: about $3d_vd_k$ multiply-adds, independent of the length.

**In numbers.** $\alpha=0$, $\beta=1$, $k=(1,0,0,0)$, $v=(0,1)$: the old table is multiplied by zero, then $vk^\top$ is added: $S=\begin{pmatrix}0&0&0&0\\1&0&0&0\end{pmatrix}$, so $Sk=(0,1)$ and everything stored under other keys has vanished (the unrelated key $k_2$ now reads $(0,0)$). With a Mamba2-style decay $\alpha=0.5$ and no erase step, the memories under $k_1$ and $k_2$ shrink to $(0.5,0)$ and $(2.5,2.5)$: everything fades together. In plain words: the gate is a broom, the delta rule is an eraser, and the model gets both. **Real scale:** one head with $d_k=d_v=128$ holds $16{,}384$ numbers whatever the context, and a token's update costs $3\cdot128\cdot128=49{,}152$ multiply-adds.

### Why fixed memory is limited: collisions in numbers

Store $n$ pairs by plain addition, with random unit keys in $d_k$ dimensions. Reading key $j$ returns $S k_j=v_j+\sum_{i\ne j}v_i\,(k_i\!\cdot\!k_j)$. The second term is cross-talk: each $k_i\cdot k_j$ is about $\pm1/\sqrt{d_k}$, so $n-1$ such terms add up to a relative error of about $\sqrt{(n-1)/d_k}$.

**In numbers.** With $d_k=16$: $n=4$ gives $\sqrt{3/16}=0.43$ (script, averaged over 200 runs: $0.417$); $n=16$ gives $0.97$ (script $0.981$); $n=64$ gives $1.98$ (script $1.985$). The delta rule with $\beta=1$ stores the latest pair exactly (error 0 in the script) but earlier pairs still degrade: relative error $0.29$ at $n=4$, $0.69$ at $n=16$, $1.24$ at $n=64$ for a random earlier pair. In plain words: a $d_k$-dimensional key space can only hold on the order of $d_k$ separate facts without interference, whatever you do; the delta rule makes better use of it but does not remove the limit. This is why the paper also builds hybrids with sliding-window attention.

### The Gated DeltaNet layer and the hybrids

{{diagram:67_delta_rule_update|One step of the gated delta rule: read what the memory stores under the key, erase it, fade the table, write the new value.}}

**Walking through the delta-rule diagram, layer by layer.**

1. **Per-token inputs.** From the token, linear projections (with a short convolution and SiLU for $q,k,v$) give $q_t,k_t,v_t$, with $q$ and $k$ L2-normalised for training stability; $\alpha_t$ and $\beta_t$ come from plain linear projections (the paper adds that $\alpha$ follows Mamba2's parameterisation).
2. **Old state $S_{t-1}$.** The memory table from the previous step.
3. **Read the old value.** $v^{\text{old}}=S_{t-1}k_t$.
4. **Erase.** Subtract $\beta_tv^{\text{old}}k_t^\top$: remove what this key currently points to.
5. **Decay gate.** Multiply the whole table by $\alpha_t$.
6. **Write.** Add $\beta_tv_tk_t^\top$.
7. **New state $S_t$.** Same size as before.
8. **Query.** $q_t$, unit length, is the question.
9. **Read-out.** $o_t=S_tq_t$, then normalisation, an output gate and a linear layer.

**How the pieces fit together.** The whole layer is: look up, erase, fade, write, answer. It replaces the attention sublayer of a Llama-style block, which keeps its SwiGLU MLP layers (Section 3.4 of [3]). Two hybrid designs in the paper stack it with sliding-window attention (Gated DeltaNet-H1) or with Mamba2 and sliding-window attention (H2); the paper trains with sliding windows of 2K tokens for the hybrids.

**Training in parallel (not derived here).** Running the recurrence token by token would not use GPUs well. The paper extends the chunkwise algorithm for DeltaNet [7], which processes a chunk of $C$ tokens with matrix multiplications by writing the product of the $I-\beta kk^\top$ matrices in the compact "WY" form and solving a triangular system (their $T=\big[I+\mathrm{strictLower}(\mathrm{diag}(\beta)KK^\top)\big]^{-1}\mathrm{diag}(\beta)$, then $W=TK$, $U=TV$), and then adds the gating factors $\gamma$. Our script verifies the ungated chunkwise identity $S_{[t+1]}=S_{[t]}+(U-WS_{[t]}^\top)^\top K$ and $O=QS^\top+(QK^\top\odot M)(U-WS^\top)$ on a 6-token chunk (differences $10^{-16}$); we did not re-implement the gated version of the paper's appendix A.

## Derive it step by step

### Derivation 1: from the causal sum to the recurrence

We start from the causal linearised attention of [2] (their equation 9):

$$V'_i=\frac{\phi(Q_i)^\top\sum_{j=1}^{i}\phi(K_j)V_j^\top}{\phi(Q_i)^\top\sum_{j=1}^{i}\phi(K_j)} .$$

1. Define $S_i=\sum_{j=1}^{i}\phi(K_j)V_j^\top$ (a $D\times M$ matrix) and $Z_i=\sum_{j=1}^{i}\phi(K_j)$ (a vector of length $D$).
2. Then $V'_i=\phi(Q_i)^\top S_i/(\phi(Q_i)^\top Z_i)$: the output depends on the past only through $S_i$ and $Z_i$.
3. Split off the last term of each sum: $S_i=\sum_{j=1}^{i-1}\phi(K_j)V_j^\top+\phi(K_i)V_i^\top=S_{i-1}+\phi(K_i)V_i^\top$. Likewise $Z_i=Z_{i-1}+\phi(K_i)$.
4. The start is the empty sum: $S_0=0$, $Z_0=0$.
5. So each step needs only the previous $S,Z$ and the new key and value: constant time and constant memory per token. That is the recurrence of the paper's equations 16 to 20 (it is an RNN with hidden state $(S,Z)$).
6. **Parallel version for training.** Stack $\phi(Q)\phi(K)^\top$ into an $N\times N$ matrix, zero everything above the diagonal (causal mask $M$) and compute $(\phi(Q)\phi(K)^\top\odot M)V$ divided by the row sums. Entry $(i,j)$ is $\phi(Q_i)^\top\phi(K_j)$ for $j\le i$, so row $i$ of the product is $\sum_{j\le i}\phi(Q_i)^\top\phi(K_j)V_j$, exactly the numerator above: same output, computed for all rows at once (quadratic cost, but fully parallel).

**In numbers.** Step 3 in the toy example: $S_3=S_2+\phi(k_3)v_3^\top$ with $S_2=\begin{pmatrix}1&2\\2&1\end{pmatrix}$ and $\phi(k_3)v_3^\top=\begin{pmatrix}3&3\\0.736&0.736\end{pmatrix}$ gives $\begin{pmatrix}4&5\\2.736&1.736\end{pmatrix}$, which is also the direct sum of three outer products. The script's 12-token random test confirms parallel and recurrent forms agree to $2.2\times10^{-16}$.

### Derivation 2: the WKV closed form obeys the two-number recurrence

Claim: $a_t:=\sum_{i=1}^{t}e^{-(t-i)w+k_i}v_i$ satisfies $a_t=e^{-w}a_{t-1}+e^{k_t}v_t$.

1. Write the sum, splitting off the last term: $a_t=\sum_{i=1}^{t-1}e^{-(t-i)w+k_i}v_i+e^{-0\cdot w+k_t}v_t$.
2. In the remaining sum rewrite $-(t-i)w=-w-(t-1-i)w$, so $e^{-(t-i)w}=e^{-w}\,e^{-(t-1-i)w}$.
3. Pull $e^{-w}$ out: $\sum_{i=1}^{t-1}e^{-(t-i)w+k_i}v_i=e^{-w}\sum_{i=1}^{t-1}e^{-(t-1-i)w+k_i}v_i=e^{-w}a_{t-1}$.
4. The last term is $e^{k_t}v_t$. Together $a_t=e^{-w}a_{t-1}+e^{k_t}v_t$. The same steps with $v_i$ replaced by 1 give $b_t=e^{-w}b_{t-1}+e^{k_t}$.
5. Equation 16 of the paper has previous tokens at weight $e^{-(t-1-i)w+k_i}$, which is exactly $a_{t-1}$'s summand; so $wkv_t=\dfrac{a_{t-1}+e^{u+k_t}v_t}{b_{t-1}+e^{u+k_t}}$, the paper's equation 20.

**In numbers.** With $k=0$, $v=(1,2,4)$, $w=\ln2$: $a_2=e^{-w}a_1+v_2=0.5\cdot1+2=2.5$; the sum form gives $e^{-(2-1)w}\cdot1+e^{0}\cdot2=0.5+2=2.5$. Same number.

### Derivation 3: why the delta rule overwrites one key and leaves the others alone

Let $k$ have unit length and let $S'=S(I-\beta kk^\top)+\beta vk^\top$.

1. Read with the same key: $S'k=Sk-\beta S k(k^\top k)+\beta v(k^\top k)$. Since $k^\top k=1$: $S'k=Sk-\beta Sk+\beta v=(1-\beta)Sk+\beta v$.
2. So the stored value under $k$ moves a fraction $\beta$ of the way from the old value to $v$. At $\beta=1$ it becomes $v$ exactly.
3. Read with a key $k'$ perpendicular to $k$ ($k^\top k'=0$): $S'k'=Sk'-\beta Sk(k^\top k')+\beta v(k^\top k')=Sk'$. Nothing changed.
4. For a key that is only partly aligned with $k$, the change is proportional to the overlap $k^\top k'$: the interference between similar keys that the previous section estimated.
5. Gated version: multiply the first two terms by $\alpha$: $S'k=\alpha(1-\beta)Sk+\beta v$, and $S'k'=\alpha Sk'$ for perpendicular $k'$. Other memories decay by $\alpha$ (a global fade) but are not edited.

**In numbers.** $S k=(1,0)$, $v=(0,1)$: $\beta=1$ gives $(0,1)$; $\beta=0.5$ gives $0.5(1,0)+0.5(0,1)=(0.5,0.5)$; with $\alpha=0.5$ and $\beta=1$: $0.5\cdot0\cdot(1,0)+(0,1)=(0,1)$, and a perpendicular memory $(5,5)$ becomes $(2.5,2.5)$.

### Try to reconstruct it yourself

Without scrolling up: (a) the memory stores $(k_1\mapsto(2,0))$ with $k_1=(1,0)$. A new pair $(k_1\mapsto(0,4))$ arrives with $\beta=0.25$ and $\alpha=1$. What does the table return for $k_1$? (b) With the same pair, but $\alpha=0.5$ and $\beta=1$. (c) How many numbers does one head with $d_k=d_v=64$ keep, and how many tokens of KV cache ($2\cdot64$ numbers per token) are equal to that?

<details><summary>Show the answer</summary>

(a) $(1-\beta)Sk+\beta v=0.75\cdot(2,0)+0.25\cdot(0,4)=(1.5,1.0)$. (b) $\alpha(1-\beta)Sk+\beta v=0+(0,4)=(0,4)$. (c) $64\cdot64=4096$ numbers; the cache holds $128$ numbers per token, so $4096/128=32$ tokens.

</details>

## A tiny worked example by hand

Three facts arrive in a stream, with unit keys in 2 dimensions: $k_a=(1,0)$ with value $(3,0)$; $k_b=(0,1)$ with value $(0,5)$; and finally the same key $k_a$ with a corrected value $(1,0)$.

1. **Plain linear attention, no normaliser.** After the first two facts $S=\begin{pmatrix}3&0\\0&5\end{pmatrix}$ (columns are the keys). Reading $k_a$ gives $(3,0)$ and $k_b$ gives $(0,5)$. Add the correction: $S=\begin{pmatrix}4&0\\0&5\end{pmatrix}$, reading $k_a$ now gives $(4,0)$, neither the old value 3 nor the new one 1.
2. **Delta rule, $\beta=1$.** At the third step: $Sk_a=(3,0)$ is the old value; erase gives $S-(3,0)^\top k_a^\top$, whose first column is zero; write $(1,0)^\top k_a^\top$ puts $(1,0)$ in the first column. The memory returns $(1,0)$ for $k_a$ and $(0,5)$ for $k_b$.
3. **Gated delta, $\alpha=0.5$.** The same third step first halves the table: $k_b$'s memory becomes $(0,2.5)$ while $k_a$ returns $(1,0)$. If the topic had changed completely, $\alpha\approx0$ would have wiped $k_b$ too.
4. **RWKV view.** Give the three tokens equal keys ($k=0$) and a decay $w=\ln2$. At the third token the weights, oldest to newest, are $(0.5,1,1)$ (the token one step back and the current token both count fully, as in the earlier example): RWKV forgets by distance, not by content, which is exactly what the delta rule changes.

The script prints all of these cases and the random-key collision experiment.

## What actually changed vs. before

| | Softmax attention | Linear attention (2006.16236) | RWKV (2305.13048) | Gated DeltaNet (2412.06464) |
|---|---|---|---|---|
| Memory at generation | grows: all keys and values | fixed: $D\times M$ table (+ normaliser) | fixed: a few vectors of size $D$ per layer | fixed: $d_v\times d_k$ table per head |
| Time per token | grows with context | constant, $O(DM)$ | constant, $O(D)$ for WKV | constant, $O(d_vd_k)$ |
| How the past is weighted | softmax of dot products | positive kernel, no decay | learned per-channel decay $e^{-w}$ per step, bonus $u$ for current token | token-dependent fade $\alpha_t$ and targeted overwrite $\beta_t$ |
| Writing | append | add outer product | add (decayed) | read old value, erase, write |
| Training in parallel | yes | yes (parallel form) | yes (matrix products parallel, WKV by a scan) | yes (chunkwise form) |

Paper-reported facts (not independently reproduced here):

- **2006.16236** [2]. Constant-memory gradient computation in about 200 lines of CUDA. MNIST generation: bits per dimension 0.621 (softmax) against 0.644 (linear), at 0.45 against 142.8 images per second, "317x". The paper's memory/time benchmark on a GTX 1080 Ti with 11 GB reports a maximum sequence length of 4096 for softmax.
- **2305.13048** [5]. Six models from 169M to 14B parameters, one epoch (330B tokens) of the Pile; 45 models for a scaling-law fit with $r^2=0.994$ on the Pareto-optimal points; context length extended by fine-tuning from 1024 to 8192 with the Pile test loss decreasing with context length; generation time grows linearly in the number of generated tokens (their Figure 7). The paper's Table 1 lists inference complexity: time $O(T^2d)$ and space $O(T^2+Td)$ for transformers against $O(Td)$ and $O(d)$ for RWKV.
- **2412.06464** [3]. All models 1.3B parameters on 100B FineWeb-Edu tokens in the main setup (training length 4K, Llama2 tokenizer, vocabulary 32,000). The table printed under Table 3 in the extracted text lists Wikitext perplexity 16.42 for Gated DeltaNet against 16.56 for Mamba2, 17.71 for DeltaNet and 18.53 for Transformer++, with average zero-shot accuracy 55.32 against 54.89, 52.14 and 52.25; the hybrid Gated DeltaNet-H1 reaches 16.07 and 56.40. (The paper's text mentions 400M and 1.3B models but the table itself states no size; only one block of values is shown, and the setup paragraph says the models are 1.3B.) On real-world recall tasks truncated to 2K tokens (their Table 4), Transformer++ averages 37.0, Mamba2 29.8 and Gated DeltaNet 30.6, and the hybrids reach 39.0 (H1) and 40.1 (H2): pure linear models stay behind attention on retrieval, and the hybrids close the gap. On the single needle-in-a-haystack test S-NIAH-1 at 8K tokens: DeltaNet 98.8, Mamba2 30.4, Gated DeltaNet 91.8.

## Run it yourself

```
python3 book/code/ch67_linear_attention.py
```

The script (numpy only, about a second) does six things:

1. Implements causal linear attention in the quadratic parallel form and the recurrent form and checks they agree (difference $10^{-16}$), and shows that softmax attention is a different function.
2. Reproduces the 3-token toy by hand, checks the associativity identity $(\phi(Q)\phi(K)^\top)V=\phi(Q)(\phi(K)^\top V)$, and prints cost ratios $N/D$.
3. Computes the memory comparison: KV cache against RWKV state against matrix state, with the break-even length.
4. Implements RWKV's WKV three ways (closed form, two-number recurrence, overflow-safe shared-exponent form), checks all agree, and checks the paper's parameter formula against Table 2 (and flags the FLOP formula inconsistency).
5. Shows overwrite versus accumulate, selective versus uniform forgetting, and the collision experiment (retrieval error versus number of stored pairs).
6. Checks identities of the gated delta rule: the delta rule equals one SGD step; it reduces to pure decay for $\beta=0$ and to the delta rule for $\alpha=1$; the decayed linear attention parallel form equals its recurrence; the ungated chunkwise (WY/UT) form equals the sequential delta rule.

## Why it matters / what to remember

- Softmax attention costs memory that grows with context; linear attention keeps a **fixed-size state** and gets constant cost per generated token, because $(\phi(Q)\phi(K)^\top)V=\phi(Q)(\phi(K)^\top V)$.
- The **same layer** can be run as a parallel matrix computation for training and as an RNN for generation; the two forms give the same numbers.
- Plain summation overloads the state: with $n$ stored pairs in $d_k$ dimensions the interference is about $\sqrt{n/d_k}$. All later methods are repairs of this one weakness.
- **RWKV** forgets by a learned per-channel decay and keeps a very small state (vectors, not matrices); **Mamba2-style** gating fades the whole table; the **delta rule** corrects one key at a time; the **gated delta rule** does both.
- Fixed memory is a trade: constant cost, but limited recall. The paper's own results show pure linear models behind attention on retrieval tasks, and hybrids with a little attention doing best.

## Common misunderstandings

- "Linear attention is a faster way to compute softmax attention." No: with the exponential kernel the feature map would be infinite-dimensional. Linear attention is a different attention function with a different quality profile.
- "Linear time means better than attention." Per-token cost and memory are constant, but the state can only hold so much; the paper's retrieval results show the gap, and with a short context a KV cache is smaller than a matrix state.
- "RWKV is a transformer." It is a recurrent network with a decayed, attention-like average and gates, trained in parallel across time for the matrix multiplications; its WKV step is a scan.
- "The delta rule forgets old facts." It overwrites only the content stored under the incoming key; other keys stay (up to the overlap of similar keys). Forgetting everything is the gate's job.
- "Gated DeltaNet is just Mamba2." It adds the read-before-write correction that the paper credits for better in-context recall, though the paper itself notes that hybrids with attention are best on retrieval.

## Check your understanding

**1. Associativity.** For $N=4096$ tokens and $D=M=64$, estimate the multiply-adds of softmax attention ($N^2D$) and linear attention ($ND^2$) and their ratio.

<details><summary>Show solution</summary>

$N^2D=4096^2\cdot64=1.07\times10^9$; $ND^2=4096\cdot4096=1.68\times10^7$; the ratio is $N/D=64$. Linear attention becomes cheaper when $N>D$.

</details>

**2. One step of the recurrence.** $S_2=\begin{pmatrix}1&2\\2&1\end{pmatrix}$, $Z_2=(3,3)$. Token 3 has $\phi(k_3)=(1,2)$, $v_3=(1,1)$ and $\phi(q_3)=(1,1)$. Compute $S_3$, $Z_3$ and the output.

<details><summary>Show solution</summary>

$\phi(k_3)v_3^\top=\begin{pmatrix}1&1\\2&2\end{pmatrix}$, so $S_3=\begin{pmatrix}2&3\\4&3\end{pmatrix}$ and $Z_3=(4,5)$. Numerator $\phi(q_3)^\top S_3=(1\cdot2+1\cdot4,\ 1\cdot3+1\cdot3)=(6,6)$; denominator $4+5=9$; output $(0.667,0.667)$.

</details>

**3. RWKV decay.** One channel, $k=0$, $w=\ln2$, $u=0$ and values $(8,4,2,1)$. Compute $wkv_4$ in closed form and by the recurrence.

<details><summary>Show solution</summary>

Closed form at $t=4$: weights are $e^{-(t-1-i)w}$ for $i<4$ and $1$ for the current token: token 3 gets $1$, token 2 gets $0.5$, token 1 gets $0.25$, current $1$. Numerator $0.25\cdot8+0.5\cdot4+1\cdot2+1\cdot1=2+2+2+1=7$; denominator $0.25+0.5+1+1=2.75$; $wkv_4=2.545$. Recurrence: $a_1=8,b_1=1$; $a_2=4+4=8$, $b_2=0.5+1=1.5$; $a_3=4+2=6$, $b_3=0.75+1=1.75$; $wkv_4=(6+1)/(1.75+1)=2.545$.

</details>

**4. RWKV state size.** Using the paper's $5DL$ rule, how large is the per-sequence state of the 14B model ($D=5120$, $L=40$) in numbers and in megabytes of 16-bit? Compare with the KV cache of a transformer of the same width and depth at 4096 tokens.

<details><summary>Show solution</summary>

$5\cdot5120\cdot40=1{,}024{,}000$ numbers, 2.05 MB. A KV cache of the same dimensions has $2\cdot5120\cdot40=409{,}600$ numbers per token, so at 4096 tokens $1.68\times10^9$ numbers or 3.4 GB: about 1640 times larger.

</details>

**5. Delta rule update.** $S=\begin{pmatrix}2&0\\0&6\end{pmatrix}$, $k=(0,1)$, $v=(1,1)$, $\beta=0.5$, $\alpha=1$. Compute $v^{\text{old}}$, the new value stored under $k$ and the new table.

<details><summary>Show solution</summary>

$v^{\text{old}}=Sk=(0,6)$. New value $\beta v+(1-\beta)v^{\text{old}}=(0.5,0.5)+(0,3)=(0.5,3.5)$. The table changes only in the column of $k$: first column stays $(2,0)$, second column becomes $(0.5,3.5)$.

</details>

**6. Gate or delta?** A model reads a long document about cooking, then a new document about tax law begins. Which mechanism clears the old topic in one step, and which one fixes a single fact such as "the oven temperature is 200, not 180"? What does each fail at alone?

<details><summary>Show solution</summary>

The gate $\alpha_t\to0$ clears the whole table at the topic change; the delta rule overwrites the one association for "oven temperature". The gate alone cannot choose what to forget (everything fades equally) and the delta rule alone cannot clear a whole outdated context quickly. That is the argument for combining them.

</details>

## Source papers

- arXiv 2006.16236, "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention", Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, Francois Fleuret. Submitted 29 Jun 2020; text read here is v3 (31 Aug 2020). Equations from Sections 3.1 to 3.4 and Algorithm 1.
- arXiv 2305.13048, "RWKV: Reinventing RNNs for the Transformer Era", Bo Peng, Eric Alcaide, Quentin Anthony and 30 further authors (the arXiv listing names 34 in all). Submitted 22 May 2023; text read here is v2 (11 Dec 2023). Equations from Sections 2 and 3 and Appendices D and E; Table 1 and Table 2.
- arXiv 2412.06464, "Gated Delta Networks: Improving Mamba2 with Delta Rule", Songlin Yang (MIT CSAIL), Jan Kautz and Ali Hatamizadeh (NVIDIA). Submitted 9 Dec 2024; text read here is v3 (6 Mar 2025). Equations from Sections 2.1, 2.2, 3.1 to 3.4; Tables 2 to 4.

Reading order: the 2020 paper's Sections 3.2 to 3.4 (about four pages) first, then the RWKV paper's Section 3 and Appendix D, then the Gated DeltaNet paper's Section 2 (the clearest side-by-side of linear attention, Mamba2 and the delta rule) and Section 3.1.

## What's next

Chapter 55 (Mamba) covers the state-space route to the same fixed-size-memory goal, and Chapter 52 (MLA) the alternative of keeping attention but shrinking the cache. Chapter 59 (new research radar) points to other recent architectures; and Chapter 66 (Diffusion Transformers) shows a case where plain softmax attention over a few hundred tokens remains the right tool.

## References

[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. <https://arxiv.org/abs/1706.03762>

[2] Katharopoulos, A., Vyas, A., Pappas, N., Fleuret, F. (2020). Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*. <https://arxiv.org/abs/2006.16236>

[3] Yang, S., Kautz, J., Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. *International Conference on Learning Representations (ICLR 2025)*. arXiv:2412.06464 (read: v3, 6 March 2025). <https://arxiv.org/abs/2412.06464>

[4] Zhai, S., Talbott, W., Srivastava, N., Huang, C., Goh, H., Zhang, R., Susskind, J. (2021). An Attention Free Transformer. arXiv preprint arXiv:2105.14103. <https://arxiv.org/abs/2105.14103>

[5] Peng, B., Alcaide, E., Anthony, Q., Albalak, A., et al. (2023). RWKV: Reinventing RNNs for the Transformer Era. arXiv preprint arXiv:2305.13048 (read: v2, 11 December 2023). <https://arxiv.org/abs/2305.13048>

[6] Dao, T., Gu, A. (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*. <https://arxiv.org/abs/2405.21060>

[7] Yang, S., Wang, B., Zhang, Y., Shen, Y., Kim, Y. (2024). Parallelizing Linear Transformers with the Delta Rule over Sequence Length. *Advances in Neural Information Processing Systems 37 (NeurIPS 2024)*. <https://arxiv.org/abs/2406.06484>

[8] Gu, A., Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv preprint arXiv:2312.00752. <https://arxiv.org/abs/2312.00752>
