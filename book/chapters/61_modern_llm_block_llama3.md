# Chapter 61: The Modern LLM, Layer by Layer (Llama 3)

## ELI5 (the one-minute version)

Picture a very long assembly line in a workshop. A story is being written one word at a time, and every word on the story so far rides along the line as a small **tray of numbers**. The line has 32 identical stations (for the smallest Llama 3). At each station two workers take turns.

The first worker is the **reader**: for every tray, she looks back at the trays of all earlier words, decides which ones matter, and jots a short correction note onto her own tray. The second worker is the **thinker**: he looks only at his own tray and, using a big book of rules, writes a second correction on it. Neither worker ever erases the tray; they only add notes. After the last station, a clerk reads the final tray of the latest word and announces a probability for each possible next word.

Three small habits make the line run smoothly. Before each worker starts, a **scaler** shrinks or stretches the tray's numbers to a standard size (but the tray itself is untouched). The reader marks the **angle** of each tray so that "three words ago" is something she can feel, not just count. And to save desk space, the readers share their filing cabinets: groups of four readers use one cabinet of past notes.

**Where the analogy breaks.** A real station does not "decide" like a person; it multiplies tables of numbers. The "angle marks" are an actual rotation applied to the question and label vectors, not an annotation on the tray. And the trays of earlier words are not re-read from scratch at every step: their notes are kept in the cabinet (the KV cache) so that writing the next word costs one new tray, not the whole line again.

**What problem did the authors have?** Meta wanted a model that was bigger, trained longer and on better data than Llama 2, with a context of up to 128K tokens, and that could be run affordably [1]. Their answer in the architecture, remarkably, was to change very little.

## What you need first

- **The original Transformer** (Chapter 60): attention, multi-head, residual plus normalization. This chapter is a list of deliberate edits to that design.
- **Linear algebra** (Chapter 19): matrix shapes, and rotations as orthogonal matrices (needed for RoPE).
- **Expectation, variance** (Chapter 7): why normalization helps.
- **Scaling laws and compute** (Chapter 45): the 405B size was chosen from scaling-law fits; the arithmetic $6ND$ for training FLOPs appears below.
- **FlashAttention** (Chapter 54) and **Multi-head Latent Attention** (Chapter 52): other answers to the memory problem that GQA addresses here.

## The backstory

Chapter 60 described the 2017 encoder-decoder. Two things happened in the following years. First, researchers found that a **decoder-only** stack, trained simply to predict the next token on huge text corpora, was enough to produce models that follow instructions, write code and reason. Second, people trained these models at a scale where small architectural inefficiencies cost millions of dollars, and so a series of small improvements to the original block accumulated: pre-normalization (GPT-3 style), RMSNorm [2], SwiGLU [3] (from PaLM), rotary embeddings [4] (from GPT-NeoX). Llama 1 [5] (arXiv 2302.13971) collected these: "Pre-normalization [GPT3]... We use the RMSNorm normalizing function", "SwiGLU activation function [PaLM]... We use a dimension of $\frac23 4d$ instead of $4d$ as in PaLM", "Rotary Embeddings [GPTNeo]. We remove the absolute positional embeddings, and instead, add rotary positional embeddings".

The Llama 3 paper [1] (arXiv 2407.21783, "The Llama 3 Herd of Models", Meta) is candid: "Llama 3 uses a standard, dense Transformer architecture. It does not deviate significantly from Llama and Llama 2 in terms of model architecture; our performance gains are primarily driven by improvements in data quality and diversity as well as by increased training scale." It lists four small changes relative to Llama 2: grouped-query attention [6] with 8 key-value heads, an attention mask that stops attention across document boundaries within a packed sequence, a 128K-token vocabulary, and a RoPE base frequency raised to 500,000.

A point of honesty: the Llama 3 paper does not re-explain RMSNorm, pre-norm or SwiGLU; it lists SwiGLU in its Table 3 and otherwise inherits the block from Llama 1 and 2. I take the pre-norm and RMSNorm details from the Llama 1 paper and say so where it matters.

## The core idea in plain words

Take the Transformer decoder from Chapter 60 and make seven edits:

1. **Drop the encoder and cross-attention.** One stack that reads a prompt and continues it.
2. **Normalize before each sub-layer, not after** (pre-norm), so the residual stream is a clean highway.
3. **Use RMSNorm instead of LayerNorm**: no mean subtraction, no bias, cheaper and just as good in practice.
4. **Put position into attention itself with RoPE** instead of adding sinusoids to the input.
5. **Share key and value heads (GQA)** [6] to shrink the KV cache.
6. **Use a gated feed-forward network (SwiGLU)** with three matrices.
7. **Untie the output matrix** from the embedding and use a bigger vocabulary.

```
2017 decoder block (post-norm)            Llama 3 block (pre-norm)
  x -> MaskedAttn -> +x -> LayerNorm        x -> RMSNorm -> GQA(RoPE) -> +x
    -> FFN(ReLU)   -> +  -> LayerNorm         -> RMSNorm -> SwiGLU     -> +
```

## The architecture, clickable

Every layer of the decoder stack, with one block expanded and all shapes taken from the 8B configuration in the paper's Table 3: 32 layers, model dimension 4096, FFN dimension 14,336, 32 attention heads, 8 key/value heads.

{{diagram:61_llama3_stack|Llama 3 8B: embedding, 32 identical blocks (one expanded: RMSNorm, GQA with RoPE, residual, RMSNorm, SwiGLU, residual), final norm and LM head. Tap any block for shapes and numbers.}}

### Walking through the diagram, layer by layer

1. **Token ids.** The text becomes integers. The paper's vocabulary has 128K tokens (100K from tiktoken plus 28K for other languages) and compresses English to 3.94 characters per token versus 3.17 for Llama 2 [1]. The same text therefore needs about $3.17/3.94=80\%$ of the tokens (my division). Output: a vector of $T$ integers.
2. **Token embedding.** Each integer picks a row of a $128{,}000\times4096$ table (524 million numbers). Unlike Chapter 60, no position vector is added: the stream starts as pure meaning, shape $(T,4096)$.
3. **RMSNorm** (inside the repeated block). The stream is rescaled to a standard size *for the sub-layer's input only*; the stream itself keeps its own scale and flows on along the dashed path.
4. **Q, K, V projections.** Three matrices make 32 query heads but only 8 key heads and 8 value heads (128 numbers each). Shapes: $Q:(T,32,128)$, $K,V:(T,8,128)$.
5. **RoPE.** Queries and keys (not values) are rotated, pair by pair, by an angle that grows with the token's position. Now a query-key dot product knows how far apart the two tokens are.
6. **Grouped-query attention.** Query heads 0-3 attend using KV head 0, heads 4-7 using KV head 1, and so on. Inside each head it is the causal softmax attention of Chapter 60. Output: 32 head results of width 128, concatenated to 4096.
7. **Output projection** $W_O$ mixes the heads.
8. **Residual add.** The attention result is added to the stream that entered the block.
9. **RMSNorm** again, now for the feed-forward branch.
10. **Gate and up projections.** Two matrices expand 4096 to 14,336 numbers.
11. **SwiGLU.** $\mathrm{SiLU}(\text{gate})$ times up, elementwise.
12. **Down projection.** 14,336 back to 4096.
13. **Residual add.** The block output is the stream plus two corrections. The stream goes into block 2; after 32 blocks it goes on.
14. **Final RMSNorm**, 15. **LM head** (4096 to about 128K scores), 16. **Softmax**: probabilities for the next token at every position; training scores every row against the true next token, inference samples from the last row.

**How the pieces fit together.** Follow the token "sat" in "the cat sat". The embedding gives it a 4096-number vector. In block 1, its query (rotated by position 2) is compared with the keys of "the" (position 0), "cat" (position 1) and itself, using the 8 KV heads shared among its 32 query heads; it takes a weighted average of their values, adds that to its stream, and the SwiGLU network adds a further per-token correction. Thirty-one more blocks refine the stream. The final norm and LM head read the stream of "sat" and give a distribution over what follows. Each block only adds to the stream, so by block 32 the vector for "sat" is the sum of the embedding and 64 learned corrections.

## The inference picture: prefill, decode and the KV cache

{{diagram:61_inference_kv|Generating text: one parallel prefill over the prompt fills the KV cache, then a decode loop appends one token at a time. Tap a block for sizes and costs.}}

During training every token's next-token prediction is computed in one parallel pass. During generation the next token does not exist until the previous one has been sampled, so generation has two phases: a **prefill** (process the whole prompt at once, fill the cache) and a **decode loop** (one token per step, reusing the cache). The diagram shows both; the numbers behind it are derived below.

## The math, simplified

Notation: $d$ model width (4096 for 8B), $H$ number of query heads (32), $H_{kv}$ number of KV heads (8), $d_h=d/H=128$ head width, $L$ number of layers (32), $T$ tokens.

### RMSNorm

$$
\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac1d\sum_{i=1}^{d}x_i^2+\epsilon}}\odot g
$$

**Reading it like a sentence:**

- $\sqrt{\frac1d\sum x_i^2}$ is the root-mean-square size of the vector; dividing by it makes the typical entry size 1.
- $g$ is a learned per-channel gain (initially 1), so the network can restore any scale it wants.
- $\epsilon$ is a tiny constant that prevents division by zero.
- Compared with LayerNorm there is no mean subtraction and no bias: it keeps the direction of $x$ and changes only its length. Remove the division and activations can grow without bound through 32 blocks.
- Shape check: $(T,d)\to(T,d)$, with $d$ gain parameters.

**In numbers.** $x=(1,2,3,6)$: mean square $=(1+4+9+36)/4=12.5$, RMS $=3.536$; the output is $(0.283,0.566,0.849,1.697)$, whose mean square is 1. Multiplying $x$ by 10 gives the same output (scale invariance). LayerNorm of the same vector gives $(-1.07,-0.53,0,1.60)$: it also shifts. Real scale (paper config): one norm holds 4096 gains; a block has two, and 32 blocks plus the final norm hold $65\cdot4096=266{,}240$ numbers, about 0.003% of the 8B parameters (my arithmetic).

### The pre-norm residual block

$$
\begin{aligned}
h_\ell &= x_\ell+\mathrm{Attn}\big(\mathrm{RMSNorm}(x_\ell)\big),\\
x_{\ell+1}&=h_\ell+\mathrm{FFN}\big(\mathrm{RMSNorm}(h_\ell)\big).
\end{aligned}
$$

**Reading it like a sentence:**

- The stream $x_\ell$ is never passed through a norm on its way to the next block; only the *input of each sub-layer* is normalized. Chapter 60's form $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$ normalizes the stream itself after every sub-layer.
- Unrolling the recursion: $x_L=x_0+\sum_{\ell}\big(\text{attention and FFN corrections}\big)$. The output is the embedding plus 64 corrections, so gradients reach the embedding by an unbroken addition path.
- Shape check: all terms $(T,d)$.

**In numbers.** One stream coordinate starts at $0.80$; attention in block 1 adds $-0.05$, the FFN adds $+0.10$: the coordinate is now $0.85$ and the original $0.80$ is still in there. In a post-norm model the same coordinate would be rescaled after each addition. The Llama 3 paper does not discuss this choice. Llama 1 states the purpose of pre-normalization as "to improve the training stability" [5]; the longer explanation usually given (stable training of deep stacks) is from the literature, not from either paper.

### Rotary position embedding (RoPE)

For a head vector $x\in\mathbb R^{d_h}$ at position $p$, view it as $d_h/2$ pairs and rotate pair $i$ by the angle $p\,\omega_i$ [4]:

$$
\begin{aligned}
\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}&=
\begin{pmatrix}\cos p\omega_i&-\sin p\omega_i\\ \sin p\omega_i&\cos p\omega_i\end{pmatrix}
\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix},\\
\omega_i&=\theta^{-2i/d_h},\qquad \theta=500{,}000\ \text{(Llama 3)}.
\end{aligned}
$$

**Reading it like a sentence:**

- Each pair of numbers is a point in the plane that is turned by an angle proportional to the position. Early pairs ($i$ small) turn fast, late pairs turn slowly, like the hands of a clock.
- The rotation does not change the length of the vector, only its direction.
- It is applied to queries and keys at every layer, not once at the input. Values are untouched.
- $\theta$ sets the slowest turning speed. The Llama 3 paper raised it to 500,000, which it says "enables us to better support longer contexts" [1].
- Shape check: $(T,H,d_h)\to(T,H,d_h)$.

**In numbers.** Take one pair with $\omega=1$ and the vector $(1,0)$. At position 1 it becomes $(\cos1,\sin1)=(0.540,0.841)$; at position 2, $(-0.416,0.909)$; at position 3, $(-0.990,0.141)$. Real scale: with $d_h=128$ there are 64 pairs; the slowest has $\omega=500000^{-126/128}\approx2.46\cdot10^{-6}$, so its wavelength $2\pi/\omega$ is about 2.56 million positions, against about 54,000 for the older base 10,000 (my computation). With $\theta=500{,}000$ even the slowest pair turns by only about $0.3$ radians over a 128K context ($131072\cdot2.46\cdot10^{-6}=0.32$), so it still distinguishes far-apart positions.

### Why RoPE gives relative positions (derivation)

1. Write a pair rotation as a $2\times2$ matrix $R(\alpha)$ with $\alpha=p\omega$. Rotations satisfy $R(\alpha)^\top=R(-\alpha)$ and $R(a)R(b)=R(a+b)$.
2. The query at position $m$ is $q'=R(m\omega)q$ and the key at position $n$ is $k'=R(n\omega)k$ (one pair).
3. Their dot product is $q'^\top k'=q^\top R(m\omega)^\top R(n\omega)\,k$.
4. Use $R(m\omega)^\top=R(-m\omega)$: $q'^\top k'=q^\top R(-m\omega)R(n\omega)\,k$.
5. Use $R(a)R(b)=R(a+b)$: $q'^\top k'=q^\top R\big((n-m)\omega\big)\,k$.
6. The positions appear only through the difference $n-m$. The sum over all pairs keeps this property, since each pair has its own $\omega_i$.

**In numbers.** One pair, $\omega=1$, $q=k=(1,0)$. Position $m=5$ for the query and $n=2$ for the key: $q'=(\cos5,\sin5)=(0.284,-0.959)$, $k'=(\cos2,\sin2)=(-0.416,0.909)$, dot product $=-0.118-0.872=-0.990$. By the formula it must equal $\cos(5-2)=\cos3=-0.990$. Correct. At positions $(103,100)$ the gap is again 3 and the script gets the identical score to 6 decimals. In words: the model can learn "attend to the token 3 positions back" without caring whether it is at position 5 or 5000.

### Grouped-query attention and the KV cache

$$
\begin{aligned}
\mathrm{head}_h&=\mathrm{softmax}\!\Big(\frac{Q_hK_{g(h)}^\top}{\sqrt{d_h}}+M\Big)V_{g(h)},\qquad g(h)=\Big\lfloor \frac{h}{H/H_{kv}}\Big\rfloor,\\
\text{KV cache per token}&=2\cdot L\cdot H_{kv}\cdot d_h\cdot(\text{bytes per number}).
\end{aligned}
$$

**Reading it like a sentence:**

- $g(h)$ maps each of the $H=32$ query heads to one of the $H_{kv}=8$ KV heads: 4 query heads share a key/value pair. $M$ is the causal mask.
- Full multi-head attention is the special case $H_{kv}=H$; multi-query attention is $H_{kv}=1$.
- The factor 2 is for keys and values. Remove sharing and the cache grows by the factor $H/H_{kv}=4$.
- Shape check: $K,V:(T,H_{kv},d_h)$ are repeated 4 times along the head axis before the product, giving scores $(H,T,T)$.
- The weights: $W_K,W_V$ shrink from $4096\times4096$ to $4096\times1024$, saving $2\cdot4096\cdot3072=25{,}165{,}824$ per layer, or 0.81 billion in total, 10% of the model (my arithmetic).

**In numbers (toy).** 4 query heads, 2 KV heads, head width 4: cache per token per layer $2\cdot2\cdot4=16$ numbers instead of $2\cdot4\cdot4=32$. **Real scale (paper Table 3 configs, bf16 = 2 bytes, my arithmetic).**

| Model | $L$ | $H$ / $H_{kv}$ | cache per token | at 8K context | at 128K context | if full MHA, at 128K |
|---|---|---|---|---|---|---|
| 8B | 32 | 32 / 8 | 128 KiB | 1.0 GiB | 16 GiB | 64 GiB |
| 70B | 80 | 64 / 8 | 320 KiB | 2.5 GiB | 40 GiB | 320 GiB |
| 405B | 126 | 128 / 8 | 504 KiB | 3.9 GiB | 63 GiB | 1,008 GiB |

For the 8B model: $2\cdot32\cdot8\cdot128\cdot2=131{,}072$ bytes per token. In plain English: a single 128K-token conversation with the 8B model needs a cache about as large as the model itself (the weights take 15 GiB in bf16), and without GQA it would need four times that. For the 405B the paper notes that bf16 weights do not fit in one 8-GPU H100 machine, so inference uses 16 GPUs on two machines with pipeline parallelism (Section 6.1 of [1]); the cache comes on top.

### SwiGLU feed-forward network

$$
\mathrm{FFN}(x)=\Big(\mathrm{SiLU}(xW_1)\odot xW_3\Big)W_2,\qquad \mathrm{SiLU}(a)=\frac{a}{1+e^{-a}}
$$

**Reading it like a sentence:**

- $xW_1$ is the **gate**, $xW_3$ the **content**; SiLU is a smooth version of ReLU that lets small negative values through. The elementwise product lets the gate switch each of the 14,336 channels up or down depending on the input.
- $W_2$ projects back to the stream width.
- Three matrices instead of two. Classic FFN: $2\cdot d\cdot4d=8d^2$ weights. SwiGLU with hidden width $\frac83d$: $3\cdot d\cdot\frac83d=8d^2$, the same. Llama 1 used $\frac23\cdot4d$ for exactly this reason [5]. Llama 3 8B uses 14,336 $=3.5d$ (Table 3 of [1]), a little more than $\frac83d=10{,}923$.
- Shape check: $(T,d)\to(T,d_{ff})$ twice $\to(T,d_{ff})\to(T,d)$.

**In numbers (toy).** $x=(1,-2)$; with the small matrices in the script, gate $xW_1=(0,-1.5,-5)$, $\mathrm{SiLU}=(0,-0.274,-0.034)$, content $xW_3=(2,-1,-2)$, product $(0,0.274,0.067)$ and output $(0.067,0.341)$ after $W_2$. Note that the first channel is shut completely (gate 0) even though its content is 2. Real scale (paper config): each matrix has $4096\cdot14336=58{,}720{,}256$ weights, so the FFN holds $176{,}160{,}768$ per layer, 4.2 times the attention part ($41{,}943{,}040$), and $32\cdot176{,}160{,}768=5.64$ billion of the 8.03 billion parameters, about 70%.

### Counting parameters (and checking the paper's sizes)

$$
\begin{aligned}
N&=\underbrace{V d}_{\text{embedding}}+L\Big(\underbrace{d(H+2H_{kv})d_h+Hd_hd}_{\text{attention}}+\underbrace{3d\,d_{ff}}_{\text{FFN}}+\underbrace{2d}_{\text{norms}}\Big)+d+\underbrace{Vd}_{\text{LM head}}
\end{aligned}
$$

**Reading it like a sentence:** the attention term is $W_Q$ ($d\times Hd_h$) plus $W_K,W_V$ ($d\times H_{kv}d_h$ each) plus $W_O$ ($Hd_h\times d$); then three FFN matrices; two norm gain vectors per layer; one final norm; and an untied embedding and head.

**In numbers.** Using the paper's Table 3 values and a vocabulary of 128,000 (the table's value), the script gives:

| Model | layers | $d$ | $d_{ff}$ | heads / KV | formula gives | name in paper |
|---|---|---|---|---|---|---|
| 8B | 32 | 4096 | 14,336 | 32 / 8 | 8.03 B | 8B |
| 70B | 80 | 8192 | 28,672 | 64 / 8 | 70.55 B | 70B |
| 405B | 126 | 16,384 | 53,248 | 128 / 8 | 405.85 B | 405B |

So the formula **reproduces the paper's headline sizes** (to within rounding of the names). Using the vocabulary size 128,256 of the released checkpoints, which is not stated in the paper, changes the totals by about 0.2%. If the output matrix were tied to the embedding the 8B model would drop to about 7.5 B, so the "8B" name only fits the untied version (my inference). The paper's other Table 3 entries [1] are: peak learning rate $3\cdot10^{-4}$, $1.5\cdot10^{-4}$, $8\cdot10^{-5}$ for 8B, 70B, 405B; SwiGLU activation; RoPE with $\theta=500{,}000$.

**Training cost check.** The paper pre-trained the 405B model with $3.8\cdot10^{25}$ FLOPs on 15.6T tokens [1]. The common estimate $6ND$ gives $6\cdot405\cdot10^{9}\cdot15.6\cdot10^{12}=3.79\cdot10^{25}$, matching their figure (my arithmetic, using the standard rule of thumb of 6 FLOPs per parameter per token for forward plus backward, which Kaplan et al. write as $C\approx6NBS$ for non-embedding parameters $N$ [7]).

## Derive it step by step

### The KV cache: why decoding is cheaper with it, and what it costs

1. Without a cache, generating token number $S+1$ means running the whole network over $S+1$ tokens. Per layer, the new token's output depends on the keys and values of **all** $S+1$ tokens.
2. Because of the causal mask, the keys and values of tokens $1..S$ do **not** depend on token $S+1$. They are identical to what was computed in earlier steps (they depend only on tokens $\le$ their own position, and RoPE already applied the absolute position).
3. So store them: after step $S$ the cache holds $K_{1..S}$, $V_{1..S}$ for every layer.
4. At step $S+1$ compute only the new row: $q_{S+1}$, $k_{S+1}$, $v_{S+1}$ (cost proportional to $d^2$, independent of $S$), append $k,v$, and compute the scores of the single query against $S+1$ cached keys (cost proportional to $S\cdot d_h$ per head).
5. Total attention cost per new token drops from $O(S^2)$ (recompute everything) to $O(S)$; the projection and FFN cost drops from $S\cdot(\ldots)$ to one row.
6. The price is memory $2LH_{kv}d_h\cdot\text{bytes}$ per token, growing by that much with every token generated.

**In numbers.** With $S=1000$ already processed in the 8B model: no cache means pushing 1001 rows through 32 blocks for one new token; with the cache, 1 row. The new row also reads $1001\cdot128\text{ KiB}=125$ MiB of cache. Decoding at short context is dominated by reading the weights, about 16 GB in bf16 each step, which is why decoding is called memory-bound and why serving many requests in one batch is so effective: the weights are read once for all of them. The script verifies equality: a toy Llama-style model run on 8 tokens in one pass produces logits that match, to $10^{-15}$, a run that prefills 5 tokens and then decodes 3 with the cache.

### Reconstruct the 8B parameter count yourself

Without scrolling up, compute the weights of one 8B block and the total from the Table 3 numbers: $d=4096$, 32 query heads, 8 KV heads, $d_{ff}=14336$, 32 layers, vocabulary 128,000 (untied head).

<details><summary>Show the answer</summary>

Head width $4096/32=128$. $W_Q=4096\cdot4096=16{,}777{,}216$; $W_K=W_V=4096\cdot1024=4{,}194{,}304$ each; $W_O=16{,}777{,}216$; attention total $41{,}943{,}040$. FFN: $3\cdot4096\cdot14336=176{,}160{,}768$. Norms $2\cdot4096=8192$. One block: $218{,}112{,}000$. Times 32: $6{,}979{,}584{,}000$. Embedding plus head: $2\cdot128000\cdot4096=1{,}048{,}576{,}000$. Final norm 4096. Total $\approx8{,}028{,}164{,}096\approx8.03$ billion.

</details>

## A tiny worked example by hand

A one-head, 2-dimensional attention step with RoPE for the tokens "the cat" at positions 0 and 1, with $\omega=1$ for the single pair. Let the (pre-rotation) query and key of both tokens be $(1,0)$. Token 0: $q_0=k_0=(1,0)$ (angle 0). Token 1: $q_1=k_1=(\cos1,\sin1)=(0.540,0.841)$. Causal scores for token 1: against itself $q_1\cdot k_1=1$, against token 0 $q_1\cdot k_0=0.540$ (this equals $\cos(1-0)$: relative position 1). Divide by $\sqrt{d_h}=\sqrt2=1.414$: against token 0 it is $0.540/1.414=0.382$, against itself $1/1.414=0.707$. Softmax: $e^{0.382}=1.465$, $e^{0.707}=2.028$, sum $3.493$, weights $(0.419,0.581)$. The cat attends 58% to itself and 42% to "the", a value that depends on the gap of 1, not on absolute positions.

## What actually changed vs. before

| Component | Original Transformer (Chapter 60) | Llama 3 |
|---|---|---|
| Stack | encoder + decoder with cross-attention | decoder only |
| Norm placement | after: $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$ | before: $x+\mathrm{Sublayer}(\mathrm{Norm}(x))$ |
| Norm type | LayerNorm | RMSNorm (inherited from Llama 1) |
| Positions | sinusoids added at input | RoPE inside attention, $\theta=500{,}000$ |
| Attention | multi-head, 8 heads, all with own K, V | grouped-query: 32 query heads, 8 KV heads (8B) |
| FFN | ReLU, $d_{ff}=4d$, two matrices | SwiGLU, three matrices, $d_{ff}=3.5d$ (8B) |
| Embeddings | one matrix shared with the output layer | separate input and output matrices |
| Context | sentence length | 8K during most of pre-training, then six stages to 128K (about 800B tokens for that phase) |
| Size | 65M / 213M | 8B / 70B / 405B |

Training facts from the paper [1] for the 405B model: AdamW with peak learning rate $8\cdot10^{-5}$, 8,000 warmup steps, cosine decay to $8\cdot10^{-7}$ over 1.2 million steps; batch size 4M tokens at length 4,096 doubled to 8M at length 8,192 after 252M tokens, then 16M after 2.87T tokens.

## Run it yourself

```
python3 book/code/ch61_llama_block.py
```

Numpy only, about a second. It (1) compares RMSNorm and LayerNorm on a 4-number vector; (2) implements RoPE and shows that scores depend only on the position gap and that the norm is preserved; (3) computes SwiGLU by hand; (4) builds a **toy Llama-style model** (2 blocks, $d=16$, 4 query heads, 2 KV heads, RMSNorm, GQA, RoPE, SwiGLU, untied head) with shape asserts, checks causality, and verifies that prefill plus cached decode equals the full forward pass; (5) is a **parameter-count calculator** that reproduces 8.03B, 70.55B and 405.85B from Table 3; (6) prints KV-cache sizes for MHA versus GQA at 8K and 128K context.

## Why it matters / what to remember

- Llama 3's architecture is the 2017 decoder with a handful of well-tested edits; the paper says its gains come mainly from data quality and scale.
- Pre-norm plus residual stream: the stream is a running sum of corrections; each sub-layer reads a normalized copy.
- RoPE rotates queries and keys so that attention depends on relative distance; the base 500,000 helps long contexts.
- GQA is a memory trick: the KV cache shrinks by $H/H_{kv}=4,8,16$ for the three model sizes.
- The FFN dominates the parameter count (about 70% in the 8B model); the KV cache, not the weights, dominates memory at long context.

## Common misunderstandings

- **"Llama 3 uses a new kind of attention."** It uses standard softmax attention with shared KV heads; the novelty is in the data and scale, as the paper itself states.
- **"RoPE adds a position vector."** It does not add anything; it rotates $Q$ and $K$ at every layer.
- **"GQA reduces compute a lot."** It mostly reduces memory traffic and cache size. The score computation still has 32 query heads.
- **"The KV cache holds past hidden states."** It holds past keys and values only (one pair per KV head per layer).
- **"Bigger vocabulary just adds parameters."** It also shortens sequences: 3.94 instead of 3.17 characters per token means about 20% fewer tokens for the same English text.

## Check your understanding

**1. RMSNorm.** Compute $\mathrm{RMSNorm}(3,4)$ with gain 1 and $\epsilon=0$.

<details><summary>Show solution</summary>

Mean square $=(9+16)/2=12.5$, RMS $=3.536$. Output $(0.849,1.131)$; its mean square is $0.72+1.28=2.0/2=1.0$. Check: $0.849^2=0.720$, $1.131^2=1.280$, mean $1.000$.

</details>

**2. KV cache.** Compute the KV cache per token and for 32,768 tokens for Llama 3 70B (80 layers, 8 KV heads, head width 128, bf16).

<details><summary>Show solution</summary>

$2\cdot80\cdot8\cdot128\cdot2=327{,}680$ bytes per token (320 KiB). For $32768$ tokens: $327680\cdot32768=1.07\cdot10^{10}$ bytes $=10$ GiB.

</details>

**3. GQA saving.** By what factor does GQA shrink the cache for 405B (128 heads, 8 KV heads) compared with full multi-head attention?

<details><summary>Show solution</summary>

$128/8=16$ times: 504 KiB instead of 8,064 KiB per token.

</details>

**4. RoPE.** A query at position 9 and a key at position 4 use one pair with $\omega=0.5$. Which angle determines their score, and what is the score if $q=k=(1,0)$ before rotation?

<details><summary>Show solution</summary>

Only the difference matters: $(9-4)\cdot0.5=2.5$ rad, score $\cos2.5=-0.801$.

</details>

**5. SwiGLU parameters.** Show that SwiGLU with hidden width $\frac83d$ has the same weight count as a ReLU FFN of width $4d$.

<details><summary>Show solution</summary>

ReLU: $2\cdot d\cdot4d=8d^2$. SwiGLU: $3\cdot d\cdot\frac83d=8d^2$. Equal.

</details>

**6. Compute.** Use $6ND$ to estimate the training FLOPs of Llama 3 8B if it were trained on 15T tokens, and compare with the 405B figure.

<details><summary>Show solution</summary>

$6\cdot8.03\cdot10^9\cdot15\cdot10^{12}=7.2\cdot10^{23}$. The 405B model's $3.8\cdot10^{25}$ is about 52 times more. (The paper only states that the 8B and 70B models were trained longer than compute-optimal; I am not quoting their token count for the small models.)

</details>

## Source papers

- arXiv 2407.21783, "The Llama 3 Herd of Models", Llama Team, AI @ Meta. Submitted 31 Jul 2024 (v1, the version read here via the arXiv HTML rendering). Used: section 3.2 (architecture, Table 3), 3.4 (training recipe, context extension), 6 (inference, pipeline parallelism).
- arXiv 2302.13971, "LLaMA: Open and Efficient Foundation Language Models", Touvron et al., 27 Feb 2023: source of the pre-norm, RMSNorm, SwiGLU and RoPE statements.
- Not verified in the papers: the RMSNorm and pre-norm choices for Llama 3 specifically (inherited, not restated), the vocabulary size 128,256 of the released checkpoints, the exact 8.03 / 70.55 / 405.85 billion counts (my calculation from Table 3, which rounds to the paper's names), and any explanation of why pre-norm trains more stably beyond Llama 1's one-line statement.

Reading order: the abstract, Table 3 and section 3.2, then section 3.4 (context-length stages), then section 6 on inference; for the individual components read the Llama 1 paper's architecture paragraph.

## What's next

Chapters 52-54 build on this block: see Chapter 52 (MLA) for a different answer to the KV-cache problem, Chapter 53 (MoE) for replacing the dense FFN with experts, and Chapter 54 (FlashAttention) for running this attention efficiently.

## References

[1] Llama Team, AI @ Meta (Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., et al.) (2024). The Llama 3 Herd of Models. arXiv:2407.21783 (v1 31 Jul 2024; v3 23 Nov 2024; HTML text of the latest version read). <https://arxiv.org/abs/2407.21783>

[2] Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. arXiv:1910.07467. <https://arxiv.org/abs/1910.07467>

[3] Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202. <https://arxiv.org/abs/2002.05202>

[4] Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864 (v1 20 Apr 2021). <https://arxiv.org/abs/2104.09864>

[5] Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., et al. (2023). LLaMA: Open and Efficient Foundation Language Models. arXiv:2302.13971 (27 Feb 2023). <https://arxiv.org/abs/2302.13971>

[6] Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. arXiv:2305.13245. <https://arxiv.org/abs/2305.13245>

[7] Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361 (Section 2.1, $C\approx6NBS$). <https://arxiv.org/abs/2001.08361>
