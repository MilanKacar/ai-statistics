# Chapter 60: Attention Is All You Need - The Original Transformer, Layer by Layer

## ELI5 (the one-minute version)

Imagine a classroom where a teacher reads a sentence aloud and the class must translate it. In the old way of doing this (recurrent networks), the sentence is passed along a **line of students**, one word at a time. Each student whispers a summary of everything so far to the next one. By the time the whisper reaches the end of a long sentence, the beginning is blurry, and nobody can start working until the student before them has finished.

The Transformer replaces the whispering line with a **round table**. Every word sits at the table with a pad of sticky notes. All words talk at the same moment. Each word shouts a question ("I am the word *it*, who is my noun?"), every other word holds up a small label describing itself, and the word takes a **weighted average** of what the best-matching words are willing to tell it. Do this several times in a row, and then everybody hands their final notes to a second table, the **writers**, who produce the translation one word at a time, glancing back at the readers' notes whenever they need them.

Two details keep this from being chaos. Because the table has no left or right, each word wears a **number badge** saying where in the sentence it sits. And the writers wear **blinders**: when writing word 3 they may look at words 1 and 2 of their own output but must not peek at word 4.

**Where the analogy breaks.** The round table gets the key idea right: everybody can talk to everybody in one step, and the weights say who listens to whom. What it hides is that nobody "decides" to listen; the weights come from a fixed arithmetic recipe (dot products and a softmax), and the question, label and message of each word are three different learned **projections** of the same vector. The analogy also hides that there are eight such conversations happening in parallel ("heads"), that the whole table is repeated six times, and that after each round every word also thinks privately for a moment (the feed-forward network).

**What problem did the authors have?** Translation systems of 2017 were built from recurrent or convolutional networks. They were slow to train because computation had to proceed word by word, and distant words were connected only through long chains of steps. The authors asked: can attention alone, without recurrence or convolution, do the job better and faster [1]?

## What you need first

- **Linear algebra** (Chapter 19): matrix products, shapes $(n,d)\cdot(d,m)\to(n,m)$. Attention is nothing but a handful of matrix products.
- **Expectation, variance and covariance** (Chapter 7): the $1/\sqrt{d_k}$ scaling is a variance calculation. You need $\mathrm{Var}(\sum X_i)=\sum\mathrm{Var}(X_i)$ for independent variables.
- **Softmax, cross-entropy and information** (Chapter 21): the output layer, the training loss and label smoothing are all about probability distributions over words.
- **Statistics in neural networks** (Chapter 25): residual connections, normalization and dropout appear in every block.
- **Optimization** (Chapter 35): Adam and the warmup learning-rate schedule.
- **Transformers and attention, the short version** (Chapter 29): this chapter is the full-resolution version of that one. Later chapters 54 (FlashAttention) and 52 (MLA) speed up or shrink the attention described here, and Chapter 61 shows what a 2024 model changed.

## The backstory

Before 2017 the standard tool for turning one sequence into another was the **encoder-decoder with attention**: an RNN (usually an LSTM or GRU) read the source sentence into a sequence of hidden states, another RNN wrote the target sentence, and an attention mechanism [2] let the writer look back at the reader's states. The paper's introduction [1] puts the weakness precisely. A recurrent model computes a hidden state $h_t$ "as a function of the previous hidden state $h_{t-1}$ and the input for position $t$", and "this inherently sequential nature precludes parallelization within training examples". A GPU wants thousands of independent operations at once; an RNN offers one step at a time.

Convolutional alternatives (ConvS2S, ByteNet, the Extended Neural GPU) can run in parallel, but the number of operations needed to relate two distant positions "grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet" [1]. The Transformer reduces this to a constant number of operations.

The paper [1] (Google Brain, Google Research and the University of Toronto) reports that the Transformer reached 28.4 BLEU on WMT 2014 English-to-German, "improving over the existing best results, including ensembles, by over 2 BLEU", and that the base model needed an estimated $3.3\cdot10^{18}$ training FLOPs, against $9.6\cdot10^{18}$ for ConvS2S and $2.3\cdot10^{19}$ for GNMT+RL on English-German (Table 2 of [1]). That is about $9.6/3.3\approx2.9$ and $23/3.3\approx7.0$ times less compute (my division of their numbers).

## The core idea in plain words

Three moves:

1. **Replace the recurrent chain with attention.** Every position computes a weighted average over every other position, all positions at once. Information travels between any two words in one layer.
2. **Give the network a way to know order anyway.** Add a fixed sine/cosine "position pattern" to each word vector.
3. **Keep it trainable when deep.** Wrap each sub-layer in a residual connection [3] plus layer normalization [4], and keep every vector 512 numbers wide so that the additions are legal.

The layout, in an ASCII sketch (the interactive version follows):

```
  source words --> [ encoder x6 ] --> z (memory)
                                        |
                                        v   (read via cross-attention)
  target words so far --> [ decoder x6 ] --> linear --> softmax --> next word
```

## The architecture, clickable

Tap any block for shapes, math, a numeric example, and what it connects to. The dashed lines are the residual (skip) paths, plus the long path that carries the encoder output $z$ to every decoder layer.

{{diagram:60_transformer_full|The original encoder-decoder Transformer (base model: 6+6 layers, width 512). Tap a block for shapes, math, an example and its connections.}}

### Walking through the diagram, layer by layer

1. **Source tokens.** The input sentence has been cut into sub-word pieces and mapped to integer ids; the paper uses byte-pair encoding with a shared vocabulary of about 37,000 pieces for English-German. The sentence "the cat sat" might be ids $(12,874,3051)$, $n=3$. Nothing numeric happens yet.
2. **Embedding plus positional encoding.** Each id picks a row of a learned $37000\times512$ table (18,944,000 numbers, my arithmetic). The row is multiplied by $\sqrt{512}\approx22.6$ and a fixed sine/cosine position vector is added. The result is a table of shape $(n,512)$: the **residual stream** of the encoder.
3. **Multi-head self-attention.** Each row is turned into queries, keys and values (eight different ways at once), scores are computed between all pairs, and each row becomes a weighted average of value rows. No mask, so the first word can look at the last. Output: still $(n,512)$.
4. **Add and Norm.** The attention output is added to the layer's input (dashed skip path) and every row is normalized to mean 0, variance 1. This is the paper's $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$.
5. **Feed-forward network.** Each row, independently of the others, is expanded to 2048 numbers, clipped at zero (ReLU), and squeezed back to 512. This is where per-word computation happens; attention only moves information between words.
6. **Add and Norm** again around the feed-forward block. The output is the input of encoder layer 2, and so on, up to layer 6.
7. **Encoder output $z$.** A table $(n,512)$ in which every row already "knows" the whole sentence. It is computed once. For a 30-token sentence in 32-bit floats it occupies $30\cdot512\cdot4=61{,}440$ bytes (my arithmetic). A long dashed path carries it to every decoder layer.
8. **Target tokens, shifted right.** To train the decoder, the correct translation is fed in but moved one step right with a start symbol in front, so that the prediction for position $i$ is made from positions before $i$.
9. **Target embedding plus positional encoding.** Same recipe as step 2. The paper shares one weight matrix between both embedding layers and the final linear layer.
10. **Masked multi-head self-attention.** Like step 3 but with a causal mask: scores for later positions are set to $-\infty$ before the softmax, so their weights are exactly zero. Training can still process all target positions in parallel, because the mask makes each row behave as if the future were absent.
11. **Add and Norm** (decoder, first).
12. **Cross-attention.** Queries come from the decoder rows; keys and values come from $z$. Each target position asks which source positions matter and averages their values. This is the only place the source sentence influences the output.
13. **Add and Norm** (decoder, second).
14. **Feed-forward network** of the decoder (own weights).
15. **Add and Norm** (decoder, third). Its output is the input of the next decoder layer, up to layer 6.
16. **Final linear layer.** Each of the $m$ rows (512 numbers) is multiplied by the transposed embedding matrix, giving $m$ rows of about 37,000 scores.
17. **Softmax.** The scores become probabilities. In training, the loss compares them with the (label-smoothed) true next tokens. In use, the system picks a token (the paper uses beam search with beam size 4), appends it to the decoder input, and runs the decoder again.

**How the pieces fit together.** Take one translation, "the cat sat" to French. The encoder turns three embeddings into three rich vectors $z_1,z_2,z_3$ in one parallel pass. The decoder starts with just the start symbol. Masked self-attention has one position to look at (itself); cross-attention looks at $z_1..z_3$ and puts most weight on whichever source word is relevant for the first French word; the feed-forward network refines; after six layers the linear layer and softmax produce a distribution over French words, say "le" wins. "le" is appended, the decoder now has two rows, the new row's masked attention covers both, cross-attention again consults $z$, and so on until an end symbol appears. During training none of this loop is needed: the true translation is supplied all at once and the causal mask makes all positions train simultaneously.

## The attention internals, clickable

{{diagram:60_attention_internals|Inside one attention sub-layer: per-head projections, scaled dot-product attention, concatenation and output projection.}}

Read it top to bottom: the input table is projected into $Q$, $K$, $V$ for each of 8 heads; scores $QK^\top$ are scaled by $1/\sqrt{d_k}$, optionally masked, passed through a softmax per row, and used to average $V$; the 8 results are concatenated and mixed by $W^O$.

## The math, simplified

I use the paper's notation [1]. $n$ is sequence length, $d_{\text{model}}=512$, $h=8$ heads, $d_k=d_v=d_{\text{model}}/h=64$, $d_{ff}=2048$.

### Scaled dot-product attention (paper eq. 1)

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

**Reading it like a sentence:**

- $Q\in\mathbb R^{n\times d_k}$: one query row per position ("what am I looking for?"). $K\in\mathbb R^{n\times d_k}$: one key row per position ("what do I contain?"). $V\in\mathbb R^{n\times d_v}$: one value row ("what do I hand over?").
- $QK^\top$ is an $n\times n$ table; entry $(i,j)$ is the dot product of query $i$ with key $j$: how well position $j$ answers position $i$.
- Dividing by $\sqrt{d_k}$ keeps the scores at a size where the softmax can still tell options apart (derived below). Remove it and large $d_k$ gives near one-hot weights and almost no gradient.
- $\mathrm{softmax}$ is applied to each row separately and makes the weights positive and sum to 1. Remove it and the output would not be a weighted average.
- Multiplying by $V$ takes the weighted average of value rows. Shape check: $(n,n)\cdot(n,d_v)\to(n,d_v)$.

**In numbers (3 tokens, $d_k=d_v=2$, by hand).** Let $Q=K=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}$ and $V=\begin{pmatrix}1&0\\0&2\\3&3\end{pmatrix}$. Then $QK^\top=\begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}$. Divide by $\sqrt2=1.4142$: the first row becomes $(0.707,0,0.707)$. Softmax of that row: $e^{0.707}=2.028$, $e^0=1$, sum $=5.056$, so weights $(0.401,0.198,0.401)$. The output row is $0.401\cdot(1,0)+0.198\cdot(0,2)+0.401\cdot(3,3)=(1.604,1.599)$. In words: token 1 listens mostly to itself and to token 3, because both match its query equally well, and pays less attention to token 2. With a causal mask the first row would be $(1,0,0)$ and the output exactly $(1,0)$: token 1 can only see itself. All numbers are reproduced in the script.

**Real-scale (paper config, my arithmetic).** For a 100-token sentence each head computes a $100\times100$ table, 10,000 scores, using $n^2d=100^2\cdot512=5.12\cdot10^6$ multiply-adds for the layer, versus $nd^2=100\cdot512^2=2.62\cdot10^7$ for a recurrent layer (paper Table 1 orders). So for sentences shorter than $d=512$ words attention is cheaper per layer; at $n=2000$ it is $2.05\cdot10^9$ versus $5.2\cdot10^8$, about 4 times more expensive. That quadratic growth is the problem Chapter 54 attacks.

### Multi-head attention (paper section 3.2.2)

$$
\begin{aligned}
\mathrm{MultiHead}(Q,K,V)&=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O,\\
\mathrm{head}_i&=\mathrm{Attention}(QW_i^Q,\;KW_i^K,\;VW_i^V),
\end{aligned}
$$

with $W_i^Q,W_i^K\in\mathbb R^{d_{\text{model}}\times d_k}$, $W_i^V\in\mathbb R^{d_{\text{model}}\times d_v}$, $W^O\in\mathbb R^{hd_v\times d_{\text{model}}}$.

**Reading it like a sentence:**

- Each head has its own three projections and therefore its own idea of "relevant". One head might link verbs to subjects, another pronouns to nouns.
- The paper [1] says multi-head attention lets the model "jointly attend to information from different representation subspaces at different positions". With a single head, "averaging inhibits this".
- $\mathrm{Concat}$ puts the $h$ outputs of width $d_v$ side by side; $W^O$ mixes them back to width $d_{\text{model}}$.
- Cost: because every head is only 64 wide, "the total computational cost is similar to that of single-head attention with full dimensionality".
- Shape check: $(n,512)\to h\times(n,64)\to(n,512)\to(n,512)$.

**In numbers (paper config).** Weights in $W^Q,W^K,W^V$: $3\cdot h\cdot512\cdot64=786{,}432$ for every $h\in\{1,8,16\}$, plus $W^O$: $512\cdot512=262{,}144$, total $1{,}048{,}576$ per attention block. The number of heads does not change the parameter count; it changes how the 512 channels are partitioned. The paper's ablation (Table 3 of [1], rows A, base model) shows $h=1$ giving 24.9 BLEU, $h=8$ giving 25.8 and $h=32$ (with $d_k=16$) giving 25.4 on the development set: single-head is 0.9 BLEU worse, and too many heads hurt too.

### Position-wise feed-forward network (eq. 2) and layer wrapping

$$
\mathrm{FFN}(x)=\max(0,\;xW_1+b_1)\,W_2+b_2,\qquad
\text{output of a sub-layer}=\mathrm{LayerNorm}\big(x+\mathrm{Sublayer}(x)\big)
$$

**Reading it like a sentence:**

- $W_1\in\mathbb R^{512\times2048}$ widens, $\max(0,\cdot)$ is ReLU (zero out negatives), $W_2\in\mathbb R^{2048\times512}$ narrows again. "Position-wise" means each row is processed identically and independently.
- $x+\mathrm{Sublayer}(x)$ is the residual connection: the sub-layer only has to learn a correction.
- $\mathrm{LayerNorm}$ rescales each row to mean 0 and variance 1, then applies a learned gain and bias.
- Shape check: $(n,512)\to(n,2048)\to(n,512)$.

**In numbers.** FFN weights per layer: $2\cdot512\cdot2048=2{,}097{,}152$, twice the attention block's. LayerNorm on the vector $(1,2,3,6)$: mean $3$, variance $\frac{4+1+0+9}{4}=3.5$, standard deviation $1.871$, result $(-1.069,-0.535,0,1.604)$; mean 0, variance 1. So no matter how large the residual stream drifts, the next block sees numbers at a standard scale.

### Sinusoidal positional encoding (section 3.5)

$$
\begin{aligned}
PE_{(pos,\,2i)}&=\sin\!\big(pos/10000^{2i/d_{\text{model}}}\big),\\
PE_{(pos,\,2i+1)}&=\cos\!\big(pos/10000^{2i/d_{\text{model}}}\big).
\end{aligned}
$$

**Reading it like a sentence:**

- Each pair of dimensions $(2i,2i+1)$ is a point going around a circle as $pos$ grows. Small $i$ means a fast circle (wavelength $2\pi$), large $i$ a slow one (wavelength close to $10000\cdot2\pi$). The paper: "The wavelengths form a geometric progression from $2\pi$ to $10000\cdot2\pi$."
- Together the circles act like the digits of a counter: the fast ones tell you the exact position, the slow ones the rough region.
- The vector is *added* to the embedding, so positions and meanings share the same 512 channels.
- Remove it and the model sees an unordered bag of words (the script verifies that without positions the encoder merely permutes its outputs when the input is permuted).

**In numbers ($d_{\text{model}}=4$).** For $pos=1$: $i=0$ gives $(\sin1,\cos1)=(0.8415,0.5403)$; $i=1$ has frequency $1/10000^{2/4}=0.01$ giving $(\sin0.01,\cos0.01)=(0.0100,1.0000)$. So $PE_1=(0.8415,0.5403,0.0100,1.0000)$. For $pos=0$ it is $(0,1,0,1)$. Positions 0 to 3 differ clearly in the first pair; the second pair changes slowly. At full width $d_{\text{model}}=512$ the slowest wavelength is $2\pi\cdot10000^{510/512}\approx60{,}611$ positions, so even a 5000-token text never wraps around the slow circles.

### Training recipe: warmup schedule and label smoothing (section 5)

$$
\mathrm{lrate}=d_{\text{model}}^{-0.5}\cdot\min\!\Big(\mathrm{step}^{-0.5},\;\mathrm{step}\cdot\mathrm{warmup\_steps}^{-1.5}\Big)
$$

with Adam ($\beta_1=0.9,\ \beta_2=0.98,\ \epsilon=10^{-9}$) and $\mathrm{warmup\_steps}=4000$ [1, 5].

**Reading it like a sentence:**

- For the first 4000 steps the second term wins: the rate grows linearly from zero. After that the first term wins: it decays like one over the square root of the step.
- The two terms are equal exactly at $\mathrm{step}=\mathrm{warmup\_steps}$, which is the peak.
- The factor $d_{\text{model}}^{-0.5}$ makes wider models use smaller rates.
- Why warm up at all? Early in training the Adam statistics are noisy and the post-norm layers are fragile; a tiny first step avoids a destructive start. (The paper does not give a reason; this is the usual explanation.)

**In numbers.** With $d_{\text{model}}=512$: step 1 gives $512^{-0.5}\cdot1\cdot4000^{-1.5}=1.75\cdot10^{-7}$; step 1000 gives $1.75\cdot10^{-4}$; the peak at step 4000 is $512^{-0.5}\cdot4000^{-0.5}=6.99\cdot10^{-4}$; step 16000 gives $3.49\cdot10^{-4}$ (half the peak, since $\sqrt{16000/4000}=2$); step 100000 gives $1.40\cdot10^{-4}$.

**Label smoothing.** The paper states: "we employed label smoothing of value $\epsilon_{ls}=0.1$. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score." The paper gives only the value and cites Szegedy et al. [6] for the method. That paper defines label smoothing as a mixture of the one-hot target with a uniform distribution over all $V$ tokens, $(1-\epsilon)\delta_{k,\text{true}}+\epsilon/V$. The variant used in this chapter spreads $\epsilon$ over the other tokens only (a common implementation choice); it is the same family, with $\epsilon_{\text{here}}=\epsilon\,(V-1)/V$ for the same target:

$$
\begin{aligned}
y^{\text{smooth}}_k&=\begin{cases}1-\epsilon & k=\text{true}\\ \epsilon/(V-1)& k\ne\text{true}\end{cases}\\
\mathcal L&=-\sum_k y^{\text{smooth}}_k\log p_k .
\end{aligned}
$$

- **Reading it:** the model is no longer rewarded for pushing the true token's probability to 1; the best it can do is $0.9$, so logits stop growing without bound.
- **In numbers (5-word toy vocabulary, true token 3).** With probabilities $p=(0.137,0.102,0.616,0.062,0.083)$ the hard loss is $-\ln0.616=0.485$; the smoothed target is $(0.025,0.025,0.9,0.025,0.025)$ and the smoothed loss is $0.675$. At the optimum $p=$ target the loss is the target's entropy, $0.464$, not 0. For a 37,000-word vocabulary the floor is about $1.38$ nats (perplexity $e^{1.38}\approx4.0$), which is why the paper says it hurts perplexity. Dropout 0.1 on sub-layer outputs and on the embedding sums completes the regularization.

## Derive it step by step

### Why divide by $\sqrt{d_k}$

The paper explains this in a footnote [1]: if the components of $q$ and $k$ are independent random variables with mean 0 and variance 1, then $q\cdot k$ has mean 0 and variance $d_k$. Every step:

1. Write the dot product: $q\cdot k=\sum_{i=1}^{d_k}q_ik_i$.
2. **Mean of one term.** $q_i$ and $k_i$ are independent, so $\mathbb E[q_ik_i]=\mathbb E[q_i]\,\mathbb E[k_i]=0\cdot0=0$.
3. **Variance of one term.** $\mathrm{Var}(q_ik_i)=\mathbb E[q_i^2k_i^2]-(\mathbb E[q_ik_i])^2$. By independence $\mathbb E[q_i^2k_i^2]=\mathbb E[q_i^2]\,\mathbb E[k_i^2]=1\cdot1=1$ (for a mean-0 variable $\mathbb E[X^2]=\mathrm{Var}(X)=1$). So $\mathrm{Var}(q_ik_i)=1-0=1$.
4. **Variance of the sum.** The terms are independent across $i$, so variances add: $\mathrm{Var}(q\cdot k)=\sum_i1=d_k$.
5. **Standard deviation.** $\sqrt{d_k}$. For $d_k=64$ a typical score is of size 8; for $d_k=512$ it is about 22.6.
6. **Rescale.** For any constant $c$, $\mathrm{Var}(X/c)=\mathrm{Var}(X)/c^2$. With $c=\sqrt{d_k}$: $\mathrm{Var}\!\big(\tfrac{q\cdot k}{\sqrt{d_k}}\big)=d_k/d_k=1$.
7. **Why large scores are bad.** The softmax derivative is $\partial p_i/\partial s_j=p_i(\delta_{ij}-p_j)$. When one score dominates by a margin of 8 or more, one weight is near 1 and the others near 0, and every entry $p_i(\delta_{ij}-p_j)$ is near 0. Gradient flow stops. This is the paper's remark that large dot products push "the softmax function into regions where it has extremely small gradients".

**In numbers.** Take three scores $(16,8,0)$, the typical spread for $d_k=64$ without scaling. Softmax gives $(0.99966,\,0.000335,\,0.0000001)$, and the largest diagonal derivative $p_1(1-p_1)=0.000335$. After dividing by 8 the scores are $(2,1,0)$ and the weights $(0.665,0.245,0.090)$, with $p_1(1-p_1)=0.223$, about 660 times larger. The script confirms the variance claim by simulation: for $d_k=4,64,512$ the empirical variance of $q\cdot k$ is $4.00,\,63.8,\,510.9$ and after scaling $0.999,\,0.997,\,0.998$. With 8 random keys in 512 dimensions the unscaled softmax put 0.9996 of its weight on a single key (entropy 0.004 of a possible 2.08), the scaled one 0.34 on the largest (entropy 1.80).

### Why the sinusoids give relative positions

The paper hypothesizes [1] that the encoding lets the model attend by relative position because "for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$". Proof for one pair with frequency $\omega=1/10000^{2i/d_{\text{model}}}$:

1. Start from the pair $(\sin\omega p,\;\cos\omega p)$ at position $p$.
2. Use the angle-addition formulas: $\sin(\omega p+\omega k)=\sin\omega p\cos\omega k+\cos\omega p\sin\omega k$ and $\cos(\omega p+\omega k)=\cos\omega p\cos\omega k-\sin\omega p\sin\omega k$.
3. Write this as a matrix times the pair:
$$
\begin{pmatrix}\sin\omega(p+k)\\ \cos\omega(p+k)\end{pmatrix}=
\begin{pmatrix}\cos\omega k&\sin\omega k\\ -\sin\omega k&\cos\omega k\end{pmatrix}
\begin{pmatrix}\sin\omega p\\ \cos\omega p\end{pmatrix}.
$$
4. The matrix depends only on the offset $k$ (and the fixed $\omega$), not on $p$. Stack the blocks for all $i$: a single block-diagonal matrix $R_k$ with $PE_{p+k}=R_kPE_p$.

**In numbers.** For $\omega=1$, $k=1$: $\sin(p+1)=\sin p\cos1+\cos p\sin1$. At $p=1$: $0.8415\cdot0.5403+0.5403\cdot0.8415=0.9093=\sin2$. Correct. Also $PE_p\cdot PE_p=d_{\text{model}}/2$ for any $p$ (each pair contributes $\sin^2+\cos^2=1$): for $d_{\text{model}}=8$ it is 4, and the dot product between positions falls to $3.54$ at distance 1, $1.96$ at distance 3 and $1.70$ at distance 10 in the script: nearby positions look similar, far ones less so.

### Try to reconstruct it yourself

Without scrolling up, answer: (a) a head has $d_k=16$ instead of 64; by what factor should the scores be divided, and what is the variance of the unscaled scores? (b) For the decoder, which tensor supplies the *queries* in cross-attention and which supplies the *keys*? (c) Why does masking use $-\infty$ rather than 0?

<details><summary>Show the answer</summary>

(a) The variance is $d_k=16$ and the divisor is $\sqrt{16}=4$. (b) Queries come from the decoder (output of the masked self-attention sub-layer); keys and values come from the encoder output $z$. (c) A score of 0 still gives weight $e^0/\sum$, a positive weight. Only $e^{-\infty}=0$ makes the weight exactly zero, so no information leaks from future positions.

</details>

## A tiny worked example by hand

Use the 3-token example from above with a causal mask, as in the decoder. Scores divided by $\sqrt2$:

$$
\frac{QK^\top}{\sqrt2}=\begin{pmatrix}0.707&0&0.707\\0&0.707&0.707\\0.707&0.707&1.414\end{pmatrix}
\ \xrightarrow{\ \text{mask}\ }\
\begin{pmatrix}0.707&-\infty&-\infty\\0&0.707&-\infty\\0.707&0.707&1.414\end{pmatrix}.
$$

Row 2: $e^0=1$, $e^{0.707}=2.028$, sum $3.028$, weights $(0.330,0.670,0)$; output $0.330\cdot(1,0)+0.670\cdot(0,2)=(0.330,1.340)$. Row 3 is unaffected by the mask because it is the last row: weights $(0.248,0.248,0.503)$ and output $(1.759,2.007)$. The decoded rows differ from the unmasked version only where a position previously saw the future, and the script's real forward pass confirms it: changing the last decoder input token changes the last row's logits by 0.69 and the earlier rows by exactly 0.0.

## What actually changed vs. before

| Aspect | Recurrent / convolutional seq2seq | Transformer (this paper) |
|---|---|---|
| Sequential steps per layer | $O(n)$ for RNN | $O(1)$ |
| Path length between two positions | $O(n)$ RNN, $O(\log_kn)$ dilated conv | $O(1)$ |
| Per-layer cost | $O(nd^2)$ RNN | $O(n^2d)$ - cheaper when $n<d$ |
| Order information | built in by the recurrence | added by positional encoding |
| Training cost EN-DE (paper Table 2) | ConvS2S $9.6\cdot10^{18}$, GNMT+RL $2.3\cdot10^{19}$ FLOPs | base $3.3\cdot10^{18}$, big $2.3\cdot10^{19}$ |
| BLEU, WMT14 EN-DE | best single/ensemble below 26.4 | 27.3 (base), 28.4 (big) |

The paper's base model has about 65M parameters (Table 3 of [1]) and was trained for 100,000 steps of about 0.4 s on 8 NVIDIA P100 GPUs, i.e. 12 hours; each batch held roughly 25,000 source and 25,000 target tokens. The big model ($d_{\text{model}}=1024$, $d_{ff}=4096$, $h=16$, 213M parameters) took 300,000 steps of 1.0 s, 3.5 days. The paper's FLOP estimate multiplies training time, number of GPUs and 9.5 TFLOPS per P100: $12\cdot3600\cdot8\cdot9.5\cdot10^{12}=3.3\cdot10^{18}$ and $3.5\cdot24\cdot3600\cdot8\cdot9.5\cdot10^{12}=2.3\cdot10^{19}$, which reproduces Table 2 (script).

**A note on a paper inconsistency.** The abstract and Table 2 of [1] give 41.8 BLEU for the big model on English-French, while one sentence in section 6.1 says 41.0. I quote the abstract and table value and flag the sentence as an inconsistency in the text of the published version I read (v7).

## Run it yourself

```
python3 book/code/ch60_transformer.py
```

The script (numpy only, about a second) does six things:

1. checks $\mathrm{Var}(q\cdot k)=d_k$ by simulation and shows softmax saturation without scaling;
2. reproduces the hand-computed 3-token attention above, with and without the mask;
3. builds the sinusoidal encoding and verifies the rotation property;
4. prints the learning-rate schedule and the label-smoothing numbers;
5. counts parameters (about 63.1M for the base model by my count against the paper's reported 65M, and 214.2M against 213M for the big model; the paper does not itemise its count, so I cannot say where the small gap comes from) and re-derives the FLOP estimates;
6. runs a **tiny encoder-decoder** (2+2 layers, $d_{\text{model}}=8$, 2 heads, $d_{ff}=16$) with shape asserts, and verifies that the causal mask leaks nothing, that running the decoder on every prefix reproduces the full run, that cross-attention weights have shape $(h,m,n)$, and that the encoder is permutation-equivariant without positional encodings and not with them.

## Why it matters / what to remember

- Attention connects every pair of positions in one step and runs in parallel, which is what made very large training runs practical.
- The three roles of an attention layer: encoder self-attention (no mask), decoder masked self-attention (causal), and cross-attention (queries from decoder, keys and values from encoder).
- $1/\sqrt{d_k}$ is a variance fix: unscaled dot products have variance $d_k$ and push the softmax into its flat regions.
- Order is not built in; it is injected by adding position vectors, and sinusoids make a shift a linear map.
- Residual plus LayerNorm around every sub-layer, and a constant width of 512, are what let the stack be deep and stable.

## Common misunderstandings

- **"Attention weights explain the model."** They show where information is routed in one head of one layer; the paper itself says only that heads "appear to exhibit behavior related to the syntactic and semantic structure". They are not a complete explanation.
- **"The decoder cannot be trained in parallel."** It can: with teacher forcing and the causal mask all target positions are computed in one pass. Only generation at test time is sequential.
- **"Multi-head attention has more parameters than single-head."** Not here: $d_k=d_{\text{model}}/h$, so the parameter count is the same.
- **"The Transformer has no recurrence, so it has no notion of order."** It has one, through positional encodings and the causal mask.
- **"Modern LLMs are this model."** Modern LLMs are decoder-only, normalize before the sub-layer, use other position schemes and gated feed-forward networks (Chapter 61).

## Check your understanding

**1. Variance.** The query and key have $d_k=256$ independent standard-normal components. What are the mean and standard deviation of $q\cdot k$, and of $q\cdot k/\sqrt{d_k}$?

<details><summary>Show solution</summary>

Mean 0 in both cases. Variance of $q\cdot k$ is $d_k=256$, so the standard deviation is 16. After dividing by $\sqrt{256}=16$ the variance is $256/256=1$ and the standard deviation 1.

</details>

**2. Softmax with and without scaling.** Scores for three keys are $(12,4,0)$ with $d_k=16$. Compute the weights unscaled and scaled.

<details><summary>Show solution</summary>

Unscaled: $e^{12}=162755$, $e^4=54.6$, $e^0=1$; sum $162810.6$; weights $(0.99966,\,0.00034,\,0.000006)$. Scaled by $1/4$: $(3,1,0)$; $e^3=20.09$, $e^1=2.718$, $1$; sum $23.80$; weights $(0.844,\,0.114,\,0.042)$. The scaled weights still carry information about the second and third keys.

</details>

**3. Causal mask.** A decoder has $m=4$ target tokens. How many of the 16 entries of one head's attention weight matrix are exactly zero, and what is the shape of the cross-attention weight matrix for a 6-token source?

<details><summary>Show solution</summary>

The strict upper triangle: $4\cdot3/2=6$ entries are 0. The cross-attention matrix has one row per target position and one column per source position: $(4,6)$ per head, and it is not masked.

</details>

**4. Parameters in one block.** For the base model compute the weights in one encoder layer (ignore biases and LayerNorm) and in one decoder layer.

<details><summary>Show solution</summary>

Encoder layer: attention $4\cdot512^2=1{,}048{,}576$ plus FFN $2\cdot512\cdot2048=2{,}097{,}152$, total $3{,}145{,}728$. Decoder layer: two attention blocks plus the FFN, $2{,}097{,}152+2{,}097{,}152=4{,}194{,}304$. Six of each give $18.9$M and $25.2$M; the shared 37,000-word embedding adds $18.9$M, so about $63$M, near the paper's reported 65M.

</details>

**5. Learning rate.** For $d_{\text{model}}=512$ and 4000 warmup steps, at what step is the learning rate half of its peak value after the peak?

<details><summary>Show solution</summary>

After warmup the rate is proportional to $\mathrm{step}^{-0.5}$; it halves when the step quadruples: $4\cdot4000=16000$. (Script: $3.49\cdot10^{-4}$ versus the peak $6.99\cdot10^{-4}$.)

</details>

**6. Positional encoding.** Show that $PE_{pos}\cdot PE_{pos}=d_{\text{model}}/2$.

<details><summary>Show solution</summary>

The vector consists of $d_{\text{model}}/2$ pairs $(\sin\theta,\cos\theta)$; each pair contributes $\sin^2\theta+\cos^2\theta=1$ to the squared norm, giving $d_{\text{model}}/2$ in total (for $d_{\text{model}}=512$ that is 256).

</details>

## Source papers

- arXiv 1706.03762, "Attention Is All You Need", Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin (Google Brain, Google Research, University of Toronto). First submitted 12 Jun 2017; the text read here is version v7 (2 Aug 2023). All quoted equations are from sections 3.2, 3.3, 3.5, 5.3 and 5.4; hyperparameters from sections 3.1, 3.2.2, 3.3, 5 and Table 3.
- Not independently verified: the cause of the small gap between my parameter count and the reported 65M, and the stated reason for warmup.

Reading order: Figure 1 and section 3.1, then 3.2.1 with the footnote, then 3.2.2, then 3.5, then Table 1 in section 4, then the training section 5, and only then Table 3 (the ablations).

## What's next

Chapter 61, **The Modern LLM, Layer by Layer (Llama 3)**, takes this block and shows exactly what changed seven years later: no encoder, normalization before the sub-layer, grouped-query attention, rotary positions and a gated feed-forward network.

## References

[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. arXiv:1706.03762 (v1 12 Jun 2017; v7 2 Aug 2023 read). <https://arxiv.org/abs/1706.03762>

[2] Bahdanau, D., Cho, K., Bengio, Y. (2014). Neural Machine Translation by Jointly Learning to Align and Translate. arXiv:1409.0473 (v1 1 Sep 2014; published at ICLR 2015). <https://arxiv.org/abs/1409.0473>

[3] He, K., Zhang, X., Ren, S., Sun, J. (2015). Deep Residual Learning for Image Recognition. arXiv:1512.03385. <https://arxiv.org/abs/1512.03385>

[4] Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450. <https://arxiv.org/abs/1607.06450>

[5] Kingma, D. P., Ba, J. (2014). Adam: A Method for Stochastic Optimization. arXiv:1412.6980 (v1 22 Dec 2014). <https://arxiv.org/abs/1412.6980>

[6] Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2015). Rethinking the Inception Architecture for Computer Vision. arXiv:1512.00567 (Section 7, label-smoothing regularization). <https://arxiv.org/abs/1512.00567>
