# Chapter 63: RoPE and Long Context - Rotating Positions (RoFormer, Position Interpolation, YaRN)

## ELI5 (the one-minute version)

Imagine every word in a sentence wears a watch with many hands. The first hand ticks very fast, the second a bit slower, and the last one is so slow that over a whole page it barely moves. The watch of word number 1 shows one set of times, the watch of word number 2 a slightly later set, and so on. If you want to know how far apart two words are, you do not need to know what time each watch shows. You only need to compare the two watches: the fast hands tell you a small difference between the words, the slow hands a big one.

That is **RoPE** (rotary position embedding). Each word's "question" and "answer tag" (the query and the key of attention) are turned like watch hands by an angle that grows with the word's position. When a question meets an answer tag, the match score depends only on how far the two hands have turned apart, which is the distance between the two words.

A model trained on 2,000-word pages has only ever seen the watches go to a certain time. Show it a 10,000-word page and the slow hands reach times it has never seen, and the model gets confused. There are two repairs. **Position interpolation** says "squeeze the watches": run all of them slower so that a long page ends at the time a short page used to end. **YaRN** says "squeeze only the slow hands, leave the fast hands alone, and turn the volume of the match up a little".

**What problem did the authors have?** A model that cannot read past the length it was trained on is useless for long documents, and retraining from scratch at long length is far too expensive.

## Where the analogy breaks

The watch picture gets right that many speeds give you both fine and coarse distances, and that squeezing time keeps the model inside the times it knows. What it hides: the "watches" are rotations in many separate 2D planes inside one vector, not hands on one dial; a watch also shows time of day, but the score uses only the difference of two watch readings; and the repair is not free. Squeezing every watch makes neighbouring words look more alike (their hands differ by less), which is exactly the problem YaRN's refinement targets. Finally, words do not literally forget distant words because slow hands turn slowly; the paper's decay argument is about an upper bound on a sum, not a guarantee.

## What you need first

- **Dot products and rotation matrices** (Chapter 19): a rotation keeps lengths and turns directions; transposing it turns it back.
- **Attention as query-key matching** (Chapter 29): the score is $q^{\top}k$, and RoPE changes only $q$ and $k$.
- **Sines and cosines** (school trigonometry): $\cos(a-b)=\cos a\cos b+\sin a\sin b$ and the angle-addition formulas.
- **The KV cache** (Chapter 62): cached keys depend on whether rotation was applied before or after caching.
- **Decoupled RoPE in MLA** (Chapter 52): shows what happens when position-dependent rotation collides with another trick.
- **Complex numbers, only a little**: a point $(x,y)$ on a plane is the number $x+iy$; multiplying by $e^{i\varphi}$ rotates it by $\varphi$.

## The backstory

Transformers (Chapter 29) treat their input as a set; without extra help "dog bites man" and "man bites dog" look identical. The original fix added a position vector to each token. The RoFormer paper (arXiv 2104.09864 [1]) reviews those *additive* approaches and proposes a *multiplicative* one: "In contrast to the additive nature of position embedding method adopted in the previous works ... our approach is multiplicative." [1] Its stated goal is that the inner product of query and key should depend on position only through the relative offset [1].

RoPE became the default position scheme of open models. The Position Interpolation paper (arXiv 2306.15595 [2]) starts from LLaMA, whose "inputs ... must be fewer than 2048 tokens", and points out that fine-tuning such a model on longer sequences adapts "very slowly": after more than 10,000 batches the effective window only moved from 2048 to 2560 [2]. They also state that directly extending RoPE gives perplexity "$>10^{3}$, comparable to untrained models" [2].

The YaRN paper (arXiv 2309.00071 [3]) observes that position interpolation "stretches all RoPE dimensions equally", that this removes high-frequency information, and that earlier fine-tunes "were only able to achieve a scaling factor of roughly $s=8$ before the LLM's outputs starts to degrade" [3]. YaRN is the recipe that came out of this line of work, and it extended Llama 2 to 128k tokens [3].

## The core idea in plain words

**RoPE.** Take the query vector of one attention head and cut it into consecutive pairs of numbers: $(q_0,q_1),(q_2,q_3),\dots$. Each pair is a point on a plane. Turn the $j$-th pair by the angle $m\,\theta_j$, where $m$ is the position of the token and $\theta_j$ is a fixed speed that gets smaller with $j$. Do the same for the key at position $n$, turning by $n\,\theta_j$. Then take the usual dot product.

```
query at m=3         key at n=1          (one 2D pair, theta = 1 rad per token)

   ^ y                  ^ y
   |  q rotated by 3     |   k rotated by 1
   | /                   |  /
---+------> x         ---+------> x

angle between them stays (3 - 1) * theta = 2 rad,
whatever absolute positions (m, n) are used.
```

**Why it breaks for long input.** The slow pairs never finish a lap during training. If the trained window is $L$, a pair with wavelength above $L$ only ever shows a small slice of angles. Beyond $L$ it reaches angles never seen. The fast pairs just keep going round; they wrap and look familiar.

**Position Interpolation (PI).** Divide every position by the stretch factor $s=L'/L$ before applying RoPE. Position $4095$ in a $L=2048\to L'=4096$ extension is treated like position $2047.5$.

**YaRN.** Treat each pair according to how many laps it makes inside the trained window: leave fast pairs alone, stretch slow ones fully, blend in between ("NTK-by-parts"), and add a small temperature on the softmax.

## The full picture: two diagrams, then a layer-by-layer walk

First, what RoPE does to one query-key pair.

{{diagram:63_rope_rotation|RoPE for one head: the query at position m and the key at position n are rotated pair by pair with different frequencies, then the ordinary dot product gives a score that depends only on n - m. Tap any block.}}

**Walking through the diagram, layer by layer**

1. **Query and key vectors.** After the usual projections, $\mathbf q_m$ and $\mathbf k_n$ each have $d$ numbers (the head dimension, $d=128$ for the LLaMA 7B model in the PI paper). They are read as $d/2$ pairs. RoPE is applied to queries and keys in every layer and never to values.
2. **Frequencies $\theta_i$.** A fixed table of $d/2$ speeds, $\theta_i=10000^{-2i/d}$. Nothing here is learned. Pair 0 turns at 1 radian per token, pair 32 at 0.01, the last pair at about $1.15\times10^{-4}$.
3. **Rotate pair 0 (fast clock).** The query pair is turned by $m\theta_0$, the key pair by $n\theta_0$. Lengths stay the same. A neighbouring token (position $m+1$) is already 1 radian away, so this pair separates close tokens.
4. **Rotate a middle pair.** The same operation with a slower speed: pair 32 needs about 628 tokens for a full turn.
5. **Rotate the last pair (very slow clock).** It needs about 54,410 tokens per turn, so inside 2048 tokens it turns only 0.038 of a circle. It tells far-apart tokens apart, but, never completing a lap, it also behaves like an absolute position label.
6. **Dot product inside each pair.** For two rotated 2D vectors, the dot product depends only on the difference of the two rotation angles, $(n-m)\theta_i$ (derived below).
7. **Sum over pairs.** Adding all pair contributions is the ordinary dot product of the two rotated vectors. The result depends on the content of the two tokens and on $n-m$.
8. **Softmax.** Standard scaled softmax and weighted average of values. RoPE touched nothing else.

**How the pieces fit together.** Follow one score. Token 3 asks, token 1 answers. Their vectors are each cut into 64 pairs. In pair $j$ the query is turned by $3\theta_j$ and the key by $1\theta_j$. The pair's contribution to the score depends on the 2-token gap times $\theta_j$. All 64 contributions are summed, and softmax turns scores into weights. If both tokens were moved 100 places later, every angle would change but the gaps would not, so the score is identical.

Second, how the three long-context repairs treat the pairs.

{{diagram:63_rope_extension|Each box is a group of RoPE pairs, ordered from fastest to slowest rotation. Rows show what each method does to the angle per token. Tap a row for the formula and a worked number.}}

**Walking through the diagram, layer by layer**

1. **The wavelength axis.** Each pair has a wavelength $\lambda_i=2\pi/\theta_i$ (tokens per full turn) and $r_i=L/\lambda_i$ laps inside the trained window. High frequency means many laps; low frequency means less than one lap. For $d=128$, $L=2048$: 23 of 64 pairs have $\lambda>2048$ and 17 pairs do at least 32 laps.
2. **Direct extrapolation.** Just feed longer text. Fast pairs wrap around and stay inside familiar angles; slow pairs enter angles never seen in training (shown in red).
3. **Position Interpolation.** Divide all positions by $s$. Everything comes back to familiar angles, at the cost of making neighbours look closer. Needs a short fine-tune.
4. **NTK-aware interpolation.** Enlarge the base so the slowest pair is divided by exactly $s$ and the fastest is untouched, with a smooth change in between. The paper remarks that some dimensions end up slightly extrapolated and the right base must be found empirically.
5. **NTK-by-parts.** Decide per pair using $r$: no change if $r>\beta$, divide by $s$ if $r<\alpha$, linear blend in between. For Llama the paper used $\alpha=1,\beta=32$.
6. **Attention temperature.** Scale queries and keys by $\sqrt{1/t}=0.1\ln s+1$ so the logits are multiplied by $1/t$. Together with NTK-by-parts this is what the paper calls YaRN.
7. **Dynamic scaling (optional).** At inference, set $s=\max(1,l'/L)$ from the current length so short prompts are unaffected and long ones degrade gracefully.
8. **Extended-context model.** Same architecture, only different rotary tables, plus a brief fine-tune.

**How the pieces fit together.** To extend a model trained with window $L=2048$ to $L'=32768$, set $s=16$. For each of the 64 pairs compute $r_i$. The 17 fastest pairs stay as they are, the 23 slowest are divided by 16, and the 24 in between are blended. Multiply the rotary tables by 1.2773 so that $q$ and $k$ are scaled up. Fine-tune for a few hundred steps on long text. At run time nothing is slower, because the tables are simply different numbers.

## The math, simplified

### RoPE in 2D and in $d$ dimensions

The paper's two-dimensional solution (Equations 12-13) and general form (Equations 14-16) [1], in the paper's notation:

$$\begin{aligned}
f_{\{q,k\}}(\mathbf x_m,m)&=\begin{pmatrix}\cos m\theta&-\sin m\theta\\ \sin m\theta&\cos m\theta\end{pmatrix}\mathbf W_{\{q,k\}}\mathbf x_m \qquad(d=2)\\[4pt]
f_{\{q,k\}}(\mathbf x_m,m)&=\mathbf R^{d}_{\Theta,m}\,\mathbf W_{\{q,k\}}\mathbf x_m,\qquad \Theta=\{\theta_i=10000^{-2(i-1)/d},\ i=1,\dots,d/2\}
\end{aligned}$$

where $\mathbf R^{d}_{\Theta,m}$ is block-diagonal with $d/2$ rotation blocks of angle $m\theta_i$.

**Reading it like a sentence:**

- $\mathbf W_q\mathbf x_m$ is the ordinary query; RoPE then rotates it by an angle proportional to the position $m$.
- A rotation does not change the length of a vector, so the size of every query and key is unchanged (the paper notes that $\mathbf R$ is orthogonal, "which ensures stability" [1]).
- $\theta_i$ decreases geometrically with $i$: fast clocks first, slow ones last. Without a spread of speeds you would encode only one scale of distance.
- Shapes: $\mathbf x_m\in\mathbb R^{d_{\text{model}}}$, $\mathbf W\in\mathbb R^{d\times d_{\text{model}}}$, $\mathbf R^d_{\Theta,m}\in\mathbb R^{d\times d}$ and the product is in $\mathbb R^{d}$. In practice one never builds the $d\times d$ matrix; each pair is rotated with a cosine and a sine.

**In numbers.** Toy, $d=4$: $\theta_0=1,\ \theta_1=10000^{-2/4}=0.01$. Take $\mathbf q=(1,0,1,0)$ at position $m=3$. Pair 0 is $(1,0)$ turned by $3\cdot1=3$ rad: $(\cos3,\sin3)=(-0.990,0.141)$. Pair 1 is $(1,0)$ turned by $0.03$ rad: $(0.9996,0.0300)$. Rotated query: $(-0.990,0.141,0.9996,0.030)$, same length $\sqrt2$ as before. Real scale (PI paper's LLaMA 7B head, $d=128$): 64 pairs; pair 0 turns at 1 rad/token, so in a 2048-token window it makes $2048/(2\pi)=326$ laps, while pair 63 ($\theta=1.15\times10^{-4}$) makes $0.038$ laps. In plain words: pair 0 is a ruler marked in single tokens, pair 63 a ruler marked in tens of thousands of tokens.

### Why the score depends only on $n-m$

Take any two vectors $\mathbf a,\mathbf b$ in a pair (that is $\mathbf W_q\mathbf x_m$ and $\mathbf W_k\mathbf x_n$ restricted to that pair). Write $R(\varphi)$ for the 2D rotation by $\varphi$. Then

$$\big\langle R(m\theta)\mathbf a,\;R(n\theta)\mathbf b\big\rangle=\mathbf a^{\top}R(m\theta)^{\top}R(n\theta)\,\mathbf b=\mathbf a^{\top}R\big((n-m)\theta\big)\mathbf b .$$

In the whole vector this is the paper's Equation 16: $\mathbf q_m^{\top}\mathbf k_n=\mathbf x_m^{\top}\mathbf W_q^{\top}\mathbf R^{d}_{\Theta,n-m}\mathbf W_k\mathbf x_n$.

**Reading it like a sentence:**

- Absolute positions $m,n$ appear separately only inside the rotations; after the product they merge into one number, $n-m$.
- Remove the rotation (set $\theta=0$) and the score is the plain content match $\mathbf a^\top\mathbf b$ with no position.
- Equivalent form used by the PI paper [2]: with $h_j=(q_{2j}+iq_{2j+1})(k_{2j}-ik_{2j+1})$, the attention logit is $a(m-n)=\operatorname{Re}\big[\sum_j h_je^{i(m-n)\theta_j}\big]$, a sum of cosines and sines of the offset.
- Shapes: each side is a 2-vector, the middle is $2\times2$, the result is one number per pair.

**In numbers.** Toy ($d=4$): $\mathbf q=(1,0,1,0)$ and $\mathbf k=(1,1,0,1)$. At $(m,n)=(3,1)$: pair 0 gives $\cos2+\sin2=-0.4161+0.9093=0.4932$ (using $\mathbf a=(1,0)$, $\mathbf b=(1,1)$, gap $2\theta_0=2$), pair 1 gives $\sin0.02=0.0200$. Total $0.5132$. At $(5,3)$, $(10,8)$ and $(102,100)$ the total is the same $0.5132$ (the script prints 0.513149 each time), because the gap $n-m=-2$ is the same. Real scale ($d=128$): shifting both positions by $1$, $10$, $1000$ or $123{,}456$ changes the score by less than $4\times10^{-11}$, which is floating-point noise. In plain words: the model can use the sentence "the word two places back" without knowing where on the page it is.

### The frequency schedule and wavelengths

$$\theta_i=b^{-2i/d},\quad b=10000,\qquad \lambda_i=\frac{2\pi}{\theta_i}=2\pi\,b^{2i/d},\qquad r_i=\frac{L}{\lambda_i}.$$

($\theta_i$ is RoFormer's schedule; $\lambda$ and $r$ are YaRN's Equations 8 and 10.)

**Reading it like a sentence:**

- $\lambda_i$ is how many tokens a pair needs for one full turn. Small $i$: tiny wavelength, big $i$: huge wavelength.
- $r_i$ is how many full turns the pair makes while reading the trained window of $L$ tokens.
- $b$ is the "base". A bigger base makes all but the first pair slower and spreads wavelengths over a wider range. Code Llama later used base 1,000,000 ("adjusted base frequency", according to the YaRN paper [3]).
- Wavelengths grow geometrically: each step of $i$ multiplies $\lambda$ by $b^{2/d}$ (for $d=128$, $b^{2/128}=1.155$).

**In numbers.** Toy ($d=8$, $b=10000$): $\theta=(1,\,0.1,\,0.01,\,0.001)$ and $\lambda=(6.3,\,62.8,\,628,\,6283)$ tokens. With $L=512$: $r=(81.5,\,8.15,\,0.815,\,0.0815)$. Real scale ($d=128$, $L=2048$): $\lambda_0=6.3$, $\lambda_{32}=628$, $\lambda_{63}=54{,}410$; 23 of 64 pairs have $\lambda>2048$ and 18 have $\lambda>4096$. In plain words: more than a third of the pairs never finish a lap during training.

### Why extrapolation fails

The PI paper [2] treats the score as a sum of $d/2$ waves: $a(s)=\operatorname{Re}\big[\sum_{j}h_je^{is\theta_j}\big]$ with $s$ the offset. During training only offsets $s\in[0,L]$ are seen. A sum of enough sines and cosines can fit any function on $[0,L]$ and do anything outside it. The paper plots a least-squares fit of random targets on $[0,2048]$: it stays within about $[-1,1]$ inside, and "out of this region it may goes beyond 8000" [2].

**Reading it like a sentence:**

- $h_j$ depends on the query and key content, which the model controls; nothing forces the sum to stay small outside the training range.
- The slow waves are the dangerous ones: they have not yet had time to "show" their behaviour inside $[0,L]$, so the fitted coefficients are poorly constrained there.
- Add a ridge penalty on $h_j$ in the fit and the extrapolation gets tame; the paper mentions this as a possible training-time fix and leaves it to future work.

**In numbers.** The script repeats the paper's experiment ($d=128$, 2048 random targets, 128 least-squares coefficients): inside $[0,2048)$ the fitted score has $|a|\le0.89$; in $[2048,4096)$ it reaches values of order $10^9$ with the plain solver I used (the size depends on the solver; the paper's figure shows values beyond 8000). With a ridge penalty the same experiment stays near 0.5 inside and 2.0 outside. At fractional positions between 25 and 75 (interpolation) the maximum is $0.45$, tame. In plain words: between two trained positions the wave is pinned down by its neighbours; beyond the last trained position nothing pins it.

### Position Interpolation

$$\mathbf f'(\mathbf x,m)=\mathbf f\!\left(\mathbf x,\ \frac{mL}{L'}\right),\qquad |a(s)-a_{\text{linear}}(s)|\le d\,\Big(\max_j|h_j|\Big)\frac{(s-s_1)(s_2-s)}{8\ln c}$$

(paper's Equations 4 and 5 [2]; $c=10000$ is the base, $s_1,s_2$ consecutive trained offsets.)

**Reading it like a sentence:**

- The first equation rescales the position before it enters RoPE; the largest relative distance goes back from $L'$ to $L$. No new parameters, no architecture change.
- The bound says: the interpolated score stays close to the straight line between two trained neighbours, with a gap controlled by the content size $\max|h_j|$ and the small number $(s-s_1)(s_2-s)\le\frac14$.
- Remove the rescaling and you must extrapolate, where the paper's comparable bound is at least 600 times larger.
- Shapes: $m$ and $L,L'$ are scalars; $s$ is a real (fractional) number, which RoPE can handle since the angle is just $s\theta$.

**In numbers.** Toy: $L=4,L'=8$ gives scale $0.5$ and positions $0,1,\dots,7$ become $0,0.5,1,\dots,3.5$: the fastest pair now separates neighbours by $0.5$ rad instead of $1$ rad. Real scale: LLaMA with $L=2048$ stretched to $L'=32768$ has $s=16$; position 32000 becomes $2000$. The bound constant: $(s-s_1)(s_2-s)\le\frac14$ gives $\frac{1}{32\ln10000}=\frac{1}{294.73}$, so the extrapolation bound (at least $2d\max|h_j|$) over the interpolation bound ($d\max|h_j|/294.73$) is at least $2\cdot294.73\approx589$, which the paper rounds to "$\sim600\times$". In plain words: the proof says the interpolated numbers can differ from a straight line by about 1/295 of the worst case, while extrapolated ones have no such leash.

The cost of the fine-tune: the paper reports that fine-tuning for up to 1000 steps was enough to reach context windows up to 32768 (from 2048) for LLaMA 7B to 65B models [2].

### NTK-aware interpolation

Spread the stretch over the dimensions by changing the base instead of the positions (YaRN paper [3], Appendix A.2):

$$b'=b\cdot s^{\frac{|D|}{|D|-2}},\qquad h(\theta_i)=b'^{\,-2i/|D|},\qquad s=\frac{L'}{L}.$$

**Reading it like a sentence:**

- $|D|$ is the head dimension (our $d$). A bigger base slows the slow pairs much more than the fast ones.
- The design goal in the paper: "The lowest frequency needs to be scaled as much as linear positional scaling and the highest frequency to stay constant." [3]
- Drop the $s^{|D|/(|D|-2)}$ factor and the base is unchanged, so nothing is stretched.

**In numbers.** Toy ($d=8,s=4$): $b'=10000\cdot4^{8/6}=63{,}496$ and the lowest pair's $\theta$ falls from $0.001$ to $2.5\times10^{-4}$, i.e. divided by 4. Real scale ($d=128,s=16$): $b'=10000\cdot16^{128/126}\approx167{,}199$; the lowest $\theta$ is divided by $16$ and pair 0 is unchanged. In plain words: the fastest hand keeps ticking exactly as before while the slowest is slowed to a sixteenth.

### NTK-by-parts and the YaRN temperature

$$\begin{aligned}
h(\theta_i)&=\big(1-\gamma(r_i)\big)\frac{\theta_i}{s}+\gamma(r_i)\,\theta_i,\qquad
\gamma(r)=\begin{cases}0,&r<\alpha\\[2pt] 1,&r>\beta\\[2pt] \dfrac{r-\alpha}{\beta-\alpha},&\text{otherwise,}\end{cases}\\[6pt]
&\operatorname{softmax}\!\Big(\frac{\mathbf q_m^{\top}\mathbf k_n}{t\sqrt{|D|}}\Big),\qquad \sqrt{1/t}=0.1\ln s+1 .
\end{aligned}$$

(paper's Equations 11, 13, 14 and 15 [3], with $g(m)=m$.)

**Reading it like a sentence:**

- $\gamma$ is a switch that slides from 0 to 1: pairs with few laps ($r<\alpha$) are fully interpolated ($\theta/s$), pairs with many laps ($r>\beta$) are left alone ($\theta$), and the pairs in between get a weighted average of the two.
- The paper's reasoning: slow pairs carry absolute position, so large offsets are out of distribution and "should always be interpolated", whereas fast pairs "only encode relative position" and "it is important to not touch" them [3].
- $\alpha=1$ and $\beta=32$ were found to work for the Llama family; they "should be tuned on a case-by-case basis" [3].
- The temperature $t$ divides the logits; implementing it by scaling $\mathbf q$ and $\mathbf k$ by $\sqrt{1/t}$ each gives the same effect with no code change and no extra cost. The constant was found by fitting the lowest-perplexity value for several $s$ on LLaMA 7B-65B without fine-tuning and also works for Llama 2.
- Remove the temperature and you have plain NTK-by-parts; remove the ramp (set $\gamma=0$) and you have PI.

**In numbers.** Toy ($d=8,L=512,s=4,\alpha=1,\beta=32$): $r=(81.5,8.15,0.815,0.0815)$ gives $\gamma=(1,\,0.2306,\,0,\,0)$ and new frequencies $\theta'=(1,\,0.0423,\,0.0025,\,0.00025)$ against $\theta=(1,0.1,0.01,0.001)$. Pair 1: $0.7694\cdot0.1/4+0.2306\cdot0.1=0.01923+0.02306=0.0423$. Real scale ($d=128,L=2048,s=16$): 17 pairs untouched, 23 divided by $16$, 24 blended; pair 24 has $r=10.3$, $\gamma=0.30$, $\theta=0.0316\to0.0109$. The temperature: $s=16$ gives $\sqrt{1/t}=0.1\ln16+1=1.2773$, logits $\times1.6314$; $s=32$ gives $1.3466$, logits $\times1.8133$. In plain words: the fastest quarter of the clock hands is unchanged, the slowest third is slowed 16-fold, and the match score is amplified by a factor of 1.63 to keep attention from being too diluted over long context.

## A tiny worked example by hand

**RoPE by hand.** $d=4$, $\theta=(1,0.01)$, query $\mathbf q=(1,0,1,0)$, key $\mathbf k=(1,1,0,1)$.

1. Pair 0 of $\mathbf q$ is $(1,0)$; of $\mathbf k$ is $(1,1)$. Pair 1: $\mathbf q\to(1,0)$, $\mathbf k\to(0,1)$.
2. At $(m,n)=(3,1)$ the angle gap in pair 0 is $(m-n)\theta_0=2$. Contribution: $(\mathbf a\cdot\mathbf b)\cos2+(a_0b_1-a_1b_0)\sin2=1\cdot(-0.4161)+1\cdot0.9093=0.4932$.
3. Pair 1: gap $0.02$. $\mathbf a\cdot\mathbf b=0$, $a_0b_1-a_1b_0=1$, so $\sin0.02=0.0200$.
4. Sum $=0.5132$. Rotate both vectors explicitly and take the dot product: $0.5131$, identical.
5. Shift to $(5,3)$: gaps are the same, so the score is $0.5132$ again.

**Interpolation by hand** (original length $L=4$, new length $L'=8$, pair with $\theta=1$). Token 6 has angle $6$ rad without interpolation; with PI it sits at position $6\cdot4/8=3$, angle $3$ rad, a value that was already used in training (position 3). Tokens 6 and 7 differ by $0.5$ rad rather than $1$ rad.

**Real-world cost/benefit** (our arithmetic from the paper's stated settings; "64k" read as 65,536). The YaRN $s=16$ fine-tune: 400 steps, global batch 64, sequences of 64k tokens, that is $400\cdot64\cdot65{,}536=1.68\times10^9$ tokens. Llama 2 was pretrained on $2.0\times10^{12}$ tokens (Table 1 of [4]), so the extension costs $0.084\%$ of the pretraining token budget. In plain words: you pay under a tenth of a percent of the original training to get a 32 times (4k to 128k) longer window. The $s=32$ model started from the $s=16$ checkpoint and trained only 200 more steps.

## Derive it step by step

### 1. The rotation identity behind RoPE

We prove $R(m\theta)^\top R(n\theta)=R((n-m)\theta)$, where $R(\varphi)=\begin{pmatrix}\cos\varphi&-\sin\varphi\\ \sin\varphi&\cos\varphi\end{pmatrix}$.

1. Transpose: $R(\varphi)^\top=\begin{pmatrix}\cos\varphi&\sin\varphi\\ -\sin\varphi&\cos\varphi\end{pmatrix}$. Because $\cos(-\varphi)=\cos\varphi$ and $\sin(-\varphi)=-\sin\varphi$, this equals $R(-\varphi)$.
2. Multiply two rotations: $R(\alpha)R(\beta)=\begin{pmatrix}\cos\alpha\cos\beta-\sin\alpha\sin\beta&-\cos\alpha\sin\beta-\sin\alpha\cos\beta\\ \sin\alpha\cos\beta+\cos\alpha\sin\beta&-\sin\alpha\sin\beta+\cos\alpha\cos\beta\end{pmatrix}$.
3. Use the angle-addition formulas $\cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta$ and $\sin(\alpha+\beta)=\sin\alpha\cos\beta+\cos\alpha\sin\beta$: the matrix is $R(\alpha+\beta)$.
4. Combine: $R(m\theta)^\top R(n\theta)=R(-m\theta)R(n\theta)=R(n\theta-m\theta)=R((n-m)\theta)$.
5. Therefore $(R(m\theta)\mathbf a)^\top(R(n\theta)\mathbf b)=\mathbf a^\top R(m\theta)^\top R(n\theta)\mathbf b=\mathbf a^\top R((n-m)\theta)\mathbf b$. Only the difference $n-m$ remains. For the whole vector, apply this inside each of the $d/2$ blocks and add: the dot product of block-diagonal vectors is the sum over blocks.
6. Expanding step 5 gives the PI paper's explicit form per pair, with $\varphi=(m-n)\theta$: $(q_{2j}k_{2j}+q_{2j+1}k_{2j+1})\cos\varphi+(q_{2j}k_{2j+1}-q_{2j+1}k_{2j})\sin\varphi$.

(Why rotations at all? The paper's derivation, Section 3.4.1, requires $\langle f_q(\mathbf x_m,m),f_k(\mathbf x_n,n)\rangle$ to depend on $n-m$ and to reduce to the plain vectors at position 0. Writing $f$ in polar form, the radial parts must not depend on position, and the angular part must grow by a constant per step, an arithmetic progression $m\theta+\gamma$. That is exactly a rotation proportional to the position.)

### 2. Where the NTK-aware base comes from

Goal: the first pair ($i=0$) unchanged, the last pair ($i=d/2-1$) divided by $s$.

1. First pair: $b'^{0}=b^{0}=1$ for any base, so it is automatically unchanged.
2. Last pair, new base: $\theta'_{d/2-1}=b'^{-(d-2)/d}$ (since $2i/d=(d-2)/d$ for $i=d/2-1$). Old: $\theta_{d/2-1}=b^{-(d-2)/d}$.
3. Require $\theta'_{d/2-1}=\theta_{d/2-1}/s$: $b'^{-(d-2)/d}=b^{-(d-2)/d}s^{-1}$.
4. Raise both sides to the power $-d/(d-2)$: $b'=b\cdot s^{d/(d-2)}$.
5. Check ($d=8,s=4$): $b'=10000\cdot4^{4/3}=63{,}496$; $\theta'_3=63{,}496^{-3/4}=2.5\times10^{-4}=0.001/4$.

### 3. The temperature trick and the bound constant

1. Scaling $\mathbf q_m\to\mathbf q_m/\sqrt t$ and $\mathbf k_n\to\mathbf k_n/\sqrt t$ gives $\mathbf q_m^\top\mathbf k_n\to\mathbf q_m^\top\mathbf k_n/t$ (two factors of $1/\sqrt t$). Hence dividing the logit by $t$ is the same as scaling both vectors by $\sqrt{1/t}$.
2. Scaling commutes with rotation (a rotation is linear), so one can multiply the stored cosine and sine tables by $\sqrt{1/t}$ once and pay nothing at inference.
3. PI bound: $(s-s_1)(s_2-s)$ with $s_2=s_1+1$ is maximised at the midpoint $s=s_1+\tfrac12$, value $\tfrac14$. Hence the bound $\le d\max|h|\cdot\frac{1/4}{8\ln c}=\frac{d\max|h|}{32\ln c}$ and $32\ln10000=294.73$.

### Try to reconstruct it yourself

A model has head dimension 8, base 10000, trained window $L=1024$. You want $L'=4096$. (a) What is $s$? (b) Compute $\theta_i$, $\lambda_i$ and $r_i$ for $i=0..3$. (c) With $\alpha=1,\beta=32$, which pairs are kept, fully interpolated or blended? (d) What is $\sqrt{1/t}$?

<details><summary>Show solution</summary>

(a) $s=4096/1024=4$. (b) $\theta=(1,0.1,0.01,0.001)$, $\lambda=2\pi/\theta=(6.28,62.8,628,6283)$, $r=1024/\lambda=(163.0,16.3,1.63,0.163)$. (c) $r=163>32$: keep. $r=16.3$: $\gamma=(16.3-1)/31=0.494$, blended, $\theta'=0.506\cdot0.1/4+0.494\cdot0.1=0.0126+0.0494=0.0620$. $r=1.63$: $\gamma=0.0203$, almost fully interpolated, $\theta'=0.9797\cdot0.0025+0.0203\cdot0.01=0.00265$. $r=0.163<1$: $\gamma=0$, $\theta'=0.00025$. (d) $0.1\ln4+1=1.1386$; logits are multiplied by $1.1386^2=1.2965$.

</details>

## What actually changed vs. before

| Method | What changes | Needs fine-tune? | Facts from the papers |
|---|---|---|---|
| Additive (sinusoidal / learned) positions | a position vector is added to the token | - | baseline that RoFormer contrasts with |
| RoPE | $\mathbf q$ and $\mathbf k$ are rotated by position | trained from scratch | RoFormer BLEU 27.5 vs 27.3 for the Transformer baseline on WMT 2014 En-De [1] |
| Direct extrapolation | nothing | no | perplexity $>10^3$ beyond the trained window (PI paper [2]) |
| Position Interpolation | positions $\times L/L'$ | yes, up to 1000 steps | 2048 to 32768 on LLaMA 7B-65B; bound about 600x smaller than extrapolation [2] |
| NTK-aware | base $b\to b'$ | works without, worse when fine-tuned | some dimensions slightly extrapolated |
| YaRN | NTK-by-parts + temperature | short fine-tune | 10x fewer tokens and 2.5x fewer steps than previous methods; Llama 2 7B/13B to 128k [3] |

YaRN's Table 1 [3] (Llama 2 7B, Proof-pile perplexity): the $s=16$ model scores $3.51$ at 8192 tokens, $2.99$ at 16384, $2.65$ at 32768 and $2.42$ at 65536, and above $10$ at 131072. The $s=32$ model scores $3.56,\,3.04,\,2.70,\,2.45$ and $2.37$ at 131072. In plain words: perplexity keeps dropping as the context grows up to the length the model was extended for, which is the sign that the model actually uses the extra context.

## Run it yourself

```
python3 book/code/ch63_rope.py
```

The script (numpy only, under a second) prints:

1. The $d=4$ hand example: the same score $0.513149$ for $(m,n)=(3,1),(5,3),(10,8),(102,100)$.
2. The relative-position check at $d=128$: shifting both positions by up to 123,456 changes the score by $3\times10^{-11}$; $R_7^\top R_{19}=R_{12}$ to $10^{-15}$; vector norms unchanged.
3. The frequency schedule: $\theta_i$, wavelengths and laps inside $L=2048$ for chosen pairs, and the count of pairs with $\lambda>2048$ (23) and $\lambda>4096$ (18).
4. The extrapolation experiment of the PI paper's Figure 2: huge values outside $[0,2048)$, small values at fractional positions, and the ridge-regularised version.
5. Position interpolation: how positions and angles compress, and the bound constant $32\ln10000=294.73$.
6. NTK-aware base ($167{,}199$ for $s=16$), the NTK-by-parts ramp for $d=128$ with $\alpha=1,\beta=32$, the temperature values for $s=2..32$, and the check that scaling $\mathbf q,\mathbf k$ by $\sqrt{1/t}$ equals dividing the logit by $t$.
7. The $d=8$ toy YaRN example and the token-cost arithmetic.

## Why it matters / what to remember

- RoPE rotates queries and keys pair by pair by angles proportional to position; the dot product then depends only on the relative offset $n-m$.
- The speeds $\theta_i=10000^{-2i/d}$ form a ladder from tiny to huge wavelengths; slow pairs never finish a lap in training.
- Running past the trained length (extrapolation) puts the slow pairs into angles never seen and perplexity explodes.
- Position Interpolation divides all positions by $s=L'/L$: safe because it interpolates, but it squeezes high-frequency detail.
- YaRN leaves fast pairs alone, interpolates slow ones, blends in between (NTK-by-parts) and adds a temperature $\sqrt{1/t}=0.1\ln s+1$; all of it lives in the rotary tables, at zero inference cost.

## Common misunderstandings

- "RoPE adds a position vector." No, it multiplies (rotates); nothing is added to the token embedding.
- "RoPE gives unlimited context because it is relative." The PI paper shows direct extrapolation fails badly, and YaRN explains why: slow pairs also carry absolute information.
- "Position Interpolation needs no training." It makes training easy (up to 1000 steps in the PI paper) but does need it. The YaRN paper [3] notes that "NTK-aware" scaling extends non-fine-tuned models much better than PI does, while fine-tuning with NTK-aware scaling gives inferior results to PI.
- "YaRN changes the attention formula." Only through $\mathbf q,\mathbf k$ scaling in the rotary tables; the paper stresses zero overhead and compatibility with FlashAttention 2 [3].
- "The numbers $\alpha=1,\beta=32$ and $0.1\ln s+1$ are universal." The paper fitted them to Llama models and says $\alpha,\beta$ should be tuned per model.

## Check your understanding

**1. Rotation by hand.** A 2D pair $(1,0)$ at position $m=2$ with $\theta=\pi/4$. Where does it end up and what is its length?

<details><summary>Show solution</summary>

Angle $m\theta=\pi/2$, so the pair becomes $(\cos\frac\pi2,\sin\frac\pi2)=(0,1)$. Length is still $1$.

</details>

**2. Relative score.** Query pair $\mathbf a=(1,0)$ and key pair $\mathbf b=(1,0)$, $\theta=0.5$. Compute the contribution at $(m,n)=(4,1)$ and $(10,7)$.

<details><summary>Show solution</summary>

$\mathbf a^\top R((n-m)\theta)\mathbf b=\cos((n-m)\theta)$ here, and $n-m=-3$ in both cases: $\cos(-1.5)=0.0707$. The two positions differ but the offsets agree, so the contribution is identical.

</details>

**3. Counting laps.** For $d=128$, which pair index has wavelength about 628 and how many laps does it make in 2048 tokens? What about 4096 tokens?

<details><summary>Show solution</summary>

$\theta_i=0.01$ at $i=32$ ($10000^{-1/2}=0.01$), $\lambda=628.3$. In 2048 tokens: $3.26$ laps; in 4096: $6.52$ laps. The same pair needs 628 tokens per lap regardless of window; only the number of laps changes.

</details>

**4. Interpolation or extrapolation?** A model trained on $L=4096$ is used on 6000 tokens. Compute the PI scale and the new index of token 6000.

<details><summary>Show solution</summary>

$s=6000/4096=1.465$ and the position fed to RoPE is $m\cdot L/L'=6000\cdot4096/6000=4096$, so the whole text lies in the range $[0,4096]$. Token 3000 becomes $3000/1.465=2048$.

</details>

**5. YaRN switch.** $d=128,L=4096,s=8$. Pair $i=40$ has $\theta=0.00316$. Find $r$ and $\gamma$ with $\alpha=1,\beta=32$ and the new $\theta'$.

<details><summary>Show solution</summary>

$\lambda=2\pi/0.003162=1987$; $r=4096/1987=2.06$; $\gamma=(2.06-1)/31=0.0343$. $\theta'=(1-0.0343)\cdot0.003162/8+0.0343\cdot0.003162=0.000382+0.000108=0.000490$, which is $0.155$ of $\theta$ (close to the full $1/8=0.125$ because $r$ is small).

</details>

## Source papers

- arXiv 2104.09864, "RoFormer: Enhanced Transformer with Rotary Position Embedding", Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu (Zhuiyi Technology). First submitted 20 Apr 2021; text read here is v5 (8 Nov 2023). Used: Sections 3.1-3.4 (Equations 11-16 and the 2D derivation) and Table 1.
- arXiv 2306.15595, "Extending Context Window of Large Language Models via Position Interpolation", Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian (Meta). First submitted 27 Jun 2023; text read is v2 (28 Jun 2023). Used: Sections 1, 2.1-2.3 (Equations 1-8, Theorem 2.1) and Appendix C code.
- arXiv 2309.00071, "YaRN: Efficient Context Window Extension of Large Language Models", Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole (Nous Research, EleutherAI, University of Geneva). First submitted 31 Aug 2023; text read is v3 (6 Feb 2026 as shown on the page). Used: Sections 2-3 (Equations 5-15), 4.1, Table 1, Appendix A.1-A.2.
- Llama 2 paper (arXiv 2307.09288 [4]), Table 1, only for the pretraining token count ($2.0$T) used in the cost example.

Reading order: PI paper Figures 1-2 first (the picture of extrapolation vs interpolation), then RoFormer Sections 3.1-3.2, then YaRN Sections 3.1-3.3.

**Not independently verified:** RoFormer's long-term decay proof (Section 3.4.3) and its other experiments beyond BLEU; the YaRN passkey-retrieval and benchmark tables; the "64k = 65,536 tokens" reading in the cost example; the ridge-regression numbers (my own experiment, not the paper's).

## What's next

Chapter 62 covers the memory side of long context: the KV cache that grows with every token and how GQA and PagedAttention fit it into GPU memory. Chapter 52 shows how Multi-head Latent Attention handles RoPE with a decoupled key. Chapter 54 explains the FlashAttention kernels that long-context models rely on.

## References

[1] Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing* 568, 127063. arXiv:2104.09864 (v5 read). <https://arxiv.org/abs/2104.09864>

[2] Chen, S., Wong, S., Chen, L., Tian, Y. (2023). Extending Context Window of Large Language Models via Position Interpolation. arXiv preprint arXiv:2306.15595. <https://arxiv.org/abs/2306.15595>

[3] Peng, B., Quesnelle, J., Fan, H., Shippole, E. (2024). YaRN: Efficient Context Window Extension of Large Language Models. *The Twelfth International Conference on Learning Representations (ICLR 2024)*. arXiv:2309.00071. <https://arxiv.org/abs/2309.00071>

[4] Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., et al. (2023). Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv preprint arXiv:2307.09288. <https://arxiv.org/abs/2307.09288>
