# Chapter 57: Speculative Decoding Explained - Draft Fast, Verify Once

## ELI5 (the one-minute version)

Picture a famous professor who writes slowly and carefully, one word at a time, and an eager student who writes fast but sometimes gets things wrong. You want the professor's exact essay, just sooner. So the student races ahead and scribbles the next five words as a guess. Then the professor looks at all five guesses at once - reading is much quicker than writing - and checks them from left to right. If the first three look like something the professor would have written, they stay. At the first word the professor would not have chosen, the professor crosses it out and writes their own word instead, and the student starts guessing again from there.

The magic is in the checking rule. It is not "does this look okay?" - it is a carefully weighted coin flip, designed so that the final essay is *exactly* what the professor alone would have produced, word for word in probability, never a student-flavored blend. When the student is right a lot, you get several words for the price of one professor look. When the student is wrong, you lose almost nothing: the professor's look still yields one good word.

**What problem did the authors have?** Large language models produce text one token at a time, and each token needs a full pass through a huge model, so generation is slow - and they wanted it faster without changing a single output probability.

## The backstory

A modern language model generates by *autoregressive sampling*: given the text so far, compute a probability distribution over the next token, sample one, append it, repeat. Each step needs the whole model's weights to be read from memory. Both papers stress that for large models this is **memory-bandwidth bound**: the chip spends its time waiting for weights to arrive rather than doing arithmetic. Chen et al. put it as a hard ceiling - model size divided by total memory bandwidth bounds the sampling speed.

That has a strange consequence: checking *several* tokens in one pass costs almost the same time as producing one, because the weights are read once either way and the arithmetic is cheap. Leviathan et al. therefore ask: can we spend spare compute to cut the number of serial passes through the big model?

Two groups arrived at the idea independently. Leviathan, Kalman and Matias (Google) posted *Fast Inference from Transformers via Speculative Decoding* on 30 Nov 2022. Chen, Borgeaud, Irving, Lespiau, Sifre and Jumper (DeepMind) posted *Accelerating Large Language Model Decoding with Speculative Sampling* on 2 Feb 2023, and say their work was "undertaken concurrently and independently." Earlier methods like block-parallel sampling or aggressive decoding worked only with greedy decoding or biased the results; the new part was an accept/reject rule that is exact for *sampling*.

## The core idea in plain words

You have two models for the same task:

- the **target** model (big, slow, the one whose output distribution you want), and
- the **draft** model (small, fast, a rough approximation).

One round does this:

```
prefix --> [draft: guess x1, x2, ..., xg  one at a time, cheap]
prefix, x1, ..., xg --> [target: score ALL positions in ONE parallel pass]
left to right: accept x1? accept x2? ...  stop at the first rejection
rejected at i: replace x_i by a sample from a "repair" distribution
all accepted : bonus token from the target's last distribution
```

Every round yields at least one token (the target's own), at most $\gamma+1$, where $\gamma$ is the number of guesses. So in the worst case you never need more target passes than ordinary decoding.

## The math, simplified

**Notation warning.** I use Leviathan et al.'s letters: $p(x)$ is the **target** distribution, $q(x)$ is the **draft** distribution, $\gamma$ is the number of guesses. Chen et al. use the *opposite* letters ($q$ = target, $p$ = draft) and call the number of guesses $K$. Everything below is the same math with the letters swapped.

### 1. The accept/reject rule

Sample a draft token $x\sim q$. Accept it with probability

$$\min\!\Big(1,\ \frac{p(x)}{q(x)}\Big)$$

If it is rejected, discard it and sample $x$ afresh from the adjusted ("residual") distribution

$$p'(x)=\operatorname{norm}\big(\max(0,\ p(x)-q(x))\big)=\frac{\max(0,\,p(x)-q(x))}{\sum_{x'}\max(0,\,p(x')-q(x'))}$$

**Reading it like a sentence:**
- $p(x)/q(x)$ - how much *more* the target likes token $x$ than the draft does. If the target likes it at least as much ($q\le p$), the ratio is $\ge1$ and the token is always kept.
- $\min(1,\cdot)$ - cap the probability at 1. If the draft over-proposes a token ($q>p$), keep it only with probability $p/q$, so it is not over-represented. Same "accept with probability = ratio" idea as the Metropolis rule in Chapter 24.
- $\max(0,p-q)$ - the tokens the draft *under*-proposes, with their shortfall. Rejection is the only way those tokens can ever make up the difference, so the repair sample must come from exactly these shortfalls.
- $\operatorname{norm}$ - divide by the total so it sums to 1. Remove the whole rejection branch and the output becomes the draft's distribution (wrong). Replace the residual by $p$ itself and the output is also wrong (shown below).

### 2. Proof that the output is exactly $p$ (general vocabulary)

Fix a prefix and let $X$ be the token this procedure returns. Following Leviathan Appendix A.1, let $\beta=\sum_x\min(p(x),q(x))$ be the probability that the draft guess is accepted (justified in the next section). Split the event $\{X=x\}$ into "accepted" and "rejected":

$$\begin{aligned}
P(X=x) &= P(\text{guess}=x,\ \text{accepted}) + P(\text{rejected},\ \text{repair}=x)
\end{aligned}$$

**Term 1 (accepted).** The draft proposes $x$ with probability $q(x)$, and it is accepted with probability $\min(1,p(x)/q(x))$:

$$P(\text{guess}=x,\ \text{accepted}) = q(x)\min\!\Big(1,\frac{p(x)}{q(x)}\Big)=\min\big(q(x),\,p(x)\big)$$

**Term 2 (rejected).** The overall rejection probability is $1-\beta$. The normalizer of the residual is

$$\sum_{x'}\max(0,p(x')-q(x'))=\sum_{x'}\big(p(x')-\min(p(x'),q(x'))\big)=1-\beta$$

because $\max(0,p-q)=p-\min(p,q)$ and $\sum p=1$. So $p'(x)=\dfrac{p(x)-\min(p(x),q(x))}{1-\beta}$, and

$$P(\text{rejected},\ \text{repair}=x)=(1-\beta)\,p'(x)=p(x)-\min\big(p(x),\,q(x)\big)$$

**Add them:**

$$P(X=x)=\min(p(x),q(x))+p(x)-\min(p(x),q(x))=p(x)\qquad\blacksquare$$

**Reading it like a sentence:**
- The first term is "the part of $p(x)$ that the draft already delivers", which is $\min(p,q)$ - the draft cannot deliver more than $q(x)$ and the rule never delivers more than $p(x)$.
- The second term is "the missing part", $p(x)-\min(p,q)=\max(0,p-q)$, delivered through the repair branch.
- The normalizer is exactly the rejection probability, so the two factors $(1-\beta)$ and $1/(1-\beta)$ cancel. That cancellation is the whole design: it is why the residual must be $\operatorname{norm}(\max(0,p-q))$ and nothing else.
- This holds for *any* $q$ with $q(x)>0$ wherever $p(x)>0$ (a draft that can never propose a token the target wants needs care in practice; in the paper's setting both are full softmax distributions). A bad draft makes more rejections, not wrong answers.

### 3. The same proof on a 3-token vocabulary

Let the vocabulary be $\{A,B,C\}$ with

$$p=(0.6,\ 0.3,\ 0.1),\qquad q=(0.2,\ 0.5,\ 0.3)$$

| token | $p$ | $q$ | accept prob $\min(1,p/q)$ | $q\cdot$accept $=\min(p,q)$ | $\max(0,p-q)$ |
|---|---|---|---|---|---|
| A | 0.6 | 0.2 | 1 | 0.2 | 0.4 |
| B | 0.3 | 0.5 | 0.6 | 0.3 | 0 |
| C | 0.1 | 0.3 | 1/3 | 0.1 | 0 |

- Total acceptance probability $\beta=0.2+0.3+0.1=0.6$, so rejection probability $=0.4$.
- Residual: $\max(0,p-q)=(0.4,0,0)$, total $0.4$ (equals $1-\beta$, as promised), so $p'=(1,0,0)$: after a rejection, *always* output A.
- Output distribution: $P(A)=0.2+0.4\cdot1=0.6$, $P(B)=0.3+0.4\cdot0=0.3$, $P(C)=0.1+0=0.1$. That is exactly $p$.

Intuition check: the draft over-proposes B and C (it says 0.5 and 0.3, the target wants 0.3 and 0.1). Rejections trim B and C down to their target shares, and the freed-up probability mass is handed to the only under-proposed token, A.

**What if we cheat?** If after a rejection we resampled from $p$ itself, the output would be $\min(p,q)+(1-\beta)p=(0.2+0.24,\ 0.3+0.12,\ 0.1+0.04)=(0.44,0.42,0.14)$. Wrong - it double counts the part of $p$ the draft already delivered. If we kept every draft token with no test, we would output $q=(0.2,0.5,0.3)$, the draft's distribution.

### 4. The acceptance rate $\beta$ and $\alpha$

Leviathan defines the acceptance rate $\beta$ for a prefix as the probability that $x\sim q$ is accepted. Then (Theorem 3.5 and Lemma 3.3 in the paper)

$$\beta=\mathbb E_{x\sim q}\min\!\Big(1,\frac{p(x)}{q(x)}\Big)=\sum_x\min\big(p(x),q(x)\big)=1-D_{LK}(p,q)$$

where $D_{LK}(p,q)=\sum_x|p(x)-M(x)|$ with $M=\tfrac12(p+q)$, which simplifies to $\tfrac12\sum_x|p(x)-q(x)|$ (the total variation distance between $p$ and $q$).

**Reading it like a sentence:**
- $\sum_x\min(p,q)$ - the overlap of the two probability bar charts.
- $D_{LK}$ - how much the two bar charts differ. $D_{LK}=0$ means $p=q$ (accept always), $D_{LK}=1$ means disjoint supports (never accept).
- In the example, $\tfrac12(0.4+0.2+0.2)=0.4$, so $\beta=0.6$.

Averaging over prefixes, $\alpha=E(\beta)$. Under the **simplifying assumption that the $\beta$'s are i.i.d.** across positions (the paper's assumption), $\alpha$ is a single number describing how good the draft is.

### 5. Expected tokens per step

Run Algorithm 1 with $\gamma$ guesses. Let $N$ be the number of tokens produced. Guess $i$ is only examined if guesses $1..i-1$ were accepted, so under the i.i.d. assumption:

$$P(N\ge n+1)=\alpha^{\,n}\quad (n=0,1,\dots,\gamma)$$

$N$ is a geometric variable capped at $\gamma+1$. Summing the tail probabilities:

$$\begin{aligned}
\mathbb E[N] &= \sum_{n=0}^{\gamma}P(N\ge n+1) = 1+\alpha+\alpha^2+\cdots+\alpha^{\gamma}\\[2pt]
&= \frac{1-\alpha^{\gamma+1}}{1-\alpha}
\end{aligned}$$

This is Equation 1 of Leviathan et al.

**Reading it like a sentence:**
- The leading $1$ is the token you always get (repair token or bonus token).
- Each $\alpha^n$ is "the chance that at least $n$ guesses in a row were good", worth one extra token.
- $\alpha\to0$: the sum is $1$ (no help, no harm). $\alpha\to1$: the sum is $\gamma+1$ (everything accepted). $\gamma\to\infty$ with $\alpha<1$: the ceiling is $1/(1-\alpha)$ (e.g. $\alpha=0.8$ gives 5).

### 6. Speedup

Let $c$ be the cost coefficient: the time of one draft call divided by the time of one target call (Definition 3.7). One round costs $\gamma c T+T$ (draft $\gamma$ times, target once, where $T$ is one target pass) and yields $\mathbb E[N]$ tokens, whereas plain decoding spends $T$ per token. So (Theorem 3.8):

$$\text{improvement factor}=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$$

**Reading it like a sentence:**
- Numerator - tokens gained per round. Denominator - the price of a round measured in "target passes": one for the target plus $\gamma c$ for the drafts.
- If drafting is free ($c=0$) the speedup is $\mathbb E[N]$. If the draft is as slow as the target ($c=1$) it is hopeless.
- Larger $\gamma$ adds tokens with diminishing returns (each term is $\alpha^n$, shrinking) but costs a constant $c$ per guess, so there is a best $\gamma$.
- Corollary 3.9: if $\alpha>c$ then some $\gamma$ gives a speedup, at least $\frac{1+\alpha}{1+c}$ (the $\gamma=1$ value).

The paper also analyzes arithmetic: the total operations rise by the factor $\frac{(1-\alpha)(\gamma\hat c+\gamma+1)}{1-\alpha^{\gamma+1}}$ (Theorem 3.11, where $\hat c$ is the ratio of arithmetic per token of draft to target), because rejected guesses waste computation. Fewer memory reads, more arithmetic - a good trade only when memory bandwidth is the bottleneck.

### 7. Chen et al.'s version

Chen et al. state the same scheme (their Algorithm 2). Draft tokens $\tilde x_t\sim p$ (draft), accept with probability $\min\big(1,\frac{q(\tilde x)}{p(\tilde x)}\big)$ (target $q$ over draft $p$), and on rejection sample from $(q-p)_+$ where $(f(x))_+=\dfrac{\max(0,f(x))}{\sum_x\max(0,f(x))}$. If all $K$ tokens are accepted, they sample an extra token from the target. Their Theorem 1 is the proof of Section 2 above with swapped letters: $P(X=x)=\min(p,q)+\max(0,q-p)=q(x)$.

## A tiny worked example by hand

Use the vocabulary and $p,q$ from above, so $\alpha=\beta=0.6$.

**One round with $\gamma=2$.** The number of tokens produced is:

| outcome | probability | tokens |
|---|---|---|
| first guess rejected | $0.4$ | 1 (repair token) |
| first accepted, second rejected | $0.6\times0.4=0.24$ | 2 |
| both accepted | $0.6\times0.6=0.36$ | 3 (two guesses + bonus) |

$\mathbb E[N]=1(0.4)+2(0.24)+3(0.36)=0.4+0.48+1.08=1.96$, and the formula gives $(1-0.6^3)/(1-0.6)=0.784/0.4=1.96$. They match.

**$\gamma=4$.** $\mathbb E[N]=1+0.6+0.36+0.216+0.1296=2.3056$, i.e. $(1-0.6^5)/0.4=2.3056$. With cost coefficient $c=0.05$: speedup $=2.3056/(1+4\times0.05)=2.3056/1.2=1.921$.

**A step in action.** Suppose the draft proposes $B$. It is accepted with probability $0.6$. Suppose instead it proposes $C$: accepted with probability $1/3$; if rejected, the repair distribution is $(1,0,0)$, so the replacement is always $A$.

## What actually changed vs. before

| | Plain autoregressive decoding | Speculative decoding |
|---|---|---|
| Target passes per token | 1 | $1/\mathbb E[N]$ on average |
| Output distribution | exact $p$ | **exact $p$** (proved above) |
| Worst case | - | one token per target pass, never more passes than plain decoding |
| Extra training | - | none (the papers use an existing smaller model as draft) |
| Arithmetic | baseline | higher (parallel scoring plus rejected guesses) |

Reported results (quoted from the papers; I did not reproduce them): Leviathan et al. report an out-of-the-box 2X-3X walltime improvement for T5-XXL (11B) against the T5X baseline with unchanged outputs, and say that in their experiments $c$ was always below $0.05$. Chen et al. report a 2-2.5x decoding speedup for Chinchilla (70B) in a distributed setup, using a 4-billion-parameter draft that samples at 1.8 ms/token versus 14.1 ms/token for Chinchilla, with matching quality metrics on XSum and HumanEval.

## Run it yourself

`book/code/ch57_speculative_decoding.py` runs four checks, all printing the numbers used here. (1) The exact 3-token algebra above, including the two "cheating" variants. (2) A Monte Carlo of the single-token rule with 200,000 draws: output frequencies match $p$ to within $0.001$ and the empirical acceptance rate matches $\alpha=0.6$. (3) The full multi-token Algorithm 1 with *context-dependent* models (two $3\times3$ Markov transition matrices, draft $Q$ and target $P$, $\gamma=3$): the empirical joint distribution of the first two generated tokens matches the target's joint $p(x_1)p(x_2\mid x_1)$ to within $0.004$ over 60,000 runs. (4) The expected tokens per round for $\gamma=1,2,3,4,5,8$ against the formula (e.g. $2.3056$ formula versus $2.3042$ simulated at $\gamma=4$), plus the speedup table and the optimal $\gamma$.

```bash
python book/code/ch57_speculative_decoding.py
```

It runs headless in about twelve seconds. Speedup table at $c=0.05$ (excerpt): for $\alpha=0.8$ the best $\gamma$ is 8, giving $3.09\times$; for $\alpha=0.6$ the best is $\gamma=4$, giving $1.92\times$; for $\alpha=0.5$, $c=0.3$ the best is $\gamma=1$, giving $1.15\times$. With $\alpha=0.1$ and $c=0.2$ the factor at $\gamma=1$ is $0.917$ - a slowdown, as Corollary 3.9 ($\alpha\le c$) predicts.

## Why it matters / what to remember

- **Same distribution, fewer big passes.** The rule $\min(1,p/q)$ plus the residual $\operatorname{norm}(\max(0,p-q))$ makes the output *exactly* the target distribution for any draft.
- **The proof is two lines of algebra** once you notice that the residual's normalizer equals the rejection probability $1-\beta$.
- **Acceptance rate is overlap**: $\alpha=\sum\min(p,q)=1-$total variation distance. Better drafts mean larger $\alpha$.
- **Expected tokens per round is a geometric sum**, $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$, and the speedup divides it by $\gamma c+1$.
- **It only pays off when the target is memory-bound, spare compute exists, and the draft is much cheaper** ($c$ small) **and decent** ($\alpha$ well above $c$).

## Common misunderstandings

- "It is an approximation that trades quality for speed." No - the output distribution is exactly the target's. A bad draft only costs speed.
- "The draft model's text appears in the output." Only tokens that pass the test do, and they are then indistinguishable in distribution from target samples.
- "More guesses are always better." Each extra guess costs $c$ and is accepted with probability $\alpha^n$ shrinking in $n$; there is an optimal $\gamma$.
- "If a token is rejected we just resample from $p$." That is wrong (it gives $(0.44,0.42,0.14)$ in our example); the repair must come from $\operatorname{norm}(\max(0,p-q))$.
- "The i.i.d. acceptance formula is exact for real models." It is the paper's simplifying assumption; real acceptance varies by position and context, which is why the papers measure the realized speedup.

## Check your understanding

### Exercise 1 - Acceptance probabilities

With $p=(0.5,0.3,0.2)$ and $q=(0.25,0.25,0.5)$ compute the accept probability of each token and $\alpha$.

<details><summary>Show solution</summary>

Accept probabilities $\min(1,p/q)$: $\min(1,2)=1$; $\min(1,1.2)=1$; $\min(1,0.4)=0.4$. Overlap $\sum\min(p,q)=0.25+0.25+0.2=0.7$, so $\alpha=0.7$. Check via total variation: $\tfrac12(0.25+0.05+0.3)=0.3$, and $1-0.3=0.7$.

</details>

### Exercise 2 - The residual distribution

For the $p,q$ of Exercise 1, find the residual $p'=\operatorname{norm}(\max(0,p-q))$ and verify the output distribution equals $p$.

<details><summary>Show solution</summary>

$\max(0,p-q)=(0.25,\,0.05,\,0)$, sum $0.3=1-\alpha$, so $p'=(0.8333,\,0.1667,\,0)$. Output $=\min(p,q)+0.3\,p'=(0.25+0.25,\ 0.25+0.05,\ 0.2+0)=(0.5,0.3,0.2)=p$. 

</details>

### Exercise 3 - Expected tokens

With $\alpha=0.7$ and $\gamma=3$, compute the expected number of tokens per round, and then the speedup if $c=0.1$.

<details><summary>Show solution</summary>

$\mathbb E[N]=1+0.7+0.49+0.343=2.533$; formula: $(1-0.7^4)/0.3=(1-0.2401)/0.3=2.533$. Speedup $=2.533/(1+3\times0.1)=2.533/1.3=1.948$.

</details>

### Exercise 4 - When does it help?

If $\alpha=0.2$ and $c=0.3$, can speculative decoding speed things up? Use Corollary 3.9.

<details><summary>Show solution</summary>

No. The condition is $\alpha>c$, and here $0.2<0.3$. Check the best case $\gamma=1$: $\frac{1+\alpha}{1+c}=1.2/1.3=0.923<1$, and larger $\gamma$ is no better, so it is a slowdown.

</details>

### Exercise 5 - A broken variant

Suppose someone accepts a draft token with probability $\min(1,p(x)/q(x))$ but, upon rejection, samples from $q$ again. What distribution does it give for $p=(0.6,0.3,0.1)$, $q=(0.2,0.5,0.3)$?

<details><summary>Show solution</summary>

Accepted mass is $\min(p,q)=(0.2,0.3,0.1)$ and the rejection probability is $0.4$, so the output is $(0.2,0.3,0.1)+0.4\,q=(0.28,\ 0.5,\ 0.22)$. That is not $p$; the rejection branch must supply $\max(0,p-q)$, which is concentrated on token A.

</details>

### Exercise 6 - Why is one guess enough to be "never worse"?

Explain why a round never produces fewer than one token, and why the worst case is no slower in target passes than plain decoding.

<details><summary>Show solution</summary>

If the first guess is rejected, the repair step samples a valid token from $p'$; if all are accepted, a bonus token comes from the target. So every round yields at least one token from one target pass - exactly the plain-decoding rate in target passes (the wall-clock cost is slightly higher by the draft overhead $\gamma c$).

</details>

## Source papers

- arXiv 2211.17192, *Fast Inference from Transformers via Speculative Decoding*, Yaniv Leviathan, Matan Kalman, Yossi Matias. Submitted 30 Nov 2022; I read the version with Appendix A.1 (correctness) and Theorems 3.5, 3.8, 3.11 (listed as v2 on arXiv).
- arXiv 2302.01318, *Accelerating Large Language Model Decoding with Speculative Sampling*, Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. Submitted 2 Feb 2023 (v1 listed).

Read in this order: Leviathan Section 2.3 and Appendix A.1 (the rule and the proof), then Section 3.1 and 3.3 (tokens and walltime), then Chen Section 4.2 and Theorem 1. Not independently verified: the experimental speedups quoted above (reported by the authors, not reproduced), and which arXiv revision introduced which exact wording.

## What's next

Chapter 56 showed how to make a model cheap to *train* for a task; this chapter made it cheap to *sample from*. Next, return to Chapter 29 (Transformers and Attention) to see why each decoding step is a full forward pass, and to Chapter 24 for the Metropolis accept/reject rule that is this chapter's close cousin.
