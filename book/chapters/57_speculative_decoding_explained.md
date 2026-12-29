# Chapter 57: Speculative Decoding Explained - Draft Fast, Verify Once

## ELI5 (the one-minute version)

Picture a famous professor who writes slowly and carefully, one word at a time, and an eager student who writes fast but sometimes gets things wrong. You want the professor's exact essay, just sooner. So the student races ahead and scribbles the next five words as a guess. Then the professor looks at all five guesses at once - reading is much quicker than writing - and checks them from left to right. If the first three look like something the professor would have written, they stay. At the first word the professor would not have chosen, the professor crosses it out and writes their own word instead, and the student starts guessing again from there.

The magic is in the checking rule. It is not "does this look okay?" - it is a carefully weighted coin flip, designed so that the final essay is *exactly* what the professor alone would have produced, word for word in probability, never a student-flavored blend. When the student is right a lot, you get several words for the price of one professor look. When the student is wrong, you lose almost nothing: the professor's look still yields one good word.

**What problem did the authors have?** Large language models produce text one token at a time, and each token needs a full pass through a huge model, so generation is slow - and they wanted it faster without changing a single output probability.

### Where the analogy breaks

The professor-and-student picture gets the main thing right: cheap guesses, one expensive check, and the check is designed to keep the final text exactly what the professor alone would write. What it hides: the "professor" does not read the five guesses and decide whether they sound good. The big model computes a full probability for *every* possible next word at each position, and the check is a numerical coin flip using those probabilities. Also, in the real system the student and the professor are both language models that never get tired, and the saving comes from a hardware fact (reading weights from memory is the slow part), not from the professor being "lazy".

### What you need first

- **Probability and conditional probability (Chapter 3 and Chapter 4).** The proof splits one event into "accepted" and "rejected" and adds the two pieces (law of total probability, Chapter 4).
- **Discrete random variables and expectation (Chapters 5 and 7).** Expected tokens per round is an expectation of a count.
- **Metropolis accept/reject (Chapter 24).** The rule "accept with probability equal to a ratio, capped at 1" is the same trick.
- **Transformers and attention (Chapter 29).** Why one forward pass produces a next-token distribution at every position at once.

## The backstory

A modern language model generates by *autoregressive sampling*: given the text so far, compute a probability distribution over the next token, sample one, append it, repeat. Each step needs the whole model's weights to be read from memory. Both papers stress that for large models this is **memory-bandwidth bound**: the chip spends its time waiting for weights to arrive rather than doing arithmetic [1, 2]. Chen et al. put it as a hard ceiling - model size divided by total memory bandwidth across all chips bounds the sampling speed [2].

That has a strange consequence: checking *several* tokens in one pass costs almost the same time as producing one, because the weights are read once either way and the arithmetic is cheap. Leviathan et al. therefore ask: can we spend spare compute to cut the number of serial passes through the big model?

Two groups arrived at the idea independently. Leviathan, Kalman and Matias (Google) posted *Fast Inference from Transformers via Speculative Decoding* on 30 Nov 2022 [1]. Chen, Borgeaud, Irving, Lespiau, Sifre and Jumper (DeepMind) posted *Accelerating Large Language Model Decoding with Speculative Sampling* on 2 Feb 2023, and say their work was "undertaken concurrently and independently" of the first one [2]. Earlier speculative-execution methods did not offer this: blockwise parallel decoding supports only greedy decoding, and shallow aggressive decoding only copies the input to the output and does not support general sampling (related-work section of [1]). The new part was an accept/reject rule that is exact for *sampling*.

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

{{diagram:57_spec_loop|One round of speculative decoding: draft gamma tokens, verify them all in one target pass, accept or reject left to right, repair or add a bonus token, repeat. Click any block.}}

{{diagram:57_spec_timeline|Timeline for the same 6 tokens: normal decoding versus two speculative rounds (draft cost drawn larger than real). Click any block.}}

### Walking through the loop diagram, layer by layer

1. **Prefix.** The tokens so far. Both models will condition on exactly this text. In the next round it is longer by $n+1$ tokens.
2. **Draft model $M_q$.** Takes the prefix and writes $\gamma$ guesses one after another, each conditioned on the previous guess. It is a small model, so each call is cheap. It also records the distribution $q_i$ it sampled each guess from.
3. **Guesses.** The list $x_1,\dots,x_\gamma$ together with $q_1,\dots,q_\gamma$. These are what the target must judge. The $q_i$ are needed because the acceptance rule divides by $q_i(x_i)$.
4. **Target model $M_p$, one pass.** The large model reads the prefix followed by all $\gamma$ guesses in a single forward pass. Because a transformer produces a next-token distribution at every position in parallel, this yields $p_1,\dots,p_{\gamma+1}$: the distribution it would use at the original position, after $x_1$, after $x_2$, and so on, plus one for after $x_\gamma$.
5. **Accept test.** Left to right: for guess $i$ draw $r_i\sim U(0,1)$ and keep it if $r_i\le p_i(x_i)/q_i(x_i)$. The first failure ends the loop; later guesses are discarded, because they were conditioned on a token that is now rejected.
6. **Accepted prefix.** The $n$ guesses before the first failure ($0\le n\le\gamma$) join the text.
7. **Repair token** (if $n<\gamma$). Draw one token from $\operatorname{norm}(\max(0,p_{n+1}-q_{n+1}))$ at the failed position.
8. **Bonus token** (if $n=\gamma$). Draw one token from $p_{\gamma+1}$, which the same pass already computed.
9. **Append and repeat.** The text grows by $n+1$ tokens, between $1$ and $\gamma+1$, and the loop restarts from the longer prefix (dashed arrow).

*How the pieces fit.* One round in one sentence: the cheap model guesses, the expensive model grades all guesses with one weight read, a probability-matched test keeps the good prefix, and exactly one extra token is always produced, so the worst case is plain decoding speed.

### Walking through the timeline diagram

1. **Normal decoding** is six boxes of length $T$ (one target pass each): $6T$ for 6 tokens.
2. **Round 1 draft** (small boxes) and **round 1 verify** (one box of length $T$): about $(4c+1)T$ and, in this picture, 3 tokens (two accepted, one repaired).
3. **Round 2** repeats it: another 3 tokens. Total $2\times1.64\,T=3.28\,T$ for the same 6 tokens, with the draft drawn as $c=0.16$ so you can see it.
4. **Savings and formula.** The general cost per token is $\frac{(c\gamma+1)(1-\alpha)}{1-\alpha^{\gamma+1}}T$.
5. **What has to be true.** One verify pass must cost about one normal pass (memory-bound decoding), and the draft must be cheap and decent.

## The math, simplified

**Notation warning.** I use Leviathan et al.'s letters [1]: $p(x)$ is the **target** distribution, $q(x)$ is the **draft** distribution, $\gamma$ is the number of guesses. Chen et al. use the *opposite* letters ($q$ = target, $p$ = draft) and call the number of guesses $K$. Everything below is the same math with the letters swapped.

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

**In numbers.** Suppose the draft proposes token B, where $p(B)=0.3$ and $q(B)=0.5$. The ratio is $0.3/0.5=0.6$, so B is kept with probability $0.6$. Draw $r=0.45$: $0.45\le0.6$, accept. Draw $r=0.8$: reject, and the replacement comes from the residual. If the draft proposes A with $p(A)=0.6$, $q(A)=0.2$: the ratio is $3$, capped at $1$, so A is always kept. A real model has tens of thousands of possible tokens at each position, but the arithmetic per token is exactly this.

### 2. Proof that the output is exactly $p$ (general vocabulary)

Fix a prefix and let $X$ be the token this procedure returns. Following Appendix A.1 of [1], let $\beta=\sum_x\min(p(x),q(x))$ be the probability that the draft guess is accepted (justified in the next section). Split the event $\{X=x\}$ into "accepted" and "rejected":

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

**In numbers.** For token A in the example below: $\min(p,q)=0.2$ comes from the accepted branch, $\max(0,p-q)=0.4$ from the rejection branch, total $0.6=p(A)$.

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

Leviathan defines the acceptance rate $\beta$ for a prefix as the probability that $x\sim q$ is accepted. Then (Theorem 3.5 and Lemma 3.3 of [1])

$$\beta=\mathbb E_{x\sim q}\min\!\Big(1,\frac{p(x)}{q(x)}\Big)=\sum_x\min\big(p(x),q(x)\big)=1-D_{LK}(p,q)$$

where $D_{LK}(p,q)=\sum_x|p(x)-M(x)|$ with $M=\tfrac12(p+q)$, which simplifies to $\tfrac12\sum_x|p(x)-q(x)|$ (the total variation distance between $p$ and $q$).

**Reading it like a sentence:**
- $\sum_x\min(p,q)$ - the overlap of the two probability bar charts.
- $D_{LK}$ - how much the two bar charts differ. $D_{LK}=0$ means $p=q$ (accept always), $D_{LK}=1$ means disjoint supports (never accept).
- In the example, $\tfrac12(0.4+0.2+0.2)=0.4$, so $\beta=0.6$.

Averaging over prefixes, $\alpha=E(\beta)$. Under the **simplifying assumption that the $\beta$'s are i.i.d.** across positions (the paper's assumption), $\alpha$ is a single number describing how good the draft is.

**In numbers.** With $\alpha=0.6$: $\beta=\sum\min(p,q)=0.2+0.3+0.1=0.6$. Total variation $\tfrac12\sum|p-q|=\tfrac12(0.4+0.2+0.2)=0.4$, and $1-0.4=0.6$. Plain English: the two bar charts overlap by 60%, so a draft guess survives 60% of the time. If the draft were perfect ($q=p$) the overlap would be $1$; if the models used disjoint tokens it would be $0$.

### 5. Expected tokens per step

Run Algorithm 1 with $\gamma$ guesses. Let $N$ be the number of tokens produced. Guess $i$ is only examined if guesses $1..i-1$ were accepted, so under the i.i.d. assumption:

$$P(N\ge n+1)=\alpha^{\,n}\quad (n=0,1,\dots,\gamma)$$

$N$ is a geometric variable capped at $\gamma+1$. Summing the tail probabilities:

$$\begin{aligned}
\mathbb E[N] &= \sum_{n=0}^{\gamma}P(N\ge n+1) = 1+\alpha+\alpha^2+\cdots+\alpha^{\gamma}\\[2pt]
&= \frac{1-\alpha^{\gamma+1}}{1-\alpha}
\end{aligned}$$

This is Equation 1 of [1].

**Reading it like a sentence:**
- The leading $1$ is the token you always get (repair token or bonus token).
- Each $\alpha^n$ is "the chance that at least $n$ guesses in a row were good", worth one extra token.
- $\alpha\to0$: the sum is $1$ (no help, no harm). $\alpha\to1$: the sum is $\gamma+1$ (everything accepted). $\gamma\to\infty$ with $\alpha<1$: the ceiling is $1/(1-\alpha)$ (e.g. $\alpha=0.8$ gives 5).

**In numbers.** *Toy:* $\alpha=0.6$, $\gamma=2$: $1+0.6+0.36=1.96$ (hand-checked in the table below). *Table (expected tokens per round, from the script):*

| $\alpha$ | $\gamma=1$ | $\gamma=2$ | $\gamma=4$ | $\gamma=8$ |
|---|---|---|---|---|
| 0.5 | 1.500 | 1.750 | 1.938 | 1.996 |
| 0.7 | 1.700 | 2.190 | 2.773 | 3.199 |
| 0.8 | 1.800 | 2.440 | 3.362 | 4.329 |
| 0.9 | 1.900 | 2.710 | 4.095 | 6.126 |

*Real scale:* the ceiling $1/(1-\alpha)$ is $2$ at $\alpha=0.5$ and $10$ at $\alpha=0.9$. So a draft that agrees 90% of the time can in principle give up to ten tokens per big-model pass, but only with large $\gamma$ and a free draft.

### 6. Speedup

Let $c$ be the cost coefficient: the time of one draft call divided by the time of one target call (Definition 3.7). One round costs $\gamma c T+T$ (draft $\gamma$ times, target once, where $T$ is one target pass) and yields $\mathbb E[N]$ tokens, whereas plain decoding spends $T$ per token. So (Theorem 3.8 of [1]):

$$\text{improvement factor}=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$$

**Reading it like a sentence:**
- Numerator - tokens gained per round. Denominator - the price of a round measured in "target passes": one for the target plus $\gamma c$ for the drafts.
- If drafting is free ($c=0$) the speedup is $\mathbb E[N]$. If the draft is as slow as the target ($c=1$) it is hopeless.
- Larger $\gamma$ adds tokens with diminishing returns (each term is $\alpha^n$, shrinking) but costs a constant $c$ per guess, so there is a best $\gamma$.
- Corollary 3.9 of [1]: if $\alpha>c$ then some $\gamma$ gives a speedup, at least $\frac{1+\alpha}{1+c}$ (the $\gamma=1$ value).

The paper also analyzes arithmetic [1]: the total operations rise by the factor $\frac{(1-\alpha)(\gamma\hat c+\gamma+1)}{1-\alpha^{\gamma+1}}$ (Theorem 3.11, where $\hat c$ is the ratio of arithmetic per token of draft to target), because rejected guesses waste computation. Fewer memory reads, more arithmetic - a good trade only when memory bandwidth is the bottleneck.

**In numbers.** *Toy:* $\alpha=0.8$, $\gamma=4$, $c=0.05$: tokens per round $3.3616$, round cost $1+4\cdot0.05=1.2$ passes, speedup $3.3616/1.2=2.80$. *Real latencies:* Chen et al. report Chinchilla 70B at $14.1$ ms/token and their 4B draft at $1.8$ ms/token [2], so $c=1.8/14.1=0.128$. With my assumed $\alpha=0.8$, $\gamma=4$ (an illustration, not their measurement): a round costs $(1+4\times0.128)\times14.1=21.3$ ms and yields $3.36$ tokens, i.e. $6.34$ ms per token instead of $14.1$: a $2.23\times$ speedup (their reported measured speedups were 2-2.5x). Reading weights from memory also drops: target weights are read once per round, so $3.36\times$ fewer reads per token. *Extra arithmetic* (Theorem 3.11, $\alpha=0.8,\gamma=4,\hat c=0.05$): $\frac{0.2\,(0.2+4+1)}{1-0.8^5}=1.547$, so about $55\%$ more arithmetic, bought to save memory traffic. *When it fails:* $\alpha=0.1$, $c=0.2$ gives $(1+0.1)/(1+0.2)=0.917$: slower than plain decoding.

### 7. Chen et al.'s version

Chen et al. state the same scheme (their Algorithm 2 [2]). Draft tokens $\tilde x_t\sim p$ (draft), accept with probability $\min\big(1,\frac{q(\tilde x)}{p(\tilde x)}\big)$ (target $q$ over draft $p$), and on rejection sample from $(q-p)_+$ where $(f(x))_+=\dfrac{\max(0,f(x))}{\sum_x\max(0,f(x))}$. If all $K$ tokens are accepted, they sample an extra token from the target. Their Theorem 1 [2] is the proof of Section 2 above with swapped letters: $P(X=x)=\min(p,q)+\max(0,q-p)=q(x)$.

**In numbers.** With letters swapped (target $q=(0.6,0.3,0.1)$, draft $p=(0.2,0.5,0.3)$) the acceptance probabilities $\min(1,q/p)=(1,0.6,1/3)$ are the same as before, because only the names changed.

## Derive it step by step

**Derivation 1: the expected number of tokens.** Let $N$ be the tokens produced by one round, with i.i.d. acceptance probability $\alpha$ per guess.

1. $N\ge1$ always (a repair or bonus token is produced): $P(N\ge1)=1=\alpha^0$.
2. $N\ge2$ requires the first guess to be accepted: $P(N\ge2)=\alpha$.
3. $N\ge3$ requires the first two accepted: $P(N\ge3)=\alpha^2$ (independence). In general $P(N\ge n+1)=\alpha^{n}$ for $n\le\gamma$ and $0$ beyond, since $N\le\gamma+1$.
4. For a non-negative integer variable, $\mathbb E[N]=\sum_{m\ge1}P(N\ge m)$. *(Why: write $N=\sum_{m\ge1}\mathbf 1[N\ge m]$ and take expectations term by term.)*
5. So $\mathbb E[N]=\sum_{n=0}^{\gamma}\alpha^{n}$.
6. Geometric series: let $S=1+\alpha+\dots+\alpha^\gamma$. Then $\alpha S=\alpha+\dots+\alpha^{\gamma+1}$. Subtract: $S-\alpha S=1-\alpha^{\gamma+1}$, so $S=\dfrac{1-\alpha^{\gamma+1}}{1-\alpha}$.
7. Speedup: round cost is $\gamma cT+T$; tokens per round are $S$; plain decoding costs $T$ per token. Cost per token $=\dfrac{(\gamma c+1)T}{S}$, so the improvement factor is $T\big/\tfrac{(\gamma c+1)T}{S}=\dfrac{S}{\gamma c+1}$.

*Units check:* $c$ is a ratio of times, so $\gamma c+1$ is "target passes per round" and $S$ is "tokens per round": tokens per pass, a speed.

*In numbers:* $\alpha=0.6$, $\gamma=2$: $P(N\ge2)=0.6$, $P(N\ge3)=0.36$, $\mathbb E[N]=1+0.6+0.36=1.96$. Check against the outcome table below: $0.4\cdot1+0.24\cdot2+0.36\cdot3=1.96$.

**Derivation 2: correctness for the whole round (induction).** Section 2 proved that one position produces $x\sim p$ given the prefix. For the full round we need more: the joint distribution of all produced tokens equals the target's. Following the papers' sequential argument:

1. Position 1: the output token has distribution $p_1(\cdot\mid\text{prefix})$ by Section 2, whatever $q_1$ is.
2. Condition on that token having a given value $t_1$. If it was an *accepted draft token*, the draft's next guess was sampled from $q_2(\cdot\mid\text{prefix},t_1)$, which is exactly the draft distribution at the next position for that text. Section 2 applies again at position 2 with $p_2(\cdot\mid\text{prefix},t_1)$ computed in the same parallel pass (the pass computed $p_2$ for exactly this context). If it was a *repair token*, the round ends and the next round starts afresh from prefix plus $t_1$.
3. So at each position the next token is distributed as the target's conditional given the tokens already produced. By the chain rule of probability, $P(t_1,t_2,\dots)=\prod_jp_j(t_j\mid t_{<j})$, which is the target's joint distribution.
4. A bonus token is drawn from $p_{\gamma+1}$ computed with all $\gamma$ guesses as context, which are by then all accepted and hence legitimately in the text.

*In numbers:* the script's Markov test uses two $3\times3$ transition matrices; the target's probability of the first two tokens starting from token 0 and sequence $(0,1)$ is $p(0\mid0)\cdot p(1\mid0)=0.6\cdot0.3=0.18$, and the measured frequency over 60,000 runs is $0.1826$.

### Try to reconstruct it yourself

For $\alpha=0.5$ and $c=0.1$, find the best $\gamma$ among $1,\dots,7$ by computing $S/(\gamma c+1)$ for each. Do you expect the best $\gamma$ to be larger or smaller than for $\alpha=0.8$?

<details><summary>Show solution</summary>

$S$ for $\alpha=0.5$: $1.5,\ 1.75,\ 1.875,\ 1.9375,\ 1.96875,\ 1.984,\ 1.992$. Divide by $1+0.1\gamma$: $1.364,\ 1.458,\ 1.442,\ 1.384,\ 1.313,\ 1.240,\ 1.172$. Best is $\gamma=2$ with $1.458\times$. For $\alpha=0.8$ (same $c=0.1$) a longer draft pays: the extra guesses are accepted more often. (The script prints the same row.)

</details>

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

Reported results (quoted from the papers; I did not reproduce them): Leviathan et al. report an out-of-the-box 2X-3X walltime improvement for T5-XXL (11B) against the T5X baseline with unchanged outputs, and say that in their experiments $c$ was always below $0.05$ [1]. Chen et al. report a 2-2.5x decoding speedup for Chinchilla (70B) in a distributed setup, using a 4-billion-parameter draft that samples at 1.8 ms/token versus 14.1 ms/token for Chinchilla, with matching quality metrics on XSum and HumanEval [2].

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

## References

[1] Leviathan, Y., Kalman, M., Matias, Y. (2022; v2 2023). Fast Inference from Transformers via Speculative Decoding. *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202. arXiv:2211.17192 (v1 30 Nov 2022, v2 18 May 2023; v2 read). <https://arxiv.org/abs/2211.17192>

[2] Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., Jumper, J. (2023). Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318 (v1, 2 Feb 2023, read). <https://arxiv.org/abs/2302.01318>
