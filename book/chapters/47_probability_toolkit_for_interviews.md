# Chapter 47: The Probability Problem-Solving Toolkit (for Quant Interviews and Research)

## The idea this chapter builds toward

Chapters 3 to 8 gave you the definitions, and Chapter 46 gave you the continuous-time machinery. But knowing the definitions is not the same as being able to *solve* a fresh problem in front of an interviewer in ten minutes. Strong problem solvers do not recompute everything from scratch; they carry a small set of **recurring techniques** and learn to recognize which one a problem is asking for. This chapter is that toolkit: twelve techniques, each with a short worked example verified by the companion script, followed by an interview-process guide, the most common traps, a one-page cheat sheet and a 15-question self-test. Practice every technique on the **[Probability Problem Bank](../problems.html)**, where each problem has progressive hints, a final answer and a full solution.

> **Intuition, in one breath:** most "hard" probability problems are easy problems in disguise - the skill is to find the symmetry, the indicator, the first step or the right state that makes the computation collapse to one line.

Treat the chapter as a menu, not a story. Read the twelve techniques once, then use the bank to practise them one at a time.

## The twelve techniques

### 1. Symmetry

If the roles of several objects are interchangeable, their probabilities are equal, and you can often answer without any computation. For $n$ iid continuous variables every one of the $n!$ orderings is equally likely, so $P(X_1\text{ is the largest})=\frac1n$ and $P(X_1<X_2<X_3)=\frac1{3!}=\frac16$ [1]. In a shuffled deck the second card is as likely to be an ace as the first: $\frac{4}{52}=\frac1{13}$, even though the second card "depends" on the first. The script confirms $0.2004$ and $0.1661$ by simulation.

### 2. Linearity of expectation and indicator variables

Expectation of a sum is the sum of expectations **even when the terms are dependent** [1]. Write the quantity as a sum of 0/1 indicators $I_j$ and use $\mathbb E[I_j]=P(\text{event } j)$:

$$\mathbb E\Big[\sum_j I_j\Big]=\sum_j P(A_j).$$

**Reading it piece by piece:**
- **$I_j$** - equals 1 if event $A_j$ happens and 0 otherwise.
- **$\sum_j I_j$** - the count of events that happened.
- **$P(A_j)$** - usually trivial to compute on its own; the dependence between the events never matters.

Example: a random permutation of $n$ items has $n$ possible fixed points, each with probability $\frac1n$, so the expected number of fixed points is $n\cdot\frac1n=1$ for every $n$ [2] (simulation for $n=10$ gives $0.996$). Another: the expected number of distinct faces in 6 rolls of a die is $6\big(1-(\tfrac56)^6\big)=3.9906$, because each face is missing with probability $(\tfrac56)^6$. And the coupon collector needs $6\,(1+\tfrac12+\dots+\tfrac16)=14.7$ purchases to see all 6 coupons (sum of geometric waiting times) [2].

### 3. Conditioning and first-step analysis

Condition on the outcome of the first step and write an equation for the unknown expectation $E$:

$$E=\sum_{\text{first outcomes}} P(\text{outcome})\,\big(1+E_{\text{after that outcome}}\big).$$

**Reading it piece by piece:**
- **Sum over first outcomes** - the law of total expectation from Chapter 7 [1].
- **The $1$** - the cost (one flip, one roll) of the step just taken.
- **$E_{\text{after}}$** - the expected remaining cost from the new situation, which is often $E$ itself or a smaller sibling.

Example: expected flips to see $HH$. Let $E$ be the target and $E_H$ the value after one head: $E=1+\tfrac12E_H+\tfrac12E$ and $E_H=1+\tfrac12\cdot0+\tfrac12E$. Substituting, $E_H=1+E/2$, so $E=1+\tfrac12(1+E/2)+\tfrac12E=\tfrac32+\tfrac34E$, giving $E=6$. By the same method $E[\text{flips to }HT]=4$. Simulation: $6.005$ and $3.990$.

### 4. Complementary counting

When "at least one" is hard, count "none" and subtract. With independence this turns a messy union into a product:

$$P(\text{at least one})=1-P(\text{none})=1-\prod_j\big(1-p_j\big).$$

Example: at least one six in four rolls is $1-(\tfrac56)^4=0.5177$ (slightly above one half, the famous de Mere puzzle). For the birthday problem with 23 people $P(\text{match})=1-\prod_{k=0}^{22}\frac{365-k}{365}=0.5073$ [2, 3].

<div class="lab" data-lab="birthday"></div>

### 5. Recursion and state definition

Define the **state** (the minimal information that determines the future) and write the answer for each state in terms of the others. Example: $TH$ versus $HH$ - which pattern appears first in fair flips? State: the last flip. $HH$ can only win if the very first two flips are $HH$ (probability $\tfrac14$); otherwise a tail appears before two heads in a row and the next head completes $TH$. So $P(TH\text{ first})=\tfrac34$ (simulation $0.7487$). The notable lesson is that the "obvious" answer of one half is wrong, and that the pattern-race is not symmetric. This is the same state-machine thinking as the Markov chains of Chapter 24.

### 6. Martingales and optional stopping

Find a quantity whose expected value does not change over time, then evaluate it at the stopping time (Chapter 46). The casino argument for waiting times [4]: imagine a gambler who bets $\$1$ that the next flip is the first letter of the target pattern, reinvests winnings at fair odds, and a fresh gambler arrives every flip. When the pattern first appears, the total money bet equals the number of flips $\tau$, while the total payout is $2^k$ for each suffix of the pattern that is also a prefix:

$$\mathbb E[\tau]=\sum_{k:\ \text{prefix}_k=\text{suffix}_k} 2^k,\qquad HH:\ 2^2+2^1=6,\quad HHH:\ 2^3+2^2+2^1=14,\quad HT:\ 2^2=4.$$

**Reading it piece by piece:**
- **$k$** - the lengths for which the first $k$ letters of the pattern equal its last $k$ letters (including the full pattern itself).
- **$2^k$** - the winnings of the gambler who is still alive after $k$ matching flips, under fair $1:1$ odds on each letter.
- **The sum** - the money that must exist in a fair game, equal to $\tau$ by optional stopping.

The simulated value for $HHH$ is $13.9$ (theory $14$).

### 7. Generating functions (intuition only)

A distribution on $0,1,2,\dots$ packed into a polynomial $G(x)=\sum_k p_k x^k$ turns **convolution into multiplication**: the distribution of a sum of independent variables is the product of the polynomials. The number of ways three dice sum to $10$ is the coefficient of $x^{10}$ in

$$\big(x+x^2+x^3+x^4+x^5+x^6\big)^3 \;\Longrightarrow\; 27\ \text{ways},\qquad P=\frac{27}{216}=0.125.$$

**Reading it piece by piece:**
- **$x^k$** - a marker for "the total is $k$".
- **The cube** - one factor per die, multiplied because the dice are independent.
- **The coefficient** - the number of outcomes producing that total, which polynomial multiplication counts for you.

Also useful: $G'(1)=\mathbb E[X]$, and setting $x=e^t$ gives the moment generating function [1].

### 8. Reflection and the ballot problem

For a symmetric random walk [3], paths that touch a barrier can be reflected after the touch to map them one-to-one onto paths ending beyond it. Result: $P(\max_{k\le n}S_k\ge a)=P(S_n\ge a)+P(S_n>a)$. For $a=3,n=10$: $S_{10}\ge 3$ means $S_{10}\ge4$ (parity), so $P=2\times\frac{176}{1024}=0.3438$ (simulation $0.3429$). The ballot theorem [3] is the same argument: if candidate A gets $a$ votes and B gets $b<a$, the chance that A is strictly ahead throughout the count is $\frac{a-b}{a+b}$. For $6$ vs $4$ that is $0.2$ (simulation $0.2009$).

### 9. Order statistics via ordering symmetry

For $n$ iid $U(0,1)$ variables the $n+1$ gaps (including the two end gaps) are exchangeable and sum to 1, so each has expected length $\frac1{n+1}$ and the $k$-th smallest has mean $\frac{k}{n+1}$ [1]:

$$\mathbb E\big[X_{(k)}\big]=\frac{k}{n+1}.$$

For $n=4$: $\mathbb E[\max]=\tfrac45=0.8$ and $\mathbb E[X_{(2)}]=0.4$. Breaking a stick at two uniform points [2] gives three exchangeable pieces of mean $\tfrac13$; the expected longest piece is $\tfrac1{3}\big(1+\tfrac12+\tfrac13\big)=\tfrac{11}{18}=0.6111$ and the probability the pieces form a triangle (no piece above $\tfrac12$) is $\tfrac14$. Simulation: $0.6107$ and $0.2505$.

### 10. Change of variables

If a quantity is awkward, transform it into one with a known distribution. The probability $P(XY<c)$ for independent uniforms becomes easy after taking $-\ln$: $-\ln X$ and $-\ln Y$ are iid $\text{Exp}(1)$, their sum is $\text{Gamma}(2,1)$ with tail $P(T>t)=(1+t)e^{-t}$, and

$$P(XY<c)=P\big(-\ln X-\ln Y>-\ln c\big)=(1-\ln c)\,c=0.25\,(1+1.3863)=0.5966\quad\text{for }c=\tfrac14.$$

**Reading it piece by piece:**
- **$-\ln U$** - turns a uniform into a standard exponential, the inverse-CDF trick of Chapter 6.
- **The sum** - turns a product into a sum, where Gamma and convolution formulas apply.
- **$(1-\ln c)c$** - the tail of Gamma(2) evaluated at $-\ln c$.

Simulation gives $0.5968$. A second example: for iid exponentials, $\frac{X}{X+Y}$ is exactly Uniform$(0,1)$ (simulated variance $0.0836\approx\frac1{12}$).

### 11. Bayes in odds form

Chapter 4's theorem is fastest as **posterior odds = prior odds $\times$ likelihood ratio** [1]:

$$\frac{P(H\mid E)}{P(\neg H\mid E)}=\frac{P(H)}{P(\neg H)}\times\frac{P(E\mid H)}{P(E\mid\neg H)}.$$

**Reading it piece by piece:**
- **Prior odds** - what you believed before, expressed as a ratio instead of a probability.
- **Likelihood ratio** - how much more probable the evidence is under $H$ than under its rival.
- **Product** - independent pieces of evidence simply multiply their ratios.

A bag holds 100 coins, one double-headed. You draw one and see 5 heads in a row. Prior odds $\tfrac1{99}$, likelihood ratio $\tfrac{1}{(1/2)^5}=32$, so posterior odds $\tfrac{32}{99}=0.3232$ and $P=\tfrac{32}{131}=0.2443$. A 1% disease with a test of likelihood ratio $99$ gives posterior odds $\tfrac1{99}\times99=1$, a 50% chance (the classic "positive test" result of Chapter 4).

### 12. Simulate to check

When you have a candidate answer, write five lines of code and check it. This catches most algebra slips and is explicitly welcome in research (and sometimes in take-home quant tests). The Monty Hall answer [1] is the canonical example: switching wins $\tfrac23$ (simulation $0.6655$ versus $0.3331$ for staying). Use a simulation to *confirm*, never to replace the derivation in a live interview.

<div class="lab" data-lab="monty-hall"></div>

## Which technique when? A quick lookup

| Problem looks like... | Try first |
|---|---|
| "Expected number of..." with many dependent pieces | Linearity and indicators (2) |
| "Expected time until pattern/state" | First-step analysis (3), casino martingale (6) |
| "At least one", "no two the same" | Complement (4) |
| Random walk, fair game, "stop when" | Martingale (6), reflection (8) |
| Uniform points on a stick, circle, interval | Order statistics, symmetry (1, 9) |
| Sums of discrete variables, counting ways | Generating functions (7) |
| A test, evidence, a "given that..." | Bayes odds (11) |
| Product, ratio, or function of continuous variables | Change of variables (10) |
| Answer feels suspicious | Simulate (12) |

## The interview process

The answer matters, but interviewers mostly evaluate **how you think**. A reliable routine:

1. **Clarify.** Ask whether draws are with or without replacement, whether "uniform" means over a segment or an angle, whether the coin is fair, whether dice are distinguishable, what exactly is being conditioned on. State your interpretation out loud.
2. **Restate and simplify.** Solve a tiny case ($n=2$, $n=3$) first; patterns often appear immediately.
3. **Bound and estimate.** Before computing, give a range: "this is more than $\tfrac12$ and less than $1$" or "about $\tfrac1e$". A quick bound lets you catch a wrong final answer.
4. **Pick a technique, and say why.** "There are lots of dependent pieces, so I will use linearity" shows structure.
5. **Sanity-check the result.** Probabilities lie in $[0,1]$; check limits ($n\to\infty$, $p\to0$ or $1$), symmetry and units; compare with a rough simulation in your head.
6. **Communicate.** Think aloud, write the setup before the arithmetic, and if you are stuck say what you have tried. Hints from the interviewer are part of the process, not a penalty; in the Problem Bank, use the hint ladder the same way.
7. **Finish cleanly.** State the answer in one sentence, then offer an extension ("this generalises to $n$ coupons...").

## Common traps

- **Conditioning on the wrong information.** "At least one child is a boy" gives $P(\text{both boys})=\tfrac13$, but "the elder is a boy" gives $\tfrac12$, and "at least one is a boy born on a Tuesday" gives $\tfrac{13}{27}=0.4815$ (enumerated in the script). The *way* you learned the fact is part of the information. Monty Hall is the same lesson: the host's constrained behavior is evidence.
- **Treating dependent events as independent.** Two aces from a deck are $\tfrac4{52}\cdot\tfrac3{51}=\tfrac1{221}$, not $\tfrac1{13^2}$. Sampling without replacement, fixed totals and shared causes all create dependence.
- **Assuming linearity applies to variance.** $\mathbb E[X+Y]$ is always additive, but $\operatorname{Var}(X+Y)$ needs $2\operatorname{Cov}(X,Y)$.
- **Expectation of a function.** $\mathbb E[1/X]\ne1/\mathbb E[X]$ and $\mathbb E[X^2]\ne\mathbb E[X]^2$ (Jensen again). Median and mean of skewed variables differ.
- **Infinite or undefined expectations.** The St. Petersburg game [5] has infinite expected payoff, and optional stopping needs conditions (Chapter 46).

## One-page cheat sheet

| Distribution | Mean | Variance | Notes |
|---|---|---|---|
| Bernoulli($p$) | $p$ | $p(1-p)$ | indicator |
| Binomial($n,p$) | $np$ | $np(1-p)$ | sum of $n$ Bernoullis |
| Geometric($p$) (trials) | $1/p$ | $(1-p)/p^2$ | memoryless |
| Poisson($\lambda$) | $\lambda$ | $\lambda$ | rare events |
| Uniform$(0,1)$ | $1/2$ | $1/12$ | $E[X_{(k)}]=k/(n+1)$ |
| Exponential($\lambda$) | $1/\lambda$ | $1/\lambda^2$ | memoryless, min is Exp(sum) |
| Normal($\mu,\sigma^2$) | $\mu$ | $\sigma^2$ | 68-95-99.7 rule |
| Fair die | $3.5$ | $35/12\approx2.917$ | $E[\max\text{ of 2}]=161/36$ |

Identities worth memorising: $\operatorname{Var}(X)=\mathbb E[X^2]-\mathbb E[X]^2$; $\mathbb E[X]=\mathbb E[\mathbb E[X\mid Y]]$; $\operatorname{Var}(X)=\mathbb E[\operatorname{Var}(X\mid Y)]+\operatorname{Var}(\mathbb E[X\mid Y])$; $\sum_{k=1}^n k=\frac{n(n+1)}2$; $\sum k^2=\frac{n(n+1)(2n+1)}6$; $\binom nk=\binom n{n-k}$; $\sum_k\binom nk=2^n$; $1-x\approx e^{-x}$ for small $x$; $H_n\approx\ln n+0.577$; $n!\approx\sqrt{2\pi n}(n/e)^n$; derangements $\to n!/e$; Catalan $C_n=\frac1{n+1}\binom{2n}n$; gambler's ruin (fair) $P=\frac iN$, duration $i(N-i)$; unfair, $r=\frac qp$: $P=\frac{1-r^i}{1-r^N}$.

## Run it yourself

`book/code/ch47_probability_toolkit.py` runs one verified example per technique (exact where possible, simulation otherwise), the three trap calculations (including the Tuesday-boy enumeration) and the self-test answers below. It is headless and finishes in under 15 seconds.

```bash
python book/code/ch47_probability_toolkit.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Quant and ML-research interviews**: these exact techniques (linearity, conditioning, martingales, Bayes odds) are what top firms test, and they are also the daily tools of research.
- **Debugging stochastic code**: "simulate to check" and symmetry arguments are how you verify a sampler, a data augmentation or an evaluation metric is unbiased.
- **Analysing randomized algorithms**: dropout, minibatch sampling, hashing and random projections are analysed with indicators and linearity.
- **Evidence combination**: odds-form Bayes is exactly how log-likelihood ratios add up in classifiers and in A/B-test monitoring (Chapters 4 and 17).

**In everyday, non-AI life:**

- **Estimating risks**: complement counting is how you see that a "1% daily risk" becomes a $1-0.99^{365}=97.5\%$ yearly risk.
- **Judging claims**: odds-form updating is the cleanest antidote to base-rate neglect in medical and legal statistics.

## Check your understanding

- Pick any problem from the Probability Problem Bank and name the technique you tried first and why.
- Why does linearity of expectation work even for dependent events, but the product rule does not?
- What extra information would change the answer to "at least one child is a boy"?

## Exercises - the 15-question self-test

Try each one before opening the solution; the technique number from the list above is a hint.

### Exercise 1 - Two dice
What is the probability that two fair dice sum to 9?
<details><summary>Show solution</summary>

Four outcomes, $(3,6),(4,5),(5,4),(6,3)$, out of $36$: $P=\tfrac4{36}=\tfrac19=0.1111$.

</details>

### Exercise 2 - Maximum of two dice (technique 9)
Find $\mathbb E[\max]$ of two fair dice.
<details><summary>Show solution</summary>

$P(\max\le k)=\tfrac{k^2}{36}$, so $P(\max=k)=\tfrac{2k-1}{36}$ and $\mathbb E=\sum_k k\tfrac{2k-1}{36}=\tfrac{161}{36}=4.4722$.

</details>

### Exercise 3 - First ace (technique 2)
In a shuffled 52-card deck, what is the expected position of the first ace?
<details><summary>Show solution</summary>

The 4 aces split the 48 non-aces into 5 exchangeable gaps, each of mean $\tfrac{48}5=9.6$. The first ace sits after the first gap, at position $9.6+1=\tfrac{53}5=10.6$.

</details>

### Exercise 4 - Fixed points (technique 2)
What is the expected number of people who get their own hat back when $10$ hats are returned at random?
<details><summary>Show solution</summary>

Indicator for each person with $P=\tfrac1{10}$; sum $=10\times\tfrac1{10}=1$ (for any $n$).

</details>

### Exercise 5 - Derangements (technique 4)
What is the probability that nobody gets their own hat among $5$ people?
<details><summary>Show solution</summary>

Inclusion-exclusion gives $5!\big(1-1+\tfrac12-\tfrac16+\tfrac1{24}-\tfrac1{120}\big)=44$ derangements, so $P=\tfrac{44}{120}=0.3667$, already close to $\tfrac1e=0.3679$.

</details>

### Exercise 6 - Tuesday boy (trap)
A family has two children; at least one is a boy born on a Tuesday. What is the probability both are boys?
<details><summary>Show solution</summary>

Enumerate $14\times14=196$ equally likely (sex, weekday) pairs. Those with at least one Tuesday boy: $196-13^2=27$. Those with both boys among them: $49-36=13$. So $P=\tfrac{13}{27}=0.4815$, strictly between $\tfrac13$ and $\tfrac12$.

</details>

### Exercise 7 - Pattern race (technique 5)
Flip a fair coin until $TH$ or $HH$ appears. What is the probability $TH$ appears first?
<details><summary>Show solution</summary>

$HH$ wins only if the first two flips are $HH$ ($\tfrac14$); otherwise $TH$ wins, so $P=\tfrac34$.

</details>

### Exercise 8 - Distinct faces (technique 2)
How many distinct faces do you expect in 6 rolls of a die?
<details><summary>Show solution</summary>

Each face is absent with probability $(\tfrac56)^6=0.3349$, so $\mathbb E=6(1-0.3349)=3.9906$.

</details>

### Exercise 9 - Triangle from a stick (technique 9)
A stick is broken at two uniform points. What is the probability the three pieces form a triangle?
<details><summary>Show solution</summary>

A triangle needs every piece below $\tfrac12$. The events "piece $i$ exceeds $\tfrac12$" are disjoint with probability $\tfrac14$ each, so $P=1-3\times\tfrac14=\tfrac14$.

</details>

### Exercise 10 - Ballot (technique 8)
Candidate A gets 7 votes and B gets 3. What is the probability A is strictly ahead after every vote counted?
<details><summary>Show solution</summary>

$\frac{a-b}{a+b}=\frac{4}{10}=0.4$ (simulation $0.3972$).

</details>

### Exercise 11 - Gambler's ruin (technique 6)
Start with $\$2$, bet $\$1$ on fair flips, stop at $\$0$ or $\$5$. Probability of reaching $\$5$?
<details><summary>Show solution</summary>

Wealth is a martingale, so $5P=2$ and $P=0.4$; expected duration is $2\times3=6$ flips.

</details>

### Exercise 12 - Odds update (technique 11)
One coin is fair, the other lands heads with probability $0.9$. You pick one at random and see HHH. What is the probability it is the biased coin?
<details><summary>Show solution</summary>

Prior odds $1$, likelihood ratio $(0.9/0.5)^3=5.832$, so $P=\tfrac{5.832}{6.832}=0.8536$.

</details>

### Exercise 13 - Variance of dice
What is the variance of the sum of 10 fair dice?
<details><summary>Show solution</summary>

Dice are independent, each with variance $\tfrac{35}{12}$, so $\operatorname{Var}=\tfrac{350}{12}=29.17$.

</details>

### Exercise 14 - Waiting for HHH (technique 6)
What is the expected number of flips until $HHH$ first appears?
<details><summary>Show solution</summary>

Casino argument: $2^3+2^2+2^1=14$.

</details>

### Exercise 15 - Product of uniforms (technique 10)
For independent uniforms on $(0,1)$ find $P(XY<\tfrac14)$.
<details><summary>Show solution</summary>

$P=c(1-\ln c)$ at $c=\tfrac14$: $0.25\times2.3863=0.5966$.

</details>

## What's next

You now have the toolkit; the rest is repetition. Work through the **[Probability Problem Bank](../problems.html)** by topic and difficulty, force yourself to name the technique before reading the first hint, and return to Chapter 46 for the continuous-time problems (Brownian motion, option pricing) that interviews at quant firms increasingly include.

## References

[1] Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. Chapman and Hall/CRC (Taylor & Francis). <https://openlibrary.org/works/OL21641468W>

[2] Mosteller, F. (1965). *Fifty Challenging Problems in Probability with Solutions*. Addison-Wesley (reprinted by Dover, 1987). <https://openlibrary.org/works/OL1248541W>

[3] Feller, W. (1968). *An Introduction to Probability Theory and Its Applications, Volume 1*, 3rd ed. John Wiley & Sons. <https://openlibrary.org/works/OL29246736W>

[4] Li, S.-Y. R. (1980). A martingale approach to the study of occurrence of sequence patterns in repeated experiments. *The Annals of Probability*, 8(6), 1171-1176. <https://doi.org/10.1214/aop/1176994578>

[5] Bernoulli, D. (1954). Exposition of a new theory on the measurement of risk (translated by L. Sommer from the 1738 Latin original). *Econometrica*, 22(1), 23-36. <https://doi.org/10.2307/1909829>
