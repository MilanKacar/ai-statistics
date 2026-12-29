# Chapter 40: Concentration Inequalities - How Fast Do Averages Settle?

## The idea this chapter builds toward

Chapter 8's Law of Large Numbers promised that a sample average converges to the true mean, and its Central Limit Theorem said the *shape* of the fluctuations around that mean is approximately Normal. Both are statements about the limit. But every real decision is made at a *finite* $n$: you have 2,000 test examples, 100 trading days, 5,000 user clicks. The practical question is not "does the average converge?" but "**how far can it still be from the truth, with how much probability, right now?**" **Concentration inequalities** answer that with explicit, non-asymptotic, *guaranteed* bounds - no "for large enough $n$" hand-waving. They are the mathematical engine behind sample-size calculators, A/B-test planning, and the entire theory of why a model that fits training data can be trusted on new data (Chapter 22's generalization gap, quantified).

> **Intuition, in one breath:** an average of many independent bounded things is extremely unlikely to stray far from its mean - and the probability of straying shrinks *exponentially* in $n$, not just polynomially, which is why a few thousand examples can certify a model to within a percentage point.

## A ladder of bounds: the more you assume, the sharper you get

Every inequality in this chapter has the same shape: "the probability of a large deviation is at most something small." They differ only in how much you must assume about the variable, and the more you assume, the faster the bound shrinks. Think of it as a ladder: only the mean (Markov), plus the variance (Chebyshev), plus the whole moment generating function (Chernoff), plus boundedness (Hoeffding).

## Rung 1 - Markov's inequality: knowing only the mean

For a **non-negative** random variable $X$ and any $a>0$:

$$P(X \ge a) \;\le\; \frac{E[X]}{a}.$$

**Reading it piece by piece:**
- **$X \ge 0$** - the one assumption: the variable cannot go negative (income, waiting time, loss size).
- **$E[X]$** - the only fact about the distribution we use, its mean (Chapter 7).
- **$a$** - the threshold; the further out, the smaller the bound.
- **$E[X]/a$** - the bound itself, an upper limit on tail probability, not the probability.

Why it is true: write $E[X] \ge E[X\cdot 1\{X\ge a\}] \ge a\,P(X\ge a)$ and divide by $a$. If the average salary is 50 thousand, at most a quarter of people can earn 200 thousand or more - otherwise the average would be dragged above 50. Markov is crude (it must hold for *every* non-negative distribution), but it is the seed from which every other bound here grows [1].

## Rung 2 - Chebyshev's inequality: adding the variance

Apply Markov to the non-negative variable $(X-\mu)^2$ with threshold $k^2\sigma^2$:

$$P\big(|X-\mu| \ge k\sigma\big) \;\le\; \frac{1}{k^2}.$$

**Reading it piece by piece:**
- **$\mu,\ \sigma$** - the mean and standard deviation of $X$ (Chapters 6 and 7).
- **$k\sigma$** - the deviation measured in standard deviations, the "k-sigma" event.
- **$1/k^2$** - a distribution-free ceiling: at most 25% of any distribution lies beyond 2 sigma, at most 11.1% beyond 3 sigma.

Chebyshev works for *anything* with a finite variance, including heavy-tailed data [1]. The price is polynomial decay: $1/k^2$. A Normal variable puts only 0.27% beyond 3 sigma, so Chebyshev's 11.1% is loose by a factor of about forty. For a sample mean $\bar X_n$ with variance $\sigma^2/n$ it gives $P(|\bar X_n-\mu|\ge\varepsilon)\le \sigma^2/(n\varepsilon^2)$ - this is the standard proof of the Law of Large Numbers, but the decay is only $1/n$.

## Rung 3 - The Chernoff / MGF method: exponential tails

The trick that changes everything: instead of squaring, *exponentiate*. For any $\lambda>0$, the event $\{X\ge a\}$ equals $\{e^{\lambda X}\ge e^{\lambda a}\}$, and Markov applied to the non-negative variable $e^{\lambda X}$ gives

$$P(X\ge a) \;\le\; \min_{\lambda>0}\; e^{-\lambda a}\,E\big[e^{\lambda X}\big].$$

**Reading it piece by piece:**
- **$E[e^{\lambda X}]$** - the moment generating function (MGF), which packs *all* the moments of $X$ into one function.
- **$e^{-\lambda a}$** - the exponential discount from the threshold.
- **$\lambda$** - a free tuning parameter: every $\lambda>0$ gives a valid bound, so we choose the one that gives the smallest.
- **$\min_\lambda$** - the optimization that turns a family of loose bounds into the tightest one in the family.

For a sum $S_n=X_1+\dots+X_n$ of independent variables the MGF *factorizes*, $E[e^{\lambda S_n}]=\prod_i E[e^{\lambda X_i}]$, so the bound becomes $e^{-\lambda a}\prod_i M_i(\lambda)$ - and the exponent grows linearly in $n$. That is where **exponential decay in $n$** comes from. This exponential-moment method is due to Chernoff [2]. For $S\sim\text{Binomial}(n,p)$ the optimization can be done in closed form and the answer is a KL divergence (Chapter 21) [2, 3]:

$$P\big(\bar X_n \ge q\big) \;\le\; \exp\!\big(-n\,D_{KL}(q\,\|\,p)\big), \qquad D_{KL}(q\|p)=q\ln\tfrac{q}{p}+(1-q)\ln\tfrac{1-q}{1-p}.$$

**Reading it piece by piece:**
- **$\bar X_n$** - the observed fraction of successes in $n$ trials.
- **$q>p$** - the (unlikely) level we ask about, above the true success probability $p$.
- **$D_{KL}(q\|p)$** - how surprising the level $q$ is under the true $p$, in nats per trial.
- **$e^{-nD_{KL}}$** - each extra trial multiplies the probability by a constant factor below 1.

## Rung 4 - Hoeffding's inequality: just boundedness

Chernoff needs the exact MGF. Hoeffding's lemma [3] shows that if each $X_i\in[a_i,b_i]$, then $E[e^{\lambda(X_i-\mu_i)}]\le e^{\lambda^2(b_i-a_i)^2/8}$, and optimizing $\lambda$ yields, for the mean of $n$ independent variables in $[0,1]$:

$$P\big(\bar X_n - \mu \ge t\big)\le e^{-2nt^2}, \qquad P\big(|\bar X_n-\mu|\ge t\big)\le 2e^{-2nt^2}.$$

**Reading it piece by piece:**
- **$X_i\in[0,1]$** - each term is bounded (a correct/incorrect indicator, a clipped reward, a probability).
- **$t$** - the allowed deviation of the sample mean from the true mean.
- **$2nt^2$** - the exponent: doubling $n$ squares the failure probability; halving $t$ needs 4 times more data.
- **The factor 2** - one tail for each direction, a union of two events.

This is the workhorse formula of statistical learning [3, 4]. **Inverting it** gives a sample-size rule: to have $|\bar X_n-\mu|\le\varepsilon$ with probability at least $1-\delta$ you need

$$n \;\ge\; \frac{\ln(2/\delta)}{2\,\varepsilon^2}.$$

**Reading it piece by piece:**
- **$\varepsilon$** - the accuracy you want (e.g. 0.02 = two percentage points).
- **$\delta$** - the failure probability you tolerate (e.g. 0.05).
- **$\ln(2/\delta)$** - the confidence cost, which grows only *logarithmically*: going from 95% to 99.9999% confidence costs less than 4 times more data.
- **$1/\varepsilon^2$** - the accuracy cost, which is brutal: each extra digit of precision costs 100 times the data.

<div class="lab" data-lab="lln-coin"></div>

## Beyond Hoeffding: variance-aware and sub-Gaussian tools

### Sub-Gaussian variables

A variable is **sub-Gaussian with parameter $\sigma$** if $E[e^{\lambda(X-\mu)}]\le e^{\lambda^2\sigma^2/2}$ for all $\lambda$ - its MGF is no larger than a Normal's. Gaussians, bounded variables (Hoeffding's lemma, $\sigma=(b-a)/2$), and Rademacher $\pm1$ signs all qualify [5]. The payoff is a clean Gaussian-looking tail *with a guarantee*:

$$P\big(S_n - E[S_n] \le -t\big) \;\le\; \exp\!\Big(-\frac{t^2}{2n\sigma^2}\Big).$$

**Reading it piece by piece:**
- **$S_n$** - the sum of $n$ independent sub-Gaussian terms, each with parameter $\sigma$.
- **$n\sigma^2$** - the variance proxy of the sum, which adds up just like real variances do (Chapter 7).
- **$t^2/(2n\sigma^2)$** - the squared number of standard deviations, halved: the same exponent as the Normal density.

### Bernstein's inequality: when the variance is tiny

Hoeffding only sees the *range* $[a,b]$, not how spread out the data really are. If events are rare - a click rate of 1%, a default rate of 0.5%, a fraud rate - the range is 1 but the variance is $p(1-p)\approx p$, much smaller, and Hoeffding wastes that. **Bernstein's inequality** [1] for independent, mean-zero terms with $|X_i|\le b$ and variance $\sigma^2$ each says

$$P\big(S_n \ge t\big)\;\le\;\exp\!\Big(-\frac{t^2/2}{\,n\sigma^2 + bt/3\,}\Big).$$

**Reading it piece by piece:**
- **$n\sigma^2$** - the true variance of the sum; when this dominates the denominator, the tail looks like the Normal tail with the *real* variance.
- **$bt/3$** - a correction for the maximum jump size, which makes the tail slightly heavier (Poisson-like) for large $t$.
- **$t^2/2$** - the numerator, the same quadratic as before.

The takeaway is qualitative: **use the variance when you know it**; for rare-event rates the improvement is dramatic (see the worked example).

### The union bound: from one question to many

For events $A_1,\dots,A_m$, $P(\bigcup_j A_j)\le\sum_j P(A_j)$ - simple, always true, and the glue that turns single-model guarantees into guarantees over a whole *set* of models. Combined with Hoeffding it gives the next section's result.

## Why this is the foundation of generalization guarantees (Chapter 22)

Suppose you try $m=|\mathcal H|$ candidate classifiers (hyperparameter settings, prompts, checkpoints) and pick the best on a validation set of $n$ examples. For one *fixed* model, Hoeffding bounds the gap between its validation accuracy and its true accuracy. But the chosen model is the *luckiest* of $m$, so we need all gaps to be small at once. The union bound over $m$ models gives, with probability at least $1-\delta$,

$$\max_{h\in\mathcal H}\big|\hat R(h)-R(h)\big| \;\le\; \sqrt{\frac{\ln m + \ln(2/\delta)}{2n}}.$$

**Reading it piece by piece:**
- **$\hat R(h),\ R(h)$** - the measured error on the sample and the true error of model $h$.
- **$\max_{h}$** - the worst gap over every candidate, which protects against selecting a model that only *looks* good.
- **$\ln m$** - the price of searching: it is only *logarithmic* in the number of candidates, so a million candidates cost about 14 nats, not a million times more data.
- **$\ln(2/\delta)$** - the usual confidence term.
- **$\sqrt{\cdot/n}$** - the $1/\sqrt n$ rate that appears everywhere in statistics.

This is the simplest **PAC-style (Probably Approximately Correct) bound**: with high probability, approximately correct [4]. For infinite classes, $\ln m$ is replaced by a complexity measure such as VC dimension or Rademacher complexity [4], but the architecture of the argument - concentration for one model, union bound over the class - is identical. It also explains Chapter 22's warning in numbers: the more things you try against the same validation set, the larger $\ln m$ and the less you can trust the winner's score.

## Concentration vs. the Central Limit Theorem

The CLT (Chapter 8) says $\sqrt n(\bar X_n-\mu)/\sigma$ is *approximately* standard Normal. It is usually more accurate than Hoeffding, but it is an approximation with no stated error at a given $n$, and it is least reliable exactly where it matters for risk: far in the tail. Concentration bounds are *looser* but *guaranteed*.

| Property | CLT | Hoeffding / Chernoff |
|---|---|---|
| Type of statement | approximation, $n\to\infty$ | inequality, every $n$ |
| Tail accuracy | good near the center, shaky far out | loose by a constant factor in the exponent |
| Needs | finite variance | boundedness or an MGF |
| Best used for | confidence intervals, p-values | worst-case guarantees, sample-size planning |

A good rule: use the CLT to *estimate* and concentration bounds to *certify*. When you must be able to say "this can never fail by more than X, except with probability $\delta$", only the inequality will do.

## Link to quant risk: probability of a large drawdown

Model daily returns of a strategy as independent, mean zero, each in $[-1\%,+1\%]$ (so sub-Gaussian with $\sigma=1\%$). After $n$ days the cumulative return $S_n$ obeys

$$P\big(S_n\le -L\big)\;\le\;\exp\!\Big(-\frac{L^2}{2n\sigma^2}\Big).$$

**Reading it piece by piece:**
- **$L$** - the loss level you fear (a 20% drawdown from the starting point).
- **$n\sigma^2$** - total variance accumulated over the horizon; it grows with $n$, so risk grows like $\sqrt n$, not $n$.
- **The exponent** - ties the probability to *how many standard deviations* $L$ is away: $L/(\sigma\sqrt n)$.

Two practical lessons for risk. First, **the bound is a worst-case ceiling, not an estimate** - the real Gaussian-style tail is smaller, so use the bound to size capital when you cannot trust a distributional model. Second, the inequality *only* holds under independence and boundedness. Real returns have fat tails and volatility clustering (dependence between days, the territory of Chapter 24), so Hoeffding-style bounds on raw returns can be badly optimistic during a crisis; Chebyshev, which assumes only a variance, is the fallback - at the cost of a very loose answer. Knowing *which* assumption each number rests on is the whole skill.

## Worked example - by hand, larger

**Question A (the coin).** You flip a fair coin $n=1000$ times. Bound the probability that the observed fraction of heads differs from 0.5 by at least $t=0.05$ (that is, at most 450 or at least 550 heads).

**Step 1 - Chebyshev.** The sample mean has variance $\sigma^2/n = 0.25/1000 = 0.00025$. So $P(|\bar X-0.5|\ge0.05)\le \frac{0.25}{1000\times0.05^2}=\frac{0.25}{2.5}=0.10$.

**Step 2 - Hoeffding.** $2e^{-2nt^2}=2e^{-2\times1000\times0.0025}=2e^{-5}=2\times0.006738=0.01348$. Already about 7 times tighter than Chebyshev.

**Step 3 - the truth.** The exact Binomial tail is $0.00173$, and the CLT estimate (standard error $\sqrt{0.25/1000}=0.01581$, so $t$ is $3.162$ standard errors out) is $2\times0.00078=0.00157$. The ordering is exactly what theory predicts: Chebyshev $0.10 >$ Hoeffding $0.0135 >$ exact $0.0017 \approx$ CLT $0.0016$.

**Question B (sample size).** How many labeled examples certify accuracy to within $\varepsilon=0.02$ with 95% confidence ($\delta=0.05$)? $n\ge\ln(40)/(2\times0.0004)=3.6889/0.0008=4611.1$, so **4,612 examples**. Chebyshev's worst case ($\sigma^2\le 1/4$) would demand $0.25/(0.0004\times0.05)=12{,}500$ - almost three times more.

**Question C (searching over 1,000 models).** With $m=1000$, $\varepsilon=0.05$, $\delta=0.05$: $n\ge(\ln1000+\ln40)/(2\times0.0025)=(6.9078+3.6889)/0.005=2119.3$, so **2,120 validation examples**. One fixed model would need only $737.8\to738$ - searching 1,000 models costs about 2.9 times more data, not 1,000 times.

**Question D (rare events: Bernstein vs. Hoeffding).** A fraud rate of $p=1\%$ over $n=10{,}000$ transactions gives mean count 100 and variance $n p(1-p)=99$. How likely are 130 or more frauds ($t=30$ above the mean)? Hoeffding (count form $e^{-2t^2/n}$): $e^{-0.18}=0.835$ - useless. Bernstein with $b\approx1$: $\exp\!\big(-\frac{450}{99+10}\big)=e^{-4.128}=0.0161$. The exact Binomial tail is $0.0022$. **Using the variance turned a vacuous bound into a meaningful one.**

**Question E (drawdown).** Daily moves of $\pm1\%$ for $n=100$ days, $L=20\%$: bound $=\exp(-0.04/(2\times100\times0.0001))=e^{-2}=0.1353$. The Gaussian tail ($L$ is 2 standard deviations out) is $0.0228$, and simulation gives about $0.027$. The bound is about five times too pessimistic - the cost of a *guarantee*.

**The takeaway: each rung of the ladder trades assumptions for sharpness - Markov (mean only) is crude, Chebyshev (variance) polynomial, Chernoff and Hoeffding exponential - and the right choice is the sharpest bound whose assumptions you can actually defend.**

## Figures

*No image is embedded for this chapter; the figure below is produced by the script.*

The script saves a figure to `/tmp/ch40_tails.png` comparing, on a log scale, the exact Binomial tail with the Chebyshev and Hoeffding bounds as the allowed deviation $t$ grows. Expect two parallel-looking exponential curves (exact and Hoeffding, separated by a constant factor) and Chebyshev falling far more slowly.

## Run it yourself

`book/code/ch40_concentration_inequalities.py` reproduces every number in the worked example: Markov and Chebyshev against an exponential and a Normal; Hoeffding, Chebyshev, exact Binomial and CLT for 1,000 coin flips; the sample-size formulas for one classifier and for a union over 1,000; the optimized Chernoff bound (finding $\lambda^*=\ln(0.65/0.35)$ numerically); and the drawdown comparison between the sub-Gaussian bound, the Gaussian tail, and a 200,000-path simulation. It runs headless in a few seconds.

```bash
python book/code/ch40_concentration_inequalities.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Test-set sizing and benchmark claims**: the $\ln(2/\delta)/(2\varepsilon^2)$ rule tells you how many evaluation examples you need before a one-point accuracy difference means anything (Chapter 41 builds on exactly this).
- **Generalization theory**: PAC and Rademacher bounds, the reason overfitting is controlled by model complexity relative to $n$, are concentration plus union bounds (Chapter 22).
- **Reinforcement learning and bandits**: UCB algorithms pick the arm with the highest mean plus a Hoeffding-style confidence radius $\sqrt{\ln(1/\delta)/(2n_a)}$ [6] - optimism in the face of uncertainty, quantified (Chapter 42 develops bandits in full).
- **Randomized algorithms and embeddings**: the Johnson-Lindenstrauss guarantee that random projections preserve distances, and sketching/hashing error bounds, are proven with Chernoff-type arguments.
- **Hyperparameter search**: the $\ln m$ term quantifies the winner's curse of trying many configurations against one validation set.

**In everyday, non-AI life:**

- **Polling**: "plus or minus 3 points at 95% confidence" with about 1,000 respondents is Hoeffding or the CLT in a headline.
- **Insurance and capital buffers**: an insurer pooling many independent small risks relies on exactly this exponential concentration to hold reserves far below the sum of worst cases.

## Check your understanding

- Why does Markov need $X\ge0$, and where in the derivation of Chebyshev does it get satisfied?
- Hoeffding says doubling $n$ *squares* the failure probability. Check this against $2e^{-2nt^2}$ and explain what it means for the cost of an extra digit of confidence versus an extra digit of accuracy.
- Why is the union bound's $\ln m$ term good news for hyperparameter search, and what does it still not protect you against?

## Exercises

### Exercise 1 - Markov and Chebyshev by hand
A server's response time has mean 200 ms and standard deviation 40 ms. (a) Bound $P(\text{time}\ge 600\text{ ms})$ with Markov. (b) Bound $P(|\text{time}-200|\ge 100)$ with Chebyshev.

<details><summary>Show solution</summary>

(a) $E[X]/a = 200/600 = 0.3333$: at most a third of requests can take 600 ms or longer.

(b) $100 = 2.5\sigma$, so $k=2.5$ and the bound is $1/k^2=1/6.25=0.16$. Equivalently $\sigma^2/100^2=1600/10000=0.16$. Note that Markov on this event would only say $200/300=0.667$ for $P(X\ge300)$; using the variance (more information) gives a much sharper answer even for a two-sided event.

</details>

### Exercise 2 - Sample size for an A/B metric
You measure a click-through indicator in $\{0,1\}$ and want the sample mean within $\varepsilon=0.01$ of the truth with probability 99% ($\delta=0.01$). How many samples does Hoeffding require?

<details><summary>Show solution</summary>

$n\ge\ln(2/\delta)/(2\varepsilon^2)=\ln(200)/(2\times0.0001)=5.2983/0.0002=26{,}491.5$, so **26,492 samples**. Note how 99% confidence at one percentage point costs about 5.7 times more than the 95%/two-point example (4,612) mostly because of the $1/\varepsilon^2$ term (4x) rather than the confidence term ($\ln 200/\ln 40 = 1.44$x).

</details>

### Exercise 3 - Search cost with a union bound
You compare $m=50$ prompt templates on $n=3000$ held-out questions. With probability 95%, what is the largest gap between measured and true accuracy that could affect *any* of them?

<details><summary>Show solution</summary>

$\varepsilon=\sqrt{(\ln50+\ln40)/(2n)}=\sqrt{(3.9120+3.6889)/6000}=\sqrt{0.0012668}=0.0356$. So all 50 measured accuracies are within about **3.6 points** of their true values at once. A single fixed template would be within $\sqrt{3.6889/6000}=0.0248$, i.e. 2.5 points - the search for the best of 50 costs about one extra point of uncertainty.

</details>

### Exercise 4 - Conceptual: when not to trust Hoeffding
A trading strategy's daily PnL is occasionally -15% in a single day, but is usually within $\pm1\%$. Why can an analyst who fits a $[-1\%,1\%]$ range and applies the drawdown bound get badly misled, and which assumption should they revisit?

<details><summary>Show solution</summary>

The bound requires the variables to be **bounded within the assumed range** and **independent**. A -15% day violates the range outright, so the sub-Gaussian parameter $\sigma=1\%$ is wrong by an order of magnitude; the true tails are heavier than any Gaussian-like bound allows. Volatility clustering also breaks independence: bad days arrive together, so the variance of the sum exceeds $n\sigma^2$. Revisit the boundedness assumption first, and fall back to Chebyshev (variance only) or to a heavy-tailed model. The lesson: a bound is only as trustworthy as its hypotheses.

</details>

## What's next

Chapter 41, **Evaluating Models and LLMs Statistically**, puts these bounds to work on the question every practitioner faces: given a benchmark score, how much can you trust it, and is model A really better than model B? You will turn the $1/\sqrt n$ rate into confidence intervals, paired tests, and sample-size plans for real evaluations.

## References

[1] Boucheron, S., Lugosi, G., Massart, P. (2013). *Concentration Inequalities: A Nonasymptotic Theory of Independence*. Oxford University Press. ISBN 978-0-19-953525-5. <https://doi.org/10.1093/acprof:oso/9780199535255.001.0001>

[2] Chernoff, H. (1952). A Measure of Asymptotic Efficiency for Tests of a Hypothesis Based on the Sum of Observations. *The Annals of Mathematical Statistics*, 23(4), 493-507. <https://doi.org/10.1214/aoms/1177729330>

[3] Hoeffding, W. (1963). Probability Inequalities for Sums of Bounded Random Variables. *Journal of the American Statistical Association*, 58(301), 13-30. <https://doi.org/10.1080/01621459.1963.10500830>

[4] Shalev-Shwartz, S., Ben-David, S. (2014). *Understanding Machine Learning: From Theory to Algorithms*. Cambridge University Press. ISBN 978-1-107-05713-5. <https://doi.org/10.1017/CBO9781107298019>

[5] Vershynin, R. (2018). *High-Dimensional Probability: An Introduction with Applications in Data Science*. Cambridge University Press. ISBN 978-1-108-41519-4. <https://doi.org/10.1017/9781108231596>

[6] Auer, P., Cesa-Bianchi, N., Fischer, P. (2002). Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning*, 47(2-3), 235-256. <https://doi.org/10.1023/A:1013689704352>
