# Chapter 41: Evaluating Models and LLMs Statistically

## The idea this chapter builds toward

A new model scores 82.0% on a benchmark; the old one scored 78.0%. The release notes say "state of the art." Is it? Maybe. But the benchmark has a finite number of questions, the questions are not independent, the models were run with one random seed each, the comparison was one of dozens tried on the same leaderboard, and a language model may even have graded its own answers. Every one of those facts is a *statistical* fact from an earlier chapter: a binomial proportion (Chapter 5), a confidence interval (Chapter 11), a hypothesis test (Chapter 12), a bootstrap (Chapter 18), multiple testing (Chapter 12), calibration and loss (Chapters 10 and 21), and the concentration bounds of Chapter 40. This chapter assembles them into one disciplined workflow for answering the only question that matters: **is model A really better than model B, or did we get lucky on this test set?**

> **Intuition, in one breath:** a benchmark score is not a fact about the model, it is a noisy measurement of the model made with a finite, slightly-correlated sample of questions - so every score deserves an error bar, and every "A beats B" deserves a test that accounts for how the two scores were produced.

## A benchmark score is a binomial proportion

Suppose a model answers $n$ independent questions, each correct with unknown probability $p$. The number correct $K$ is Binomial$(n,p)$ and the reported accuracy is $\hat p=K/n$. Its standard error is $\sqrt{\hat p(1-\hat p)/n}$, which is at most $0.5/\sqrt n$ (the use of such standard errors for language-model evaluations is laid out in [1]). With 1,000 questions and $\hat p=0.78$:

$$\text{SE}=\sqrt{\frac{0.78\times0.22}{1000}}=0.0131,\qquad \hat p\pm1.96\,\text{SE}=0.78\pm0.0257=(0.754,\ 0.806).$$

So a "78%" model is statistically anywhere from 75.4% to 80.6%. This **Wald interval** is the Chapter 11 recipe, and it is adequate for large $n$ with $\hat p$ away from 0 and 1. It fails exactly where AI evaluation lives: small test sets and accuracies near the ceiling. With 48 correct out of 50, the Wald interval is $(0.906,\ 1.014)$ - an upper end above 100%, which is nonsense.

### The Wilson interval

The **Wilson score interval** [2] inverts the test instead of plugging in $\hat p$ for $p$, which keeps it inside $[0,1]$ and gives far better coverage [3]:

$$\tilde p=\frac{\hat p+\dfrac{z^2}{2n}}{1+\dfrac{z^2}{n}},\qquad \text{half-width}=\frac{z}{1+\dfrac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}.$$

**Reading it piece by piece:**
- **$z$** - the Normal critical value, 1.96 for a 95% interval.
- **$\hat p$** - the observed accuracy.
- **$\tilde p$** - the interval centre: the estimate pulled slightly toward 0.5, by an amount that fades as $n$ grows (a pseudo-count idea, close in spirit to the Beta prior of Chapter 17).
- **$z^2/n$ terms** - small-sample corrections that vanish as $n\to\infty$, so Wilson matches Wald on big benchmarks.
- **The extra $z^2/(4n^2)$** - keeps the width positive even when $\hat p$ is 0 or 1, so a perfect score still has uncertainty.

For 48/50: $z^2=3.8416$, $\tilde p=(0.96+0.03842)/(1.07683)=0.9272$ and the half-width is $0.0618$, giving $(0.865,\ 0.989)$ - a believable interval that says "somewhere between 86.5% and 98.9%", not "above 100%". **Default to Wilson for accuracy intervals; it costs nothing.**

<div class="lab" data-lab="ci-coverage"></div>

## Is model A really better than model B? Use the pairing

The most common mistake is to compute two intervals, see that they overlap or not, and declare a winner. Both models answered the *same* questions, so their results are positively correlated: an easy question is easy for both. Comparing them as if they were two independent samples throws that correlation away, inflating the noise. The right unit is the **per-question difference**.

Build a $2\times2$ table of how the two models did on each question. Only the **discordant** questions - where exactly one model was right - carry information about which is better. If A and B are equally good, each discordant question is a fair coin flip toward A or toward B. That is **McNemar's test** [4]: with $b$ questions only A got right and $c$ only B got right,

$$\begin{aligned}\chi^2&=\frac{(b-c)^2}{b+c}\quad\text{(1 degree of freedom)},\\[4pt] \widehat{\text{SE}}(\hat p_A-\hat p_B)&=\frac{\sqrt{b+c-(b-c)^2/n}}{n}.\end{aligned}$$

**Reading it piece by piece:**
- **$b,\ c$** - the two off-diagonal counts: A-only correct and B-only correct.
- **$b-c$** - the net advantage of A in questions, which is $n(\hat p_A-\hat p_B)$.
- **$b+c$** - the number of discordant questions; questions both models got right or both got wrong contribute nothing.
- **$\chi^2$** - the squared signal-to-noise ratio; a value above 3.84 is significant at 5%.
- **The SE formula** - shows that noise depends on the discordant count, not on the number of agreements, so highly similar models are easy to compare precisely.

### The paired bootstrap

When the metric is not an accuracy (F1, BLEU, win-rate, a rubric score) there is no neat formula, so use Chapter 18's bootstrap but keep the pairing: **resample question indices** with replacement, recompute *both* models' metric on the *same* resampled questions, and record the difference. Repeat several thousand times; the 2.5th and 97.5th percentiles of the differences form a 95% interval (the case for paired analysis of question-level differences is made in [1]). Because both models see identical resamples, the question-difficulty noise cancels, just as in McNemar.

<div class="lab" data-lab="bootstrap"></div>

## Questions that share a source are not independent

Benchmarks are rarely 1,000 independent draws. Ten questions come from the same Wikipedia article, five from one coding problem, twenty from one reading passage. A model that misunderstands the passage fails all twenty. Observations in the same **cluster** are positively correlated, and the effective sample size is smaller than the question count. With $m$ questions per cluster and within-cluster correlation $\rho$, the **design effect** [5] is

$$\text{DEFF}=1+(m-1)\rho,\qquad n_{\text{eff}}=\frac{n}{\text{DEFF}},\qquad \text{SE}_{\text{cluster}}=\text{SE}_{\text{naive}}\sqrt{\text{DEFF}}.$$

**Reading it piece by piece:**
- **$m$** - the number of questions sharing a source (cluster size).
- **$\rho$** - the intra-cluster correlation, 0 if clusters are irrelevant and 1 if everything in a cluster succeeds or fails together.
- **DEFF** - how much the variance is inflated relative to independent sampling.
- **$n_{\text{eff}}$** - the number of *truly independent* questions your data are worth.

With $n=1000$, $m=10$, $\rho=0.3$: $\text{DEFF}=1+9\times0.3=3.7$, so $n_{\text{eff}}=270$ and the standard error grows from $0.0131$ to $0.0131\times\sqrt{3.7}=0.0252$ - the 95% interval is almost twice as wide. In practice, compute the standard error by **bootstrapping clusters** (resample sources, not questions) or use the cluster-robust standard errors that regression packages offer (Chapter 15). Ignoring clustering is the single most common source of overconfident benchmark claims.

## Seeds, sampling, and run-to-run variance

A *test-set* error bar captures which questions you drew. There is a second, independent source of noise: the *training and inference* randomness - initialization, data order, dropout, sampling temperature. Two runs of the same recipe can differ measurably, and the size of that spread has been measured for LLM benchmarks [6]. Treat the seed as another random draw: train or evaluate $r$ times, report the mean and the standard error of the mean $s/\sqrt r$, and use a $t$ interval (Chapter 11) because $r$ is small.

Five seeds give accuracies $0.81, 0.78, 0.83, 0.80, 0.79$: mean $0.802$, standard deviation $s=0.0192$, standard error $0.0192/\sqrt5=0.0086$, and with $t_{0.975,4}=2.776$ the interval is $0.802\pm0.0239=(0.778,\ 0.826)$. A claimed "+1.5 points from our trick" is well inside that run-to-run spread; **a single-seed improvement smaller than the seed-to-seed standard deviation is not evidence.** The same logic applies to sampled generations: evaluate at temperature 0, or average several samples.

## Calibration: does 80% confident mean 80% right?

Accuracy is not the whole story. A model that says "I am 95% sure" and is right 70% of the time is dangerous even if its accuracy is fine, since downstream systems (abstention, human review, retrieval triggers) act on the confidence. **Calibration** asks whether predicted probabilities match observed frequencies. Two standard summaries (ECE as popularized for neural networks in [7, 8], the Brier score from [9]):

$$\text{ECE}=\sum_{b=1}^{B}\frac{n_b}{N}\,\big|\,\text{acc}(b)-\text{conf}(b)\,\big|,\qquad \text{Brier}=\frac1N\sum_{i=1}^{N}(\hat p_i-y_i)^2.$$

**Reading it piece by piece:**
- **Bins $b=1..B$** - group predictions by confidence (e.g. ten bins of width 0.1).
- **$\text{conf}(b),\ \text{acc}(b)$** - the average stated confidence and the actual accuracy within bin $b$.
- **$n_b/N$** - the share of predictions in that bin, so busy bins count more.
- **$|\text{acc}-\text{conf}|$** - the calibration gap; 0 means perfectly calibrated.
- **$\hat p_i,\ y_i$** - the predicted probability and the 0/1 outcome for example $i$; Brier is the mean squared error of probabilities, a *proper scoring rule* that rewards both calibration and sharpness.

**Hand example (ECE).** Three bins: 100 predictions at confidence 0.60 with accuracy 0.50; 200 at 0.80 with accuracy 0.70; 100 at 0.95 with accuracy 0.90. ECE $=\frac{100(0.10)+200(0.10)+100(0.05)}{400}=\frac{35}{400}=0.0875$: the model is on average 8.75 points overconfident. **Hand example (Brier).** Predictions $0.9, 0.8, 0.3, 0.6$ for outcomes $1,1,0,0$: squared errors $0.01, 0.04, 0.09, 0.36$, mean $0.125$. ECE has caveats (it depends on binning and is itself noisy with few samples), so report it with an interval and prefer Brier or log-loss when you want a single proper score.

## A/B testing model versions: power and sample size

Offline benchmarks are one thing; the real test is an online A/B experiment (Chapter 12): route a fraction of traffic to the new model and compare a success rate. Before launching, decide the **minimum effect worth detecting** $\Delta$, the significance level $\alpha$ (usually 0.05) and the **power** $1-\beta$ (usually 0.80, the chance you detect an effect that is truly there). The sample size per arm for two proportions $p_1,p_2$ is

$$n\;\approx\;\frac{(z_{1-\alpha/2}+z_{1-\beta})^2\,\big[p_1(1-p_1)+p_2(1-p_2)\big]}{(p_2-p_1)^2}.$$

**Reading it piece by piece:**
- **$z_{1-\alpha/2}=1.96$** - the significance cutoff for a two-sided test; stricter $\alpha$ means more data.
- **$z_{1-\beta}=0.8416$** - the extra margin that buys 80% power.
- **$p_1(1-p_1)+p_2(1-p_2)$** - the combined binomial variance of the two arms.
- **$(p_2-p_1)^2$** - the squared effect size in the denominator: halving the detectable difference quadruples $n$, echoing Chapter 40's $1/\varepsilon^2$.

To detect a lift from 70% to 72%: $(2.8016)^2\times(0.21+0.2016)/0.0004=7.849\times0.4116/0.0004=8{,}076.5$, so **8,077 users per arm**. A paired design (same prompts shown to both models, discordant rate 10%) needs only about 1,960 prompts for the same lift - pairing is a free multiplier on power. Pre-register $n$ and do not "peek" and stop when $p<0.05$: that inflates false positives well beyond 5%.

## Leaderboards and multiple comparisons

If you compare 20 model variants against a baseline at $\alpha=0.05$ each, the chance of *at least one* false "significant win" is $1-0.95^{20}=0.642$. A leaderboard with hundreds of entries, or a team that tries many prompts and keeps the best, is a multiple-comparison machine and the top score is biased upward (the winner's curse of Chapter 27). Three standard corrections (Chapter 12 introduced the idea):

- **Bonferroni**: reject only if $p\le\alpha/m$; with 20 tests the per-test level is $0.0025$. Simple, conservative.
- **Holm** [10]: sort p-values, compare the smallest to $\alpha/m$, the next to $\alpha/(m-1)$, and so on, stopping at the first failure. Uniformly more powerful than Bonferroni, same guarantee.
- **Benjamini-Hochberg (BH)** [11]: controls the *false discovery rate*, the expected fraction of false claims among those you make. Find the largest $k$ with $p_{(k)}\le \alpha k/m$ and reject the $k$ smallest.

With eight sorted p-values $0.001, 0.008, 0.012, 0.03, 0.04, 0.2, 0.5, 0.7$: Bonferroni's cutoff is $0.00625$, so only the first is rejected; Holm also stops after one ($0.008>0.05/7=0.0071$); BH thresholds are $0.00625, 0.0125, 0.01875, 0.025,\dots$ and the third p-value ($0.012\le0.01875$) passes while the fourth ($0.03>0.025$) fails, so BH rejects **three**. Choose the correction by the cost of a false positive: strict (Bonferroni/Holm) for a deployment decision, BH for exploratory screening.

## Code generation: the pass@k estimator

For code and math, a model is often sampled $k$ times and counted correct if *any* sample passes the tests. The naive way to estimate pass@$k$ is to draw exactly $k$ samples per problem, which is high-variance. The **unbiased estimator** of Chen et al. [12] draws $n\ge k$ samples per problem, counts $c$ correct, and computes

$$\text{pass@}k=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},$$

then averages over problems.

**Reading it piece by piece:**
- **$n,\ c$** - samples drawn and samples that passed for one problem.
- **$\binom{n}{k}$** - the number of ways to pick $k$ of the $n$ samples.
- **$\binom{n-c}{k}$** - the ways to pick $k$ samples that are *all failures*.
- **The ratio** - the probability a random $k$-subset contains no success; one minus it is the chance of at least one.

With $n=20$ samples and $c=5$ correct: pass@1 $=1-15/20=0.25$; pass@5 $=1-\binom{15}{5}/\binom{20}{5}=1-3003/15504=0.8063$; pass@10 $=1-3003/184756=0.9837$. The naive plug-in $1-(1-c/n)^k$ gives $0.7627$ and $0.9437$ because it treats samples as drawn with replacement; the estimator above corrects that. Report an interval too: bootstrap over *problems*, since the problems, not the samples, are the independent units.

## LLM-as-judge: noise and agreement

Using a strong model to grade outputs is cheap and scalable, but the judge is itself a noisy measurement instrument with biases (preference for longer answers, for its own style, for the first option shown) [13]. Before trusting it, measure agreement against human labels on a calibration set. Raw agreement is misleading when one label is common, so use **Cohen's kappa** [14], which subtracts the agreement expected by chance:

$$\kappa=\frac{p_o-p_e}{1-p_e}.$$

**Reading it piece by piece:**
- **$p_o$** - observed agreement, the fraction of items where judge and human gave the same label.
- **$p_e$** - chance agreement, computed from each rater's marginal rates: $p_e=\sum_\text{labels} P_\text{judge}(\ell)P_\text{human}(\ell)$.
- **$p_o-p_e$** - agreement above chance.
- **$1-p_e$** - the maximum possible agreement above chance, so $\kappa=1$ is perfect and $\kappa=0$ is no better than guessing.

**Hand example.** 100 items: both say "good" on 40, both "bad" on 30, judge good/human bad on 10, judge bad/human good on 20. Then $p_o=0.70$; the judge says good 50% of the time and the human 60%, so $p_e=0.5\times0.6+0.5\times0.4=0.50$ and $\kappa=0.20/0.50=0.40$. Despite 70% raw agreement the judge is only "moderately" aligned (values of 0.4-0.6 are conventionally moderate, above 0.8 near perfect [15]). Judge noise is *extra* measurement error: if the judge is wrong 15% of the time at random, observed win-rates shrink toward 50% and confidence intervals must be widened. Mitigations: randomize answer order, average several judge samples, use rubrics, and validate on a human-labelled subset with its own interval.

## The workflow: is A really better than B?

1. **Fix the question before looking.** Metric, the minimum difference that matters, $\alpha$, and the number of comparisons.
2. **Size the evaluation.** Use the Hoeffding or power formula (Chapter 40 and above) to check that your benchmark can *resolve* the difference at all.
3. **Pair the models.** Evaluate both on identical questions and prompts, with the same decoding settings.
4. **Respect the structure.** Cluster the standard errors by source, repeat over seeds, bootstrap over the independent unit.
5. **Test and quantify.** McNemar or paired bootstrap for the difference; report the effect with an interval, not just a p-value.
6. **Correct for the search.** Apply Holm or BH if you tried several variants, and keep a final untouched test set.
7. **Check what accuracy hides.** Calibration (ECE, Brier) and judge agreement if an LLM graded.

## Worked example - by hand, larger

Models A and B answer the same 500 questions. Both right: 350. Only A right: $b=60$. Only B right: $c=40$. Both wrong: 50.

**Step 1 - scores.** $\hat p_A=(350+60)/500=0.82$, $\hat p_B=(350+40)/500=0.78$, difference $0.04$.

**Step 2 - the naive (unpaired) test.** $\text{SE}=\sqrt{0.82\times0.18/500+0.78\times0.22/500}=\sqrt{0.000295+0.000343}=0.0253$, so $z=0.04/0.0253=1.58$ and $p=0.113$. Not significant - this analyst would conclude "no evidence".

**Step 3 - McNemar.** Only the 100 discordant questions matter: $\chi^2=(60-40)^2/100=4.0$, giving $p=0.0455$ (the exact binomial version, $60$ of $100$ with $p=0.5$, gives $p=0.0569$ - borderline). The paired standard error is $\sqrt{100-400/500}/500=\sqrt{99.2}/500=0.0199$, versus $0.0253$ unpaired, so $z=0.04/0.0199=2.01$.

**Step 4 - the paired bootstrap.** Resampling the 500 per-question differences (+1, 0, or -1) 5,000 times gives a 95% interval of about $(0.000,\ 0.080)$: the lower end touches zero, consistent with a p-value hovering around 0.05.

**Step 5 - add the structure.** If those 500 questions come from 50 sources of 10 questions with $\rho=0.3$, then DEFF $=3.7$ and the standard error of the difference inflates by $\sqrt{3.7}=1.92$, to about $0.038$; now $z\approx1.05$ and the same $+4$ points is *not* distinguishable from noise. Add that a 20-variant search produced this "winner", and Bonferroni would demand $p\le0.0025$.

**Step 6 - what to say.** "A scored 4 points higher (82.0% vs 78.0%, paired difference 95% CI about 0 to 8 points, McNemar $p=0.046$ ignoring clustering); evidence is suggestive, not conclusive, and a benchmark of roughly 2,000 questions would be needed to resolve a 2-point gap."

**The takeaway: the same four-point gap is "no evidence", "borderline significant" or "noise" depending only on whether you pair the models, respect clustering and account for how many comparisons you ran - so the evaluation design matters as much as the score.**

## Run it yourself

`book/code/ch41_evaluating_models_and_llms.py` reproduces every number above: Wald vs. Wilson intervals (including 48/50), McNemar with the exact test and the unpaired z-test and a paired bootstrap, the clustered design-effect with a simulation confirming the inflated standard deviation, ECE and Brier (hand example and an overconfident simulated model), the A/B sample-size calculations for independent and paired designs, Bonferroni/BH on a toy leaderboard, the pass@k estimator against the naive plug-in, and Cohen's kappa. It runs headless in a couple of seconds and writes no files.

```bash
python book/code/ch41_evaluating_models_and_llms.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Honest benchmark reporting**: papers and model cards that give Wilson or bootstrap intervals, paired comparisons and seed variance let readers tell real progress from noise.
- **Release gating**: A/B tests with pre-computed sample sizes decide whether a new model ships, and calibration checks decide whether its confidence can be trusted for abstention or routing.
- **Code and reasoning models**: pass@k with problem-level bootstrap is the standard way to report generation quality under sampling.
- **LLM-as-judge pipelines**: kappa against human labels is the sanity check that makes cheap automated evaluation legitimate (Chapters 37 and 38 rely on the same preference-quality assumptions).
- **Leaderboard hygiene**: multiple-comparison control and held-out test sets are the defence against Chapter 27's over-optimization of a public benchmark.

**In everyday, non-AI life:**

- **Reading a clinical or product trial**: "treatment beat placebo" means little without the interval, the sample size and how many outcomes were tried.
- **Choosing between two apps, routes, or recipes**: comparing them on the *same* days or the same dishes (a paired design) tells you far more from far fewer trials than comparing different days.

## Check your understanding

- Why does the Wilson interval stay inside $[0,1]$ while the Wald interval can exceed 1, and when do the two agree?
- Two models agree on 90% of questions. Why does that make a paired test much more powerful than an unpaired one, and which cells of the $2\times2$ table does McNemar use?
- A benchmark has 2,000 questions in 100 passages. Why is "$n=2000$" the wrong sample size for the standard error, and what is a sensible estimate if $\rho=0.2$?

## Exercises

### Exercise 1 - Wilson interval for a small test set
A model gets 18 of 20 questions right. Compute the Wald and Wilson 95% intervals.

<details><summary>Show solution</summary>

$\hat p=0.9$. Wald: $\text{SE}=\sqrt{0.9\times0.1/20}=0.0671$, interval $0.9\pm0.1315=(0.768,\ 1.031)$ - exceeds 1. Wilson: $z^2=3.8416$, $z^2/n=0.19208$, centre $=(0.9+0.09604)/1.19208=0.8355$, half-width $=\frac{1.96}{1.19208}\sqrt{0.0045+0.0024010}=1.6441\times0.08307=0.1366$. Interval $(0.699,\ 0.972)$. With only 20 questions the honest range is about 70% to 97%.

</details>

### Exercise 2 - McNemar by hand
On 200 shared questions, A is right and B wrong on 30, B right and A wrong on 14. Compute $\chi^2$ and the unadjusted conclusion at 5%.

<details><summary>Show solution</summary>

$\chi^2=(30-14)^2/(30+14)=256/44=5.818$, which exceeds 3.84 (p about 0.016), so A is significantly better at the 5% level. The accuracy difference is $(30-14)/200=0.08$, i.e. 8 percentage points. Only the 44 discordant questions mattered; the other 156 are irrelevant to the test.

</details>

### Exercise 3 - Sample size for a leaderboard gap
You want to detect a 3-point improvement, from 80% to 83%, with 95% confidence and 80% power in an independent-groups A/B test. How many examples per arm?

<details><summary>Show solution</summary>

$n=(1.96+0.8416)^2\times[0.8\times0.2+0.83\times0.17]/0.03^2=7.849\times(0.16+0.1411)/0.0009=7.849\times0.3011/0.0009=2625.9$, so **2,626 per arm**. Detecting a 1.5-point gap would need about four times that, roughly 10,500.

</details>

### Exercise 4 - Cohen's kappa and a lazy judge
A judge labels 90 of 100 items "good", a human labels 90 of 100 "good", and they agree on 82 items. Compute $p_o$, $p_e$ and $\kappa$, and interpret.

<details><summary>Show solution</summary>

$p_o=0.82$. Chance agreement: $p_e=0.9\times0.9+0.1\times0.1=0.81+0.01=0.82$. So $\kappa=(0.82-0.82)/(1-0.82)=0$. An 82% agreement rate sounds good but is exactly what two raters who both say "good" 90% of the time would match by chance - the judge adds no information about *which* items are good. This is why raw agreement is reported alongside kappa.

</details>

### Exercise 5 - Conceptual: an overlap is not a test
Model A scores 80.0% (95% CI 77.5-82.5) and B scores 82.0% (79.5-84.5) on the same test set; the intervals overlap, so a colleague says "no difference". Why is that reasoning unreliable, and what would you do?

<details><summary>Show solution</summary>

Overlapping separate intervals do not imply a non-significant difference: the right interval is for the *difference*, whose standard error is $\sqrt{\text{SE}_A^2+\text{SE}_B^2}$ if independent (smaller than the sum of half-widths) and even smaller if the models are positively correlated on the same questions, as they are here. Run a paired test (McNemar, or a paired bootstrap on the per-question differences) and report the difference with its own interval. The overlap could easily coexist with $p<0.05$.

</details>

## What's next

Chapter 42, **Bandits and Thompson Sampling**, moves from *measuring* options after the fact to *choosing* among them while you learn: the same confidence-interval logic of this chapter, used online to decide which model, prompt or arm to try next.

## References

[1] Miller, E. (2024). Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv preprint. <https://arxiv.org/abs/2411.00640>

[2] Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association*, 22(158), 209-212. <https://doi.org/10.1080/01621459.1927.10502953>

[3] Brown, L. D., Cai, T. T., DasGupta, A. (2001). Interval Estimation for a Binomial Proportion. *Statistical Science*, 16(2), 101-133. <https://doi.org/10.1214/ss/1009213286>

[4] McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*, 12(2), 153-157. <https://doi.org/10.1007/BF02295996>

[5] Kish, L. (1965). *Survey Sampling*. John Wiley & Sons, New York. <https://openlibrary.org/works/OL2512606W>

[6] Madaan, L., Singh, A. K., Schaeffer, R., Poulton, A., Koyejo, S., Stenetorp, P., et al. (2024). Quantifying Variance in Evaluation Benchmarks. arXiv preprint. <https://arxiv.org/abs/2406.10229>

[7] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70. <https://arxiv.org/abs/1706.04599>

[8] Naeini, M. P., Cooper, G. F., Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *Proceedings of the 29th AAAI Conference on Artificial Intelligence*. <https://doi.org/10.1609/aaai.v29i1.9602>

[9] Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1), 1-3. <https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2>

[10] Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70. <https://www.jstor.org/stable/4615733>

[11] Benjamini, Y., Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289-300. <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>

[12] Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. de O., Kaplan, J., et al. (2021). Evaluating Large Language Models Trained on Code. arXiv preprint. <https://arxiv.org/abs/2107.03374>

[13] Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track*. <https://arxiv.org/abs/2306.05685>

[14] Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1), 37-46. <https://doi.org/10.1177/001316446002000104>

[15] Landis, J. R., Koch, G. G. (1977). The Measurement of Observer Agreement for Categorical Data. *Biometrics*, 33(1), 159-174. <https://doi.org/10.2307/2529310>
