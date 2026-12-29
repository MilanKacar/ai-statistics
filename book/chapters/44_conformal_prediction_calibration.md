# Chapter 44: Conformal Prediction and Calibrated Uncertainty - Honest Error Bars for Any Model

## The idea this chapter builds toward

Chapter 11 gave you confidence intervals for a *parameter*, and they leaned on a distributional story (Normal errors, a CLT, a known formula). But in AI the question is usually different: not "where is the true mean?" but "**how wrong could this one prediction be?**" A neural network, a gradient-boosted forest, or a language model hands you a point answer with no guarantee attached, and its own confidence scores (Chapter 25's softmax probabilities) are often badly miscalibrated. This chapter delivers a remarkable fix called **conformal prediction** [1, 2]: wrap *any* trained model, hold out a modest calibration set, and produce prediction intervals or prediction sets with a **finite-sample, distribution-free coverage guarantee** - no Gaussian assumption, no assumption that the model is correct, and a proof that fits on half a page using nothing but ranks (Chapter 4's symmetry arguments and the order statistics). We then connect to the older, complementary idea of **calibration** (temperature scaling, reliability diagrams) and to uncertainty for LLMs.

> **Intuition, in one breath:** look at how wrong the model was on data it hasn't trained on, take a high quantile of those errors, and use that quantile as your error bar for the next case - exchangeability alone guarantees the bar is right often enough.

## Two different promises: calibration versus coverage

It helps to separate two ideas that are constantly confused.

- **Calibration** is a statement about *probabilities*: among all cases where the model says "80% confident," it should be right 80% of the time. It is a property of the model's output scores, and it is only checkable in aggregate (bins of similar confidence).
- **Coverage** is a statement about *sets*: the interval or set you output should contain the truth with probability at least $1-\alpha$, where you choose $\alpha$ (say 0.1). It is a property of a *procedure*, and conformal methods make it hold in finite samples.

A model can be accurate but overconfident (poorly calibrated), and a calibrated model can still give a useless, wide interval. Both tools belong in your kit, and this chapter builds each from first principles.

## The setting and the one assumption: exchangeability

Let $(X_1,Y_1),\dots,(X_n,Y_n)$ be a **calibration set** and $(X_{n+1},Y_{n+1})$ a new test point. The only assumption is **exchangeability** [1]: the joint distribution of the $n+1$ pairs does not change if you shuffle their order. IID data is exchangeable (Chapter 5), so you already satisfy it in the usual supervised setting. (Time series with drift, covariate shift, and adversarial inputs violate it - the section on limits below says what to do.)

Train your model $\hat f$ on a *separate* training split - this is **split conformal prediction** [3, 4]. Define a **nonconformity score** $s(x,y)$ measuring how badly the model fits a pair. For regression the standard choice is the absolute residual:

$$s(x,y) = |y - \hat f(x)|.$$

Compute $s_i = s(X_i,Y_i)$ on the $n$ calibration points. Then the conformal threshold is the finite-sample-corrected quantile

$$\hat q = \text{the } \lceil (n+1)(1-\alpha)\rceil\text{-th smallest of } s_1,\dots,s_n, \qquad C(x) = [\hat f(x)-\hat q,\ \hat f(x)+\hat q].$$

**Reading it piece by piece:**
- **$\hat f$** - any pretrained predictor; conformal never looks inside it.
- **$s_i$** - the calibration residuals, honest because $\hat f$ never saw those points during training.
- **$\alpha$** - the miscoverage rate you tolerate; $\alpha=0.1$ asks for 90% coverage.
- **$\lceil (n+1)(1-\alpha)\rceil$** - the rank of the order statistic used; note the $n+1$, which is what makes the guarantee exact rather than approximate.
- **$C(x)$** - the prediction interval, the same half-width $\hat q$ everywhere.

If $\lceil (n+1)(1-\alpha)\rceil > n$ you cannot reach the level with so few points and the honest answer is the infinite interval. For instance with $n=9$ and $\alpha=0.05$ you need rank $\lceil 9.5\rceil = 10 > 9$.

## The coverage guarantee - a proof sketch using only ranks

Here is the whole argument. Under exchangeability the $n+1$ scores $s_1,\dots,s_n,s_{n+1}$ (the last for the unseen test point, with its true $Y_{n+1}$) are exchangeable too. Assume for simplicity no ties. Then the **rank** of $s_{n+1}$ among all $n+1$ scores is uniformly distributed over $\{1,\dots,n+1\}$ - every position is equally likely, by symmetry. The test point is covered exactly when $s_{n+1}\le \hat q$, i.e. when its rank is at most $k=\lceil (n+1)(1-\alpha)\rceil$:

$$P\big(Y_{n+1}\in C(X_{n+1})\big) = P(\text{rank}(s_{n+1})\le k) = \frac{k}{n+1}\ \ge\ 1-\alpha.$$

The inequality holds because $k\ge (n+1)(1-\alpha)$ by the ceiling. With continuous scores the guarantee is also an upper bound:

$$1-\alpha\ \le\ P(Y_{n+1}\in C(X_{n+1}))\ \le\ 1-\alpha+\frac{1}{n+1}.$$

So conformal intervals are valid *and* not wastefully conservative (this is the standard split-conformal guarantee [4], stated as a theorem in [2]). Two subtleties matter in practice:

1. The guarantee is **marginal**: averaged over the draw of calibration set *and* test point. It does not say the interval covers 90% for every subgroup of inputs. A model that is hopeless on one region can be over-covering elsewhere and still hit 90% on average.
2. For one fixed calibration set, the realized coverage is itself random. Specifically it follows a Beta distribution [5]:

$$\text{Coverage}\mid \text{calibration set}\ \sim\ \text{Beta}\big(k,\ n+1-k\big),$$

with mean $k/(n+1)$ and spread shrinking like $1/\sqrt n$ (Chapter 6's Beta, Chapter 17's conjugate world). With $n=99$ and $\alpha=0.1$ this is Beta(90, 10), mean 0.90, sd 0.030 - so *occasionally* a calibration set gives you 85%. To be safe at "90% with high probability" use more calibration data, not a fancier method.

<div class="lab" data-lab="ci-coverage"></div>

*Play with the coverage lab above: it is the same long-run-frequency picture as Chapter 11's intervals, and here the finite-sample Beta wobble is the analogue of the miss rate you see in small samples.*

## Worked example - by hand, tiny

Let a model predict a quantity, and let its absolute residuals on $n=9$ held-out calibration points be

$$0.4,\ 1.1,\ 0.7,\ 2.3,\ 0.2,\ 1.6,\ 0.9,\ 0.5,\ 1.3.$$

We want $\alpha=0.2$ (80% coverage).

**Step 1 - the rank.** $k=\lceil (n+1)(1-\alpha)\rceil = \lceil 10\times 0.8\rceil = 8$.

**Step 2 - sort.** $0.2,\ 0.4,\ 0.5,\ 0.7,\ 0.9,\ 1.1,\ 1.3,\ 1.6,\ 2.3$.

**Step 3 - pick the 8th smallest.** $\hat q = 1.6$. (Notice the *naive* 80th percentile, `np.quantile(scores, 0.8)`, is $1.42$ - smaller, hence under-covering. The $+1$ in $n+1$ is the price of one unseen point.)

**Step 4 - the interval.** For a new input where the model predicts $\hat f(x)=10$, the interval is $[10-1.6,\,10+1.6]=[8.4,\,11.6]$.

**Step 5 - sanity check by the guarantee.** Coverage is exactly $k/(n+1) = 8/10 = 0.80$, as promised (it is a Beta(8,2) random variable given this one calibration set). This is the claim `ch44_conformal_prediction_calibration.py` verifies.

**Takeaway: conformal prediction is "sort the held-out errors, take the right order statistic, and add and subtract it" - the rank argument turns that into a guarantee with no distributional assumptions at all.**

## Seeing the guarantee in a simulation

The companion script draws heavy-tailed scores (absolute values of a $t$ distribution with 3 degrees of freedom - nothing like a Gaussian) and repeats the whole procedure 1000 times for several calibration sizes, with $\alpha=0.1$:

| calibration size $n$ | mean coverage | theory $k/(n+1)$ | sd of coverage |
|---|---|---|---|
| 9 | 0.899 | 0.900 | 0.088 |
| 19 | 0.899 | 0.900 | 0.067 |
| 99 | 0.900 | 0.900 | 0.031 |
| 999 | 0.900 | 0.900 | 0.012 |

The mean matches the theory at every size, including tiny $n$ and heavy tails, while the *spread* shrinks like $1/\sqrt n$. The guarantee is in the mean; the sd tells you how much a single calibration set can deviate.

## Making intervals adaptive - conformalized quantile regression

A constant half-width $\hat q$ is wasteful when noise varies: the model is more certain at some inputs than others. **Conformalized quantile regression (CQR)** [6] fixes this. Train two quantile regressors (the pinball or quantile loss) for the $\alpha/2$ and $1-\alpha/2$ conditional quantiles, $\hat t_{lo}(x)$ and $\hat t_{hi}(x)$. Then use the score

$$s(x,y) = \max\{\hat t_{lo}(x) - y,\ y - \hat t_{hi}(x)\},$$

compute $\hat q$ from calibration scores exactly as before, and output

$$C(x) = \big[\hat t_{lo}(x) - \hat q,\ \hat t_{hi}(x) + \hat q\big].$$

**Reading it piece by piece:**
- **$\hat t_{lo},\hat t_{hi}$** - the learned lower and upper bands; they carry the *shape* of the uncertainty (wide where noise is high).
- **$\hat t_{lo}(x)-y$** - positive when $y$ falls below the lower band; **$y-\hat t_{hi}(x)$** - positive when above the upper band.
- **$s(x,y)$** - negative if $y$ lies inside the band (how deep inside), positive if outside (how far outside).
- **$\hat q$** - a single correction that widens (if positive) or tightens (if negative) both bands to hit exact coverage.

The guarantee is unchanged - the same rank argument applies to any score - but the intervals now adapt. In the script (noise sd $0.1+0.4x$), the raw quantile bands cover 87.6% when 90% was targeted; CQR with $\hat q=0.046$ moves that to 88.8% on a 5000-point test set (within the Beta sampling spread of 1000 calibration points) and the mean width is **1.03 for $x<1$ versus 5.66 for $x>4$**: narrow where the model is sure, wide where it is not.

## Classification: prediction sets instead of intervals

For $K$ classes, replace "interval" with "set." Using the softmax output $\hat p(y\mid x)$, a simple score is

$$s(x,y) = 1-\hat p(y\mid x),$$

the probability mass the model *failed* to put on the true label. Compute $\hat q$ on the calibration set as before and output

$$C(x) = \{\,y : \hat p(y\mid x)\ \ge\ 1-\hat q\,\}.$$

Easy inputs (the model is sure) yield a single label; hard inputs yield several, and the size of the set is itself an uncertainty signal. In the script's 5-class example with $\alpha=0.1$, coverage is 89.8% and the average set has 2.64 of 5 labels. A common refinement (adaptive prediction sets [7]) accumulates classes in descending probability order until a score threshold is reached, giving better conditional behavior at the price of a messier score; the proof is again the same rank argument.

## Calibration: making the probabilities themselves honest

Conformal sets certify *coverage*; **calibration** repairs the *probabilities*. A classifier is calibrated if $P(Y=\hat y\mid \hat p_{\max}=c)=c$ for every confidence level $c$. Modern deep nets, trained with cross-entropy to near-zero training loss, are typically **overconfident** [8]: they report 95% while being right 80% of the time.

**Reliability diagram.** Bin predictions by confidence (say ten bins), and plot the average accuracy within each bin against the average confidence. A calibrated model lies on the diagonal; overconfident models sag below it.

**Expected calibration error (ECE)** [9]. Summarize the diagram with a weighted gap:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n}\,\big|\,\text{acc}(B_m) - \text{conf}(B_m)\big|.$$

**Reading it piece by piece:**
- **$B_m$** - the set of predictions in confidence bin $m$, $|B_m|$ its size, $n$ the total.
- **$\text{acc}(B_m)$** - the fraction of predictions in the bin that were correct.
- **$\text{conf}(B_m)$** - the mean predicted confidence in the bin.
- **the sum of weighted absolute gaps** - an average miscalibration, in probability units, weighted by how many predictions fall in each bin.

**Temperature scaling** [8]. The simplest effective fix divides the logits $z$ by a single scalar $T>0$ fit on a validation set:

$$\hat p_T(y\mid x) = \frac{\exp(z_y/T)}{\sum_j \exp(z_j/T)}, \qquad \hat T=\arg\min_T\ -\sum_i \log \hat p_T(y_i\mid x_i).$$

$T>1$ softens the distribution (less confident), $T<1$ sharpens it, and because dividing all logits by the same $T$ never changes the argmax, **accuracy is untouched** - only the confidence moves. This is exactly the temperature of Chapter 21's sampling, applied after the fact, fit by maximum likelihood (Chapter 10) in one dimension.

In the script, logits were deliberately inflated by a factor of 2.5. The fitted $\hat T=2.44$ recovers it, ECE drops from **0.242 to 0.013**, and test NLL from 1.586 to 1.225. One parameter, fit on a few thousand validation points, is enough.

## Worked example - by hand, calibration

**Temperature on one logit vector.** Logits $z=(4,1,0)$.

- $T=1$: $\exp$ values $54.60,\ 2.718,\ 1$, sum $58.32$, so probabilities $(0.936,\ 0.047,\ 0.017)$ - very confident.
- $T=2$: logits become $(2,0.5,0)$, $\exp$ values $7.389,\ 1.649,\ 1$, sum $10.04$, probabilities $(0.736,\ 0.164,\ 0.100)$.
- $T=4$: logits $(1,0.25,0)$, probabilities $(0.543,\ 0.257,\ 0.200)$.

The winning class never changes; the confidence slides from 93.6% to 54.3%.

**ECE on 100 predictions.** Suppose five bins with these counts, mean confidences and accuracies:

| bin | count | conf | acc | weighted gap |
|---|---|---|---|---|
| 1 | 10 | 0.55 | 0.50 | $0.10\times0.05=0.005$ |
| 2 | 20 | 0.65 | 0.55 | $0.20\times0.10=0.020$ |
| 3 | 30 | 0.75 | 0.60 | $0.30\times0.15=0.045$ |
| 4 | 25 | 0.85 | 0.70 | $0.25\times0.15=0.0375$ |
| 5 | 15 | 0.95 | 0.80 | $0.15\times0.15=0.0225$ |

Adding: $\text{ECE}=0.005+0.020+0.045+0.0375+0.0225=0.130$. On average the model claims 13 percentage points more confidence than it earns - a clear overconfidence signature (every bin has conf > acc).

**Takeaway: calibration asks "can I trust the number?" and conformal asks "does the set contain the truth often enough?" - temperature scaling answers the first with one parameter, conformal calibration answers the second with one quantile.**

## Uncertainty for language models and selective prediction

LLMs need these tools badly, because fluent text sounds equally sure whether right or wrong.

- **Token and sequence confidence.** The raw sequence probability is poorly calibrated for factual correctness and penalizes length. Verbalized confidence ("I am 90% sure") and the model's probability on a single "True/False" token are both usually overconfident until recalibrated on held-out labeled questions - temperature scaling, or a one-feature logistic fit (Chapter 25), is the standard patch.
- **Conformal factuality** [10]. Score each candidate claim or answer with a confidence $c$ (from self-consistency, a verifier, or token probabilities), define the nonconformity score as $1-c$ for *correct* calibration claims, and compute $\hat q$ on a labeled calibration set. At test time, keep only the claims whose confidence clears the threshold. The guarantee: with probability at least $1-\alpha$ the retained output is correct. This trades **informativeness for validity** - the output gets shorter, never falsely certain.
- **Selective prediction (abstention).** Answer only when confidence exceeds a threshold $\tau$, otherwise defer to a human or a bigger model. Plot **risk versus coverage**: as $\tau$ rises, the fraction answered falls and the error rate on answered items should fall too. Example: ten questions ranked by confidence, with correctness $1,1,1,1,0,\ 1,0,1,0,0$. Answering all ten gives accuracy $6/10$; answering only the top five gives $4/5=0.80$; only the top four gives $4/4=1.0$. A well-calibrated confidence makes this curve slope the right way; a miscalibrated one does not, which is why calibration quality is what actually matters for abstention.
- **Multiple sampling as a score.** Sample the model $m$ times; the fraction of samples agreeing with the majority answer is a cheap confidence score that can feed any of the machinery above.

## Limits - what the guarantee does not cover

- **Exchangeability can fail.** Under distribution shift (new user population, new topic, time drift) calibration and test data differ, and the guarantee degrades. Remedies: weighted conformal prediction [11] (reweight by a density ratio, the importance-weighting idea) or adaptive methods that slowly adjust $\alpha$ online using the recent miss rate [12].
- **Marginal, not conditional.** Coverage can be 90% overall and 60% on a minority subgroup. Conformal on each subgroup ("Mondrian" conformal [1]) restores per-group validity if each group has enough calibration data.
- **Validity is not usefulness.** A terrible model gives enormous, valid intervals. Conformal never repairs a bad model; it just refuses to let you pretend it is good.
- **Calibration set reuse.** The calibration points must not have been used for training or model selection; reusing them breaks exchangeability with the test point.

## Run it yourself

`book/code/ch44_conformal_prediction_calibration.py` reproduces the tiny $n=9$ example, runs the coverage simulation for four calibration sizes, fits conformalized quantile regression with gradient-boosted quantile models, builds classification prediction sets, and fits a temperature to overconfident logits while reporting ECE and NLL before and after. It runs headless in a few seconds and prints every number quoted in this chapter.

```bash
python book/code/ch44_conformal_prediction_calibration.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Safety-critical prediction**: medical imaging, credit and fraud models can output a set of plausible diagnoses or a bounded loss estimate with a certified miss rate rather than an unverifiable softmax score.
- **LLM deployment**: calibrated confidence plus selective prediction decides when a model answers, when it asks for help, and when it should escalate to a human - the practical answer to hallucination risk.
- **Model-agnostic wrapper**: because conformal wraps any $\hat f$, it applies unchanged to a vendor's black-box API, a fine-tuned model, or an ensemble.
- **Active learning and routing**: prediction-set size is a natural uncertainty measure for choosing which examples to label or which cases to send to a larger model.

**In everyday, non-AI life:**

- **Delivery-time windows**: a courier that quotes "between 2 and 4 pm" using the quantiles of its past errors is doing conformal prediction in spirit.
- **Honest weather and commute estimates**: "usually 25-40 minutes" built from your own past trips is a distribution-free interval, and it is more trustworthy than a single confident number.

## Check your understanding

- Why does the rank of the test score among $n+1$ exchangeable scores being uniform immediately give coverage $k/(n+1)$, and where does exchangeability enter?
- Why is the correct quantile level $\lceil (n+1)(1-\alpha)\rceil/n$ rather than $1-\alpha$, and what goes wrong with the naive empirical quantile for small $n$?
- A model is perfectly calibrated but its conformal intervals are huge. Is that a contradiction? What does each property measure?

## Exercises

### Exercise 1 - Pick the conformal quantile
You have $n=49$ calibration scores and want 90% coverage ($\alpha=0.1$). Which order statistic do you use, what is the exact coverage, and what happens with $n=9$ and $\alpha=0.05$?

<details><summary>Show solution</summary>

$k=\lceil (49+1)(0.9)\rceil=\lceil 45\rceil=45$, so use the 45th smallest score. Exact coverage is $k/(n+1)=45/50=0.90$.

For $n=9$, $\alpha=0.05$: $k=\lceil 10\times 0.95\rceil=\lceil 9.5\rceil=10>9$. No calibration score is large enough, so the valid answer is the infinite interval. You would need at least $n=19$ points ($\lceil 20\times0.95\rceil=19\le 19$) to get a finite 95% interval.

</details>

### Exercise 2 - A full conformal interval
Residuals $|y-\hat f|$ on a calibration set of $n=19$ points sorted ascending have 18th value $2.4$ and 19th value $3.9$. For $\alpha=0.1$ and a test prediction $\hat f(x)=50$, give the interval.

<details><summary>Show solution</summary>

$k=\lceil 20\times0.9\rceil=18$, so $\hat q=2.4$ (the 18th smallest). The interval is $[50-2.4,\ 50+2.4]=[47.6,\ 52.4]$, with exact coverage $18/20=0.90$.

Note that the 19th value $3.9$ is not used: it is the outlier you are explicitly allowing the procedure to miss, and that is why conformal intervals are robust to a few wild residuals.

</details>

### Exercise 3 - Temperature scaling and ECE
Logits $z=(3,1,0)$. Compute the softmax at $T=1$ and $T=2$. Then, on 50 predictions with a single bin of mean confidence $0.90$ and accuracy $0.72$, compute ECE.

<details><summary>Show solution</summary>

At $T=1$: $\exp$ values $20.09,\ 2.718,\ 1$, sum $23.81$, giving $(0.844,\ 0.114,\ 0.042)$. At $T=2$: logits $(1.5,0.5,0)$, $\exp$ values $4.482,\ 1.649,\ 1$, sum $7.131$, giving $(0.629,\ 0.231,\ 0.140)$. The argmax is class 1 in both cases, so accuracy is unchanged while confidence falls from 84.4% to 62.9%.

With a single bin containing all predictions, $\text{ECE}=1\times|0.72-0.90|=0.18$. The model is overconfident by 18 points, which a temperature $T>1$ would shrink.

</details>

### Exercise 4 - Conceptual: validity under shift
Your calibration data come from last year's users, but this year's users differ. Explain what part of the proof breaks and name two repairs.

<details><summary>Show solution</summary>

The proof needs the $n+1$ scores to be exchangeable so that the test rank is uniform. When the test distribution differs from the calibration distribution, the test score is systematically larger (or smaller) than calibration scores, the rank is no longer uniform, and the coverage can fall below $1-\alpha$.

Repairs: (1) **weighted conformal prediction**, which reweights calibration scores by the density ratio $dP_{test}/dP_{cal}$ estimated with a classifier (the importance-weighting idea) to restore validity under covariate shift; (2) **online or adaptive conformal**, which tracks the recent miss rate and nudges $\alpha$ up or down so long-run coverage is still $1-\alpha$ even when the distribution drifts. Recalibrating on fresh data is the simple third option.

</details>

## What's next

Chapter 45, **The Statistics of Scaling Laws**, turns the same lens on a very different kind of uncertainty: when you fit a power law to losses from small models and extrapolate to a model 100 times larger, how much should you trust the extrapolation? Bootstrap confidence intervals, irreducible loss, and a Lagrange-multiplier derivation of compute-optimal training are the tools.

## References

[1] Vovk, V., Gammerman, A., Shafer, G. (2022). *Algorithmic Learning in a Random World*, 2nd ed. Springer, Cham. ISBN 978-3-031-06648-1. <https://doi.org/10.1007/978-3-031-06649-8>

[2] Angelopoulos, A. N., Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning*, 16(4), 494-591. Preprint: A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. <https://arxiv.org/abs/2107.07511>

[3] Papadopoulos, H., Proedrou, K., Vovk, V., Gammerman, A. (2002). Inductive Confidence Machines for Regression. *Machine Learning: ECML 2002*, LNCS 2430, 345-356. <https://doi.org/10.1007/3-540-36755-1_29>

[4] Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., Wasserman, L. (2018). Distribution-Free Predictive Inference for Regression. *Journal of the American Statistical Association*, 113(523), 1094-1111. <https://doi.org/10.1080/01621459.2017.1307116>

[5] Vovk, V. (2012). Conditional Validity of Inductive Conformal Predictors. *Proceedings of the 4th Asian Conference on Machine Learning (ACML 2012)*, PMLR 25. <https://arxiv.org/abs/1209.2673>

[6] Romano, Y., Patterson, E., Candès, E. J. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. <https://arxiv.org/abs/1905.03222>

[7] Romano, Y., Sesia, M., Candès, E. J. (2020). Classification with Valid and Adaptive Coverage. *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://arxiv.org/abs/2006.02544>

[8] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70. <https://arxiv.org/abs/1706.04599>

[9] Naeini, M. P., Cooper, G. F., Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *Proceedings of the 29th AAAI Conference on Artificial Intelligence*. <https://doi.org/10.1609/aaai.v29i1.9602>

[10] Mohri, C., Hashimoto, T. (2024). Language Models with Conformal Factuality Guarantees. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*. <https://arxiv.org/abs/2402.10978>

[11] Tibshirani, R. J., Barber, R. F., Candès, E. J., Ramdas, A. (2019). Conformal Prediction Under Covariate Shift. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. <https://arxiv.org/abs/1904.06019>

[12] Gibbs, I., Candès, E. J. (2021). Adaptive Conformal Inference Under Distribution Shift. *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*. <https://arxiv.org/abs/2106.00170>
