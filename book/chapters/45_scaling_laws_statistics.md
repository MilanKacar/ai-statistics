# Chapter 45: The Statistics of Scaling Laws - Fitting, Extrapolating and Allocating Compute

## The idea this chapter builds toward

Modern AI labs make multimillion-dollar decisions from a handful of small training runs: fit a curve to the loss of models with 1 million, 10 million and 100 million parameters, then bet that a model 1000 times larger will land on the extension of that curve. This is **scaling-law** practice [1, 2], and underneath the glamour it is *statistics under extreme extrapolation*: a nonlinear regression with very few points, correlated noise, a functional form that is a guess, and a prediction far outside the data. This chapter treats it as exactly that. We fit the power law $L(N)=aN^{-b}+c$ in log space and with nonlinear least squares (Chapters 14-15 and 10), put bootstrap confidence intervals on the exponent (Chapter 18), see why a perfect-looking straight line on a log-log plot can badly mislead, quantify extrapolation risk, and derive the famous **compute-optimal** split between model size and data with a Lagrange multiplier - the Chinchilla result. Along the way we meet the irreducible loss floor and connect scaling to double descent (Chapter 35).

> **Intuition, in one breath:** loss falls as a power law in scale toward a floor you can never beat, the exponents are noisy estimates with real error bars, and extrapolating them is only as safe as your confidence that the curve keeps its shape.

## The model: a power law with a floor

Empirically, test loss $L$ of a well-trained language model falls smoothly, as a power law, with parameter count $N$ (when data and compute are not the bottleneck) [1]; the version with an additive floor is used in [2]:

$$L(N) = a\,N^{-b} + c.$$

**Reading it piece by piece:**
- **$N$** - the number of parameters (or any scale variable: data tokens, compute).
- **$a$** - a scale constant; it sets how much reducible loss you have at $N=1$.
- **$b>0$** - the **scaling exponent**; the larger it is, the faster each additional order of magnitude of scale pays off.
- **$c$** - the **irreducible loss** or loss floor: the entropy of the data itself (Chapter 21) that no model, however large, can predict away.
- **$aN^{-b}$** - the *reducible* part of the loss, which shrinks toward zero as $N\to\infty$.

Each time you multiply $N$ by 10, the reducible part is multiplied by $10^{-b}$. With $b=0.34$ that factor is $0.457$: the reducible loss halves for every $2^{1/0.34}\approx 7.7\times$ increase in size. This **constant multiplicative decay per factor of scale** is what makes a power law look like a straight line on log-log axes - *when $c=0$*.

## Fitting in log space - and when it is legitimate

Take the log of the pure power law $L=aN^{-b}$:

$$\log L = \log a - b\,\log N.$$

This is simple linear regression (Chapter 14) of $\log L$ on $\log N$: slope $-b$, intercept $\log a$, fit by ordinary least squares. It is fast and closed-form, but it carries three hidden assumptions that practitioners forget:

1. **No floor.** The straight line exists only if $c=0$. With $c>0$, $\log L$ is *not* linear in $\log N$; it curves and flattens.
2. **Multiplicative noise.** OLS on $\log L$ assumes the *log*-errors are homoscedastic. If measurement noise in $L$ is additive and similar in size across scales, then in log space the small-loss (large-$N$) points get *less* noise, and the fit is skewed to them in a way you did not intend.
3. **The transform bias.** $E[\log L]\ne\log E[L]$ (Jensen's inequality, Chapter 7), so back-transformed predictions are slightly biased.

When $c$ is unknown, fit all three parameters directly by **nonlinear least squares**:

$$\hat\theta = \arg\min_{a,b,c}\ \sum_{i=1}^{m}\Big(L_i - aN_i^{-b} - c\Big)^2.$$

There is no closed form, so use an iterative solver (Gauss-Newton or Levenberg-Marquardt, the Chapter 25 / Chapter 35 optimization story applied to a 3-parameter problem). Two practical cautions: the objective can have flat valleys where $b$ and $c$ trade off against each other (a larger floor with a steeper exponent looks nearly the same over a limited range), and the solver needs a sane starting point such as the log-space fit. Chinchilla [2] fits its parametric loss with a robust Huber loss on $\log L$ and selects the best fit from a grid of initializations for exactly these reasons.

## Why log-log straight lines mislead

Here is the central warning of the chapter. Generate data from the true law $L=3.0\,N^{-0.30}+1.8$ over $N$ from $10$ to $10^4$ and fit a straight line to $(\log N,\log L)$. The result in the companion script:

$$\text{slope}=-0.0718,\qquad R^2=0.959.$$

The $R^2$ of $0.96$ makes the line look like a triumph, yet the slope $0.072$ is **four times smaller than the true exponent $0.30$**, because the floor $c=1.8$ dominates the observed loss and flattens everything. Extrapolating that line to $N=10^8$ predicts a loss of $0.973$, **below** the true floor of $1.8$ (the true loss there is $1.812$). The line has no floor, so it promises a loss no model can ever reach.

The deeper lesson: $R^2$ measures how well a curve passes *through the data you have*, never whether it keeps its shape *beyond* them. A high $R^2$ in log-log space is nearly guaranteed for any smooth monotone decay over a limited range, so it is almost no evidence for the power-law form.

## Worked example - by hand, a small fit

Take six training runs, $N$ in millions of parameters, with measured validation loss:

| $N$ (M) | 1 | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|
| $L$ | 4.60 | 3.84 | 3.33 | 3.05 | 2.88 | 2.80 |

**Step 1 - the naive log-log fit.** OLS on $(\log N,\log L)$ gives slope $-0.0855$ and intercept $\log 4.292$: so $\hat b_{naive}=0.0855$. Losses continue to flatten, so this line will keep predicting ever-lower values.

**Step 2 - fit with a floor.** Suppose from an independent estimate we believe $c\approx 2.6$. Subtract it: $L-c = 2.00,\ 1.24,\ 0.73,\ 0.45,\ 0.28,\ 0.20$. Their logs are

$$\ln(L-c)=0.693,\ 0.215,\ -0.315,\ -0.799,\ -1.273,\ -1.609$$

against $\ln N = 0,\ 1.099,\ 2.303,\ 3.401,\ 4.605,\ 5.704$. These now fall on an almost straight line. OLS gives slope $-0.4102$ and intercept $0.6552$, i.e. $b=0.410$, $a=e^{0.6552}=1.926$. Quick two-point check using the first and last points: slope $=(-1.609-0.693)/5.704=-0.404$, close.

**Step 3 - predict.** At $N=1000$ M: $\hat L = 2.6 + 1.926\times 1000^{-0.4102} = 2.6+1.926\times0.0587 = 2.713$. The naive floor-free line predicts $\exp(\text{intercept})\cdot 1000^{-0.0855}=2.377$ - a full $0.34$ nats lower, and that gap is the cost of the wrong functional form.

**Step 4 - estimate $c$ too (nonlinear least squares).** The companion script treats $c$ as free and gets

$$\hat a=1.957,\quad \hat b=0.4568,\quad \hat c=2.6461,\quad \text{RSS}=0.00030,$$

with residuals all within $\pm0.01$. Its prediction at $N=1000$ M is $2.7295$, only 0.016 away from the hand fit with fixed $c$, because the data constrain $\hat c$ well.

**Takeaway: the exponent is only meaningful relative to a floor. Fix or fit $c$ first, then the straight line appears in $\log(L-c)$; skipping it turns a $b\approx 0.41$ law into an apparent $b\approx 0.09$ one.**

## Uncertainty on the exponent: the bootstrap

With only six points and three parameters, you have 3 degrees of freedom. Asymptotic standard errors from the nonlinear fit's Jacobian ($\text{SE}(\hat b)=0.010$ here) are only approximate in such a small, nonlinear problem. The **residual bootstrap** (Chapter 18; the bootstrap itself is due to Efron [7]) is the standard cross-check:

1. Fit, then compute residuals $e_i=L_i-\hat L_i$.
2. Create a synthetic dataset $L_i^* = \hat L_i + e^*_i$, with $e^*_i$ drawn with replacement from the residuals (inflated by $\sqrt{m/(m-p)}$ to account for the $p=3$ fitted parameters).
3. Refit and record $(\hat a^*,\hat b^*,\hat c^*)$; repeat 2000 times.
4. Take percentiles of the recorded values.

For the table above the 95% percentile intervals are

$$b\in[0.437,\ 0.477],\qquad c\in[2.615,\ 2.676],$$

and the implied prediction at $N=10^4$ M (a $33\times$ extrapolation) has a 95% band $[2.651,\ 2.700]$. Two honest caveats. First, this band is *conditional on the form* $aN^{-b}+c$ being right; it captures noise but not model misspecification. Second, the table has unusually small noise (sd about 0.008). Real runs are noisier, so real intervals on $b$ are commonly several times wider.

<div class="lab" data-lab="bootstrap"></div>

*The lab above shows the resampling mechanics on a simple statistic; the scaling-law bootstrap is the same loop with a nonlinear refit inside it instead of a mean.*

## Noise, seeds, and what the error bars should include

Training loss has run-to-run variance from the random seed (initialization, data order). A single run per size treats seed noise as if it were the signal. Good practice: (i) run 2-3 seeds at the smaller sizes, where it is cheap, and average, or at least estimate the seed standard deviation $\hat\sigma_{seed}$ and compare to your fitted residuals; (ii) put the *hyperparameter tuning* in the loop - a badly tuned learning rate at one size produces an outlier that bends the whole fit, and residuals from tuning error are correlated with scale, not independent; (iii) bootstrap over *runs* rather than just over residuals when seeds are available. The assumption "residuals are IID" is the weakest link in nearly every published fit.

## Extrapolation risk - quantified

The variance of a regression prediction grows with the distance from the center of the data (Chapter 14's prediction-interval formula), and in log-scale extrapolation you are always far away. Concretely, the script simulates a truth $L=3.0N^{-0.30}+1.8$ with noise sd $0.02$ over $N=1$ to $1000$, fits on only the smallest runs, and predicts at $N=10^5$ where the truth is $1.895$:

| fit uses sizes up to | $\hat b$ | $\hat c$ | prediction | truth |
|---|---|---|---|---|
| 31.6 | 0.327 | 1.923 | 1.991 | 1.895 |
| 100 | 0.321 | 1.893 | 1.966 | 1.895 |
| 1000 | 0.312 | 1.843 | 1.925 | 1.895 |

Every fit overstates the loss, and the error shrinks only as you include larger runs: the **floor is the hardest parameter to estimate** because it is, by definition, the behavior at sizes you have not reached. Rules of thumb that follow:

- Extrapolate at most about 1 to 2 orders of magnitude beyond the largest fitted run, never 5.
- Report the prediction with a bootstrap band *and* the sensitivity to dropping the smallest runs (small models often sit off the power law: early-training and embedding-dominated regimes).
- Treat a change in apparent exponent when you add one more large point as a diagnostic of misspecification, not as noise.

## Compute-optimal scaling - a Lagrange multiplier derivation

Parameters $N$ are only one lever; the number of training tokens $D$ is the other. A convenient parametric form for the loss of a model trained on $D$ tokens, the one fitted by Hoffmann et al. [2]:

$$L(N,D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}.$$

**Reading it piece by piece:**
- **$E$** - the irreducible loss of the data distribution.
- **$A/N^\alpha$** - the penalty for a finite model: too few parameters to represent the function.
- **$B/D^\beta$** - the penalty for finite data: too few tokens to pin the parameters down.
- **$\alpha,\beta$** - the exponents of model-size and data scaling; the two penalties decay independently.

Training compute in FLOPs is approximately $C\approx 6ND$ (about 2 FLOPs forward and 4 backward per parameter per token) [1, 2]. **Given a fixed budget $C$, which $(N,D)$ minimizes the loss?** Form the Lagrangian

$$\mathcal{L}(N,D,\lambda) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} + \lambda\,(6ND - C).$$

Set both partial derivatives to zero:

$$-\frac{\alpha A}{N^{\alpha+1}} + 6\lambda D = 0, \qquad -\frac{\beta B}{D^{\beta+1}} + 6\lambda N = 0.$$

Multiply the first by $N$ and the second by $D$, so both right-hand sides equal $6\lambda ND=\lambda C$:

$$\frac{\alpha A}{N^{\alpha}} = \frac{\beta B}{D^{\beta}}.$$

**The optimum equalizes the marginal loss reductions** of the two terms: you spend compute on whichever resource currently offers the larger loss drop per unit, until they tie. Now substitute $D=C/(6N)$: the right side becomes $\beta B\,(6N)^{\beta}C^{-\beta}$, and solving for $N$ gives

$$N^*\propto C^{\frac{\beta}{\alpha+\beta}},\qquad D^*\propto C^{\frac{\alpha}{\alpha+\beta}}.$$

The two exponents sum to 1, as they must since $ND\propto C$. If $\alpha\approx\beta$ both are about $0.5$: **scale parameters and tokens in equal proportion**, the headline Chinchilla result [2]: the compute-optimal 70-billion-parameter Chinchilla model was trained on 1.4 trillion tokens, about 20 tokens per parameter, whereas earlier large models such as GPT-3 (175 billion parameters, 300 billion tokens) used far fewer tokens per parameter and were compute-inefficient.

## Worked example - by hand, compute-optimal allocation

Use the constants $E=1.7$, $A=400$, $B=410$, $\alpha=0.34$, $\beta=0.28$ (rounded from the values fitted in [2]: $E=1.69$, $A=406.4$, $B=410.7$, $\alpha=0.34$, $\beta=0.28$) and a budget $C=10^{20}$ FLOPs.

**Step 1 - the exponents.** $N^*\propto C^{0.28/0.62}=C^{0.4516}$ and $D^*\propto C^{0.5484}$: data should grow slightly faster than model size. A $100\times$ larger budget multiplies $N^*$ by $100^{0.4516}=8.0$ and $D^*$ by $12.5$, so the tokens-per-parameter ratio rises by $1.56\times$.

**Step 2 - solve.** Solving the tie condition $\alpha A/N^\alpha=\beta B/D^\beta$ together with $6ND=10^{20}$ numerically gives
$$N^*=6.30\times10^{8}\ \text{parameters},\qquad D^*=2.64\times10^{10}\ \text{tokens},\qquad D^*/N^*=42.$$

**Step 3 - verify the tie.** $\alpha A/N^\alpha=0.34\times400/(6.30\times10^8)^{0.34}=0.1386$ and $\beta B/D^\beta=0.28\times410/(2.64\times10^{10})^{0.28}=0.1386$. They match. And $6N^*D^*=6\times6.30\times10^8\times2.64\times10^{10}=9.99\times10^{19}\approx10^{20}$. Both constraints hold.

**Step 4 - compare with a naive split.** The loss at the optimum is $L=1.7+0.4076+0.4949=2.6025$. If instead you spent the same compute on $N=D=\sqrt{C/6}=4.08\times10^9$ tokens and parameters, the loss is $2.7510$: **$0.148$ worse for the same FLOPs**, simply from a poor split. A brute-force grid search over $N$ in the script lands on the same optimum.

**Takeaway: the optimum is where one more FLOP buys the same loss reduction whether spent on a bigger model or on more data - and the closed form tells you the budget exponents come purely from the two scaling exponents.**

## Irreducible loss, double descent, and where the law breaks

- **The floor $E$ is the entropy of the task.** Predicting the next token of human text has inherent randomness; the floor is a statement about the data, not the model, and the reducible parts $A/N^\alpha$ and $B/D^\beta$ measure *approximation* and *estimation* error (the Chapter 22 decomposition). Beating the floor is impossible; confusing it with model error leads to chasing a gain that does not exist.
- **Loss is not capability.** Smooth power-law loss coexists with abrupt jumps in downstream benchmark accuracy ("emergent" abilities [3]). Much of that apparent discontinuity can be a metric artifact [4]: accuracy thresholds a smooth underlying probability. Fit scaling laws to a smooth metric (log-likelihood, cross-entropy), not to pass/fail scores.
- **Double descent link.** Chapter 35 showed that test error versus capacity can be non-monotonic: it rises near the interpolation threshold, then falls again [5]. The scaling-law power law describes the *far right* side of that curve, where models are overparameterized and trained on enough data, and the fits assume you are well past the peak. Fitting a power law across the interpolation threshold, or on a heavily overtrained small model, gives a wrong exponent. Epoch-wise double descent in small-data regimes [6] likewise breaks the clean $B/D^\beta$ form.
- **Data repetition and quality.** The data term assumes fresh tokens. Repeating data for many epochs, or filtering for quality, changes the effective $D$ and the constants, so the fitted $\beta$ is specific to a data recipe.
- **Regime change.** Architecture changes, a different optimizer, or a shift to reinforcement-learning-based post-training (Chapters 38-39) need their own fits; exponents do not transfer between regimes.

## Practical recipe

1. Run models over at least 2 orders of magnitude, with compute-matched or tuned hyperparameters at each size, and several seeds at small sizes.
2. Fit $aN^{-b}+c$ with nonlinear least squares from several starts; compare with the log-space fit only as an initializer.
3. Bootstrap over runs and residuals for $(\hat a,\hat b,\hat c)$ and for the *prediction*, not just for the parameters.
4. Hold out the largest run and check that the fit on the rest predicts it before trusting any bigger extrapolation.
5. Extrapolate at most 1-2 decades, and report the band.

## Run it yourself

`book/code/ch45_scaling_laws_statistics.py` reproduces every number in this chapter: the six-point table fitted three ways, the residual bootstrap, the extrapolation experiment with a known truth, the log-log trap with a hidden floor, and the Lagrange-multiplier compute-optimal allocation verified by brute-force search and by the measured $N^*$ exponent ($0.4516$ over a $100\times$ compute range). It runs headless in about three seconds.

```bash
python book/code/ch45_scaling_laws_statistics.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Budgeting training runs**: deciding model size, token count and cluster time before spending the money is exactly the compute-optimal optimization above, with the bootstrap telling you how wide the uncertainty on that decision is.
- **Data-versus-model decisions**: knowing whether a lab is data-limited or parameter-limited (compare $\alpha A/N^\alpha$ to $\beta B/D^\beta$) tells you whether to collect more data or buy a bigger model.
- **Forecasting capability and cost**: extrapolated loss, with honest bands, feeds roadmap and safety planning; overconfident extrapolation is the single most common failure.
- **Evaluating research claims**: a claimed "new scaling law" is just a regression; ask for the floor, the seeds, the fit range and the interval.

**In everyday, non-AI life:**

- **Diminishing returns in practice**: hours of study, miles of training, or spend on advertising all show a floor and a power-law tail; knowing where you are on the curve says whether doubling effort is worth it.
- **Forecasting from a trend**: extending any trend line far past your data (house prices, battery capacity, personal fitness) has the same risk, and the same remedy: ask what the floor is and how far you are extrapolating.

## Check your understanding

- Why does a straight line on a log-log plot imply a power law only when the irreducible loss is zero, and what happens to the apparent exponent when it is not?
- In the Lagrange derivation, why does the optimum equalize $\alpha A/N^\alpha$ and $\beta B/D^\beta$? What would you do with an extra FLOP if the left side were larger?
- A fit has $R^2=0.99$. Give two reasons this does not make extrapolation to $100\times$ larger models safe.

## Exercises

### Exercise 1 - Reducible loss after scaling
A model family has $L(N)=2.0\,N^{-0.25}+1.5$ with $N$ in millions. Compute $L$ at $N=16$ and $N=256$, and the factor by which the reducible loss shrinks when $N$ grows $16\times$.

<details><summary>Show solution</summary>

$16^{-0.25}=1/2=0.5$, so $L(16)=2.0\times0.5+1.5=2.5$. $256^{-0.25}=1/4=0.25$, so $L(256)=2.0\times0.25+1.5=2.0$. The reducible part falls from $1.0$ to $0.5$, a factor of $16^{-0.25}=0.5$: every $16\times$ in scale halves the reducible loss.

The total loss fell only $0.5$ out of an initial $2.5$ (20%) because the floor $1.5$ is fixed: that is why returns look slower and slower, and why the floor must be in the model. As $N\to\infty$, $L\to1.5$.

</details>

### Exercise 2 - Compute-optimal exponents
For $\alpha=0.3$ and $\beta=0.3$, what are the exponents of $N^*$ and $D^*$ in $C$? Then for $\alpha=0.4$, $\beta=0.2$. If compute is multiplied by 64 in the second case, by what factors do the optimal $N$ and $D$ grow?

<details><summary>Show solution</summary>

Case 1: $\beta/(\alpha+\beta)=0.3/0.6=0.5$ and $\alpha/(\alpha+\beta)=0.5$: scale both in equal proportion, $N^*,D^*\propto\sqrt C$.

Case 2: $N^*\propto C^{0.2/0.6}=C^{1/3}$ and $D^*\propto C^{0.4/0.6}=C^{2/3}$. Check: $1/3+2/3=1$. With $C\to64C$: $N^*$ grows by $64^{1/3}=4$ and $D^*$ by $64^{2/3}=16$; indeed $4\times16=64$, so the budget identity $ND\propto C$ holds. The faster the model-size exponent $\alpha$, the more of the compute goes to data, because model size saturates sooner.

</details>

### Exercise 3 - Why bootstrap rather than the textbook standard error
Give two reasons the bootstrap interval on $b$ is preferred to the asymptotic standard error from the fit's Jacobian when you have six runs.

<details><summary>Show solution</summary>

(1) The asymptotic standard errors assume enough data for the likelihood to be approximately quadratic near the optimum; with 3 degrees of freedom and a strongly nonlinear model it is not, and parameters like $b$ and $c$ are correlated in a curved valley, so symmetric $\pm1.96\,\text{SE}$ intervals can be badly shaped. The bootstrap's percentile interval can be asymmetric and follows the actual distribution of refits.

(2) The bootstrap directly yields the distribution of any derived quantity - the prediction at a target size, or the compute-optimal $N^*$ - with no delta-method algebra, which is what you actually need for a decision.

Neither fixes misspecification: if the true curve is not $aN^{-b}+c$ both intervals are too narrow, and seed or tuning noise that is correlated across sizes violates the IID-residual assumption. The bootstrap is better, not magic.

</details>

### Exercise 4 - Spot the extrapolation error
A team fits $\log L$ against $\log N$ for $N$ from $10^7$ to $10^9$, gets slope $-0.05$ and $R^2=0.97$, and projects the loss at $10^{12}$. Name the most likely problem and one concrete fix.

<details><summary>Show solution</summary>

The most likely problem is an omitted irreducible-loss floor: a small apparent exponent with a high $R^2$ over a narrow range is the signature of a power law plus a large constant. The log-log line would project losses below the data's entropy at large $N$, which is impossible.

Fix: fit $aN^{-b}+c$ by nonlinear least squares (or fit $\log(L-c)$ for a profile of candidate $c$ values and choose the best), bootstrap the prediction, and cap the extrapolation to about one or two orders of magnitude beyond $10^9$, validating by holding out the largest run first.

</details>

## What's next

Chapter 46, **Stochastic Processes for Quants**, moves from fitting curves to modelling random paths: random walks, martingales, Brownian motion and the processes behind pricing and risk. It builds directly on the expectation, variance and concentration tools you have been using throughout the book.

## References

[1] Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., et al. (2020). Scaling Laws for Neural Language Models. arXiv preprint. <https://arxiv.org/abs/2001.08361>

[2] Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. (2022). Training Compute-Optimal Large Language Models. arXiv preprint. <https://arxiv.org/abs/2203.15556>

[3] Wei, J., Tay, Y., Bommasani, R., Raffel, C., Zoph, B., Borgeaud, S., et al. (2022). Emergent Abilities of Large Language Models. arXiv preprint. <https://arxiv.org/abs/2206.07682>

[4] Schaeffer, R., Miranda, B., Koyejo, S. (2023). Are Emergent Abilities of Large Language Models a Mirage? arXiv preprint. <https://arxiv.org/abs/2304.15004>

[5] Belkin, M., Hsu, D., Ma, S., Mandal, S. (2019). Reconciling Modern Machine-Learning Practice and the Classical Bias-Variance Trade-off. *Proceedings of the National Academy of Sciences*, 116(32), 15849-15854. <https://doi.org/10.1073/pnas.1903070116>

[6] Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever, I. (2019). Deep Double Descent: Where Bigger Models and More Data Hurt. arXiv preprint. <https://arxiv.org/abs/1912.02292>

[7] Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. *The Annals of Statistics*, 7(1), 1-26. <https://doi.org/10.1214/aos/1176344552>
