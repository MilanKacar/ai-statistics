# Chapter 43: Gaussian Processes and Bayesian Optimization - A Posterior Over Functions

## The idea this chapter builds toward

Chapter 17 put a probability distribution on a *number* (a coin's bias, a mean). Chapter 42 used such posteriors to choose among a few arms. This chapter makes the leap to putting a probability distribution on an entire **function** $f(x)$ - and the remarkable fact is that it needs nothing beyond the multivariate Normal distribution and one matrix-algebra identity. The result, the **Gaussian process (GP)** [1], is a regression method that returns not just a prediction but an honest error bar that is small near the training data and grows away from it. That error bar is precisely what the exploration-exploitation machinery of Chapter 42 needs when the arms form a continuous space, which gives **Bayesian optimization**: the standard way to tune an expensive black-box - a learning rate, an architecture, a whole training recipe - in a few dozen evaluations instead of thousands.

> **Intuition, in one breath:** a GP says "nearby inputs have similar outputs" (that is all a kernel encodes), then conditions on the points you have seen; the posterior is a cloud of plausible curves pinned down near the data and free to wander far from it.

## Building block: the multivariate Normal and conditioning

A vector $(\mathbf{a},\mathbf{b})$ is jointly Normal with mean $(\boldsymbol\mu_a,\boldsymbol\mu_b)$ and covariance blocks $\Sigma_{aa},\Sigma_{ab},\Sigma_{bb}$. Then, after observing $\mathbf b$, the conditional distribution of $\mathbf a$ is again Normal:

$$\mathbf a\mid\mathbf b\ \sim\ N\Big(\boldsymbol\mu_a + \Sigma_{ab}\Sigma_{bb}^{-1}(\mathbf b-\boldsymbol\mu_b),\ \ \Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}\Big).$$

**Reading it piece by piece:**
- **$\boldsymbol\mu_a + \dots$** - start from the prior mean and shift it by how surprising $\mathbf b$ was.
- **$\Sigma_{ab}\Sigma_{bb}^{-1}$** - the regression coefficients of $\mathbf a$ on $\mathbf b$ (Chapter 15's least squares in covariance form); the more $\mathbf a$ and $\mathbf b$ co-vary, the bigger the shift.
- **$\Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}$** - the prior variance minus the variance *explained* by $\mathbf b$. It never increases: information only reduces uncertainty, and it does not depend on the observed values at all.

Tiny check: two variables with mean 0, variance 1, correlation 0.8. Observing $b=1$ gives $a\mid b\sim N(0.8\cdot 1,\ 1-0.8^2) = N(0.8,\ 0.36)$. Every GP formula below is just this rule applied to a cleverly chosen vector.

## From a vector to a function: the Gaussian process

A **Gaussian process** $f\sim\mathcal{GP}(m,k)$ is a random function such that for *any* finite set of inputs $x_1,\dots,x_n$ the vector $(f(x_1),\dots,f(x_n))$ is multivariate Normal with mean $m(x_i)$ and covariance $K_{ij}=k(x_i,x_j)$. The **kernel** $k$ is the whole model: it says how strongly the values at two inputs move together. We take $m\equiv0$ (centre your data first).

### Kernels

Two workhorses (see Chapter 4 of [1] for the full catalogue), with length-scale $\ell$ and signal variance $\sigma_f^2$ (here $r=|x-x'|$):

$$k_{\mathrm{RBF}}(r)=\sigma_f^2\exp\!\Big(-\frac{r^2}{2\ell^2}\Big), \qquad k_{\mathrm{Matern}\,5/2}(r)=\sigma_f^2\Big(1+\frac{\sqrt5\,r}{\ell}+\frac{5r^2}{3\ell^2}\Big)e^{-\sqrt5\,r/\ell}.$$

**Reading it piece by piece:**
- **$\ell$ (length-scale)** - how far you must move in $x$ before the function can change substantially. Small $\ell$ gives wiggly functions, large $\ell$ near-straight ones.
- **$\sigma_f^2$** - the vertical scale: how far the function typically strays from its mean.
- **RBF** - infinitely differentiable, so samples are extremely smooth. Often *too* smooth for real data.
- **Matern** - samples are only twice differentiable (for 5/2) - rougher and more realistic for physical and ML-performance surfaces. It is the usual default in Bayesian optimization, recommended for exactly this reason in [2].

A valid kernel must produce a positive semi-definite $K$ for any inputs; sums and products of kernels are again kernels, which lets you encode periodicity, trends, and so on.

## GP regression: the posterior formulas

Observe $y_i=f(x_i)+\epsilon_i$ with $\epsilon_i\sim N(0,\sigma_n^2)$. Let $K$ be the kernel matrix of the training inputs, $\mathbf k_*$ the vector $k(x_i,x_*)$, and $k_{**}=k(x_*,x_*)$. The joint distribution of $(\mathbf y, f_*)$ is Normal, so conditioning (previous section) gives the **posterior at a new input $x_*$** (Chapter 2 of [1]):

$$\begin{aligned}
\bar f_* &= \mathbf k_*^\top\,(K+\sigma_n^2 I)^{-1}\,\mathbf y,\\
\operatorname{Var}(f_*) &= k_{**}-\mathbf k_*^\top\,(K+\sigma_n^2 I)^{-1}\,\mathbf k_*.
\end{aligned}$$

**Reading it piece by piece:**
- **$(K+\sigma_n^2 I)^{-1}\mathbf y$** - a vector $\boldsymbol\alpha$ of weights computed once from the training data; the noise term $\sigma_n^2 I$ on the diagonal is exactly ridge regularization (Chapter 16) and keeps the matrix invertible.
- **$\mathbf k_*^\top\boldsymbol\alpha$** - the prediction is a **kernel-weighted combination of training outputs**: training points similar to $x_*$ (large $k_*$) vote loudly.
- **$k_{**}$** - the prior variance at $x_*$, the uncertainty before seeing any data.
- **$\mathbf k_*^\top(K+\sigma_n^2I)^{-1}\mathbf k_*$** - the variance removed by the data; it is large when $x_*$ sits near several training points, leaving a small error bar. Far from all data $\mathbf k_*\to0$ and the variance reverts to the prior $k_{**}$.

The cost is dominated by solving with an $n\times n$ matrix: $O(n^3)$ time and $O(n^2)$ memory. That is why exact GPs are used for hundreds or thousands of points, not millions - and why expensive-to-evaluate objectives (few data points) are their natural home.

### Sampling functions from a GP

To *see* what a kernel believes, draw functions from it: pick a grid $x_1,\dots,x_m$, build $K$, add a tiny jitter $10^{-8}I$, take the Cholesky factor $K=LL^\top$, and compute $\mathbf f=L\mathbf z$ with $\mathbf z\sim N(\mathbf0,I)$. Then $\operatorname{Cov}(\mathbf f)=LL^\top=K$ as required. Doing the same with the posterior mean and covariance yields **posterior samples** - the plausible curves that pass near the data - and maximizing one such sample is Thompson sampling for continuous spaces.

### The weight-space view

A GP is also Bayesian linear regression (Chapters 15 and 17) with infinitely many features. If $f(x)=\mathbf w^\top\boldsymbol\varphi(x)$ with $\mathbf w\sim N(\mathbf0,I)$, then $\operatorname{Cov}(f(x),f(x'))=\boldsymbol\varphi(x)^\top\boldsymbol\varphi(x')=k(x,x')$. The kernel is an inner product of feature vectors you never have to write down - the "kernel trick" - and the RBF kernel corresponds to an infinite-dimensional $\boldsymbol\varphi$. Ridge regression's prior-as-penalty equivalence (Chapter 17) is the finite-dimensional special case.

## Learning the kernel: the marginal likelihood

How do we pick $\ell$, $\sigma_f$, $\sigma_n$ - the **hyperparameters** $\boldsymbol\theta$? Integrate out the function itself: the marginal distribution of $\mathbf y$ is Normal, $\mathbf y\sim N(\mathbf 0, K_y)$ with $K_y=K+\sigma_n^2I$, so

$$\log p(\mathbf y\mid X,\boldsymbol\theta) = -\tfrac12\,\mathbf y^\top K_y^{-1}\mathbf y\;-\;\tfrac12\log\det K_y\;-\;\tfrac n2\log 2\pi.$$

**Reading it piece by piece:**
- **$-\tfrac12\mathbf y^\top K_y^{-1}\mathbf y$** - the **data-fit** term: how well the model explains the observed outputs.
- **$-\tfrac12\log\det K_y$** - the **complexity penalty**: flexible kernels (small $\ell$) spread probability over many possible datasets, giving a large determinant and a large penalty.
- **$-\tfrac n2\log2\pi$** - a constant.

This is an automatic Occam's razor (Chapter 14's bias-variance balance, derived rather than imposed): too-simple kernels fit badly, too-flexible ones are penalized, and the optimum sits in between. We maximize it over $\boldsymbol\theta$ by gradient ascent (this is Chapter 10's MLE again, one level up - sometimes called type-II maximum likelihood).

## Worked example - a 3-point GP by hand

Training data: $x=(-1,0,1)$, $y=(0,1,0.5)$. Use the RBF kernel with $\ell=1$, $\sigma_f^2=1$, noise $\sigma_n^2=0.1$. Predict at $x_*=0.5$.

**Step 1 - kernel matrix.** $k(x,x')=\exp(-(x-x')^2/2)$: distance 1 gives $e^{-0.5}=0.6065$, distance 2 gives $e^{-2}=0.1353$. Adding noise to the diagonal:

$$K+0.1I=\begin{pmatrix}1.1&0.6065&0.1353\\0.6065&1.1&0.6065\\0.1353&0.6065&1.1\end{pmatrix},\qquad (K+0.1I)^{-1}\approx\begin{pmatrix}1.4009&-0.9733&0.3643\\-0.9733&1.9824&-0.9733\\0.3643&-0.9733&1.4009\end{pmatrix}.$$

**Step 2 - weights.** $\boldsymbol\alpha=(K+0.1I)^{-1}\mathbf y$. First component: $1.4009(0)-0.9733(1)+0.3643(0.5)=-0.7912$. Doing all three:

$$\boldsymbol\alpha\approx(-0.7912,\ 1.4958,\ -0.2729)^\top.$$

**Step 3 - cross-covariances.** Distances from $x_*=0.5$ are $1.5, 0.5, 0.5$, so $\mathbf k_*=(e^{-1.125},e^{-0.125},e^{-0.125})=(0.3247,\ 0.8825,\ 0.8825)$ and $k_{**}=1$.

**Step 4 - posterior mean.** $\bar f_*=\mathbf k_*^\top\boldsymbol\alpha=0.3247(-0.7912)+0.8825(1.4958)+0.8825(-0.2729)=-0.2569+1.3200-0.2408=\mathbf{0.8224}$.

**Step 5 - posterior variance.** First $\mathbf v=(K+0.1I)^{-1}\mathbf k_*$, then $\mathbf k_*^\top\mathbf v=0.9176$, so $\operatorname{Var}(f_*)=1-0.9176=\mathbf{0.0824}$, standard deviation $0.287$. A 95% interval for $f(0.5)$ is $0.8224\pm1.96(0.287)=[0.260,\ 1.385]$.

**Sanity check.** The prediction 0.82 lies between the neighbours' outputs $y(0)=1$ and $y(1)=0.5$, consistent with its neighbours, and the uncertainty (variance 0.08) is far below the prior's 1, because two training points are within half a unit.

**Step 6 - marginal likelihood.** $\log\det(K+0.1I)=-0.5090$ and $-\tfrac12\mathbf y^\top\boldsymbol\alpha=-\tfrac12(0\cdot(-0.7912)+1\cdot1.4958+0.5\cdot(-0.2729))=-0.6797$. Then

$$\log p(\mathbf y)=-0.6797-\tfrac12(-0.5090)-\tfrac32\ln(2\pi)=-0.6797+0.2545-2.7568=-3.1820.$$

`scikit-learn`'s `GaussianProcessRegressor` returns mean 0.8224, variance 0.0824 and log marginal likelihood -3.1820 - an exact match.

**Choosing $\ell$ on real data.** The script generates 12 noisy points from $\sin x$ and evaluates the marginal likelihood at several length-scales:

| $\ell$ | 0.1 | 0.3 | 1.0 | 3.0 | 10.0 |
|---|---|---|---|---|---|
| $\log p(\mathbf y)$ | -12.8 | -8.2 | **1.13** | -5.2 | -36.6 |

Too small a length-scale cannot explain the smooth data without huge complexity penalty; too large a one cannot fit the curvature. $\ell=1$ (the sine's natural scale) wins by a wide margin, with no cross-validation required.

## Bayesian optimization

We want $x^\dagger=\arg\max_x f(x)$ where each evaluation of $f$ is expensive (training a network for hours). The loop is: fit a GP to the evaluations so far, use an **acquisition function** $\alpha(x)$ computed from the posterior mean $\mu(x)$ and standard deviation $s(x)$ to choose the next point, evaluate it, repeat. Two classics (UCB for GPs is analyzed in [3], expected improvement in [4]; [5] is a review), with $\tau$ the best value observed so far and $\Phi,\phi$ the standard Normal CDF and density:

$$\mathrm{UCB}(x)=\mu(x)+\kappa\,s(x),\qquad \mathrm{EI}(x)=(\mu(x)-\tau)\,\Phi(z)+s(x)\,\phi(z),\quad z=\frac{\mu(x)-\tau}{s(x)}.$$

**Reading it piece by piece:**
- **UCB** - exactly Chapter 42's optimism, with the GP's $s(x)$ playing the confidence radius and $\kappa$ (often 2) the exploration weight.
- **EI** - the *expected improvement*: the average of $\max(f(x)-\tau,0)$ under the posterior at $x$. The first term rewards a high mean (exploitation), the second rewards high uncertainty (exploration).
- **$z$** - how many standard deviations the posterior mean is above the incumbent; a point may have $\mu<\tau$ and still have positive EI if $s$ is large enough.
- **Thompson sampling** also works: draw one function from the posterior and maximize it - the continuous analogue of Chapter 42's sampled arms.

EI numbers: with incumbent $\tau=0.9$, a point with $(\mu,s)=(0.8,0.3)$ has $z=-0.333$, $\Phi=0.3694$, $\phi=0.3774$, so $\mathrm{EI}=(-0.1)(0.3694)+0.3(0.3774)=0.0763$. A point with a *lower* mean but more uncertainty, $(0.7,0.6)$, has $z=-0.333$ again and $\mathrm{EI}=(-0.2)(0.3694)+0.6(0.3774)=0.1525$ - twice as attractive. That is exploration, quantified.

In the script, a Matern-5/2 GP with EI optimizes a wiggly 1-D function with 3 random starts plus 12 EI steps (15 evaluations total). Averaged over 8 seeds, BO finds the true maximum (simple regret 0.0000 to four decimals) while 15 random evaluations leave a gap of 0.081.

### The full loop in six lines

1. Evaluate $f$ at a few (3 to 10) space-filling initial points, for example random or Sobol.
2. Fit the GP; optimize hyperparameters by the marginal likelihood.
3. Compute $\mu(x),s(x)$ on a candidate set or by gradient search.
4. Choose $x_{\text{next}}=\arg\max\ \mathrm{EI}(x)$ (or UCB).
5. Evaluate $f(x_{\text{next}})$ and append it to the data.
6. Stop when the budget is exhausted or when the maximum EI falls below a tolerance.

Note that step 4 maximizes a *cheap* function (the acquisition) to decide where to spend one *expensive* evaluation - that asymmetry is the whole reason the method pays off.

### Kernel cheat-sheet

| Kernel | Smoothness of samples | Typical use |
|---|---|---|
| RBF | infinitely differentiable | smooth physical quantities, low noise |
| Matern 5/2 | twice differentiable | default for Bayesian optimization |
| Matern 3/2 | once differentiable | rougher time series, noisy objectives |
| Periodic | repeats exactly | seasonality (multiply with RBF to allow drift) |
| Linear | straight lines | recovers Bayesian linear regression |

## Practical considerations

- **Scale.** Beyond a few thousand points, use sparse GPs (inducing points) or random-feature approximations; in high dimensions (above roughly 20) GPs struggle because distances become uninformative (Chapter 20's curse of dimensionality).
- **Noise.** If evaluating the objective is stochastic (a training run with a random seed), keep $\sigma_n^2>0$ and take the incumbent $\tau$ as the best posterior *mean*, not the best noisy observation.
- **Mixed spaces.** Learning rates live on a log scale - optimize $\log\eta$. Categorical or conditional hyperparameters need special kernels or tree-based surrogates (such as random forests used by SMAC, or TPE's density-ratio approach).
- **Parallelism.** Evaluate several points at once by "fantasizing" outcomes for pending points or by drawing several Thompson samples.

## Link to neural networks

A neural network with one hidden layer of $N$ i.i.d. random weights, as the width $N\to\infty$, becomes a Gaussian process at initialization (Neal [6]): the output is a sum of $N$ independent terms, so by the central limit theorem (Chapter 9) it is Normal, and its covariance across inputs defines a kernel (the NNGP kernel; for ReLU it is the arc-cosine kernel). Deep networks give the same result layer by layer [7]. Training with gradient descent in the infinite-width limit (the "lazy" or NTK regime) is described by kernel regression with the **Neural Tangent Kernel** [8]. This explains why very wide networks behave like kernel machines and also why finite-width, feature-learning networks beat them - they escape the kernel regime. For practitioners, the lesson is that a GP is not an exotic competitor to neural networks; it is the infinite-width limit of the same model class, with exact uncertainty included.

## Run it yourself

`book/code/ch43_gaussian_processes_bayesian_optimization.py` reproduces the 3-point example above from first principles (kernel matrix, solve, mean, variance, marginal likelihood) and checks it against `scikit-learn`, compares RBF and Matern kernels, selects a length-scale by marginal likelihood, and runs a Bayesian-optimization loop with Expected Improvement against random search. It finishes in under 30 seconds and saves its plot to `/tmp`.

```bash
python book/code/ch43_gaussian_processes_bayesian_optimization.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Hyperparameter tuning**: Bayesian optimization (for example Spearmint, Ax/BoTorch [9], Vertex Vizier) tunes learning rates, regularization and architecture choices for models whose single training run costs hours, using this chapter's GP-plus-acquisition loop.
- **Calibrated uncertainty**: GPs give principled error bars, valuable in safety-critical regression and as the surrogate behind active-learning (choose the next label where the posterior variance is largest).
- **Theory of wide networks**: the NNGP and NTK results explain initialization scaling, why overparameterized networks can interpolate yet generalize (Chapter 35), and give exact predictions in the infinite-width limit.
- **Experiment design and science**: materials discovery, chip design and drug search all use BO, because each "evaluation" is a lab experiment or simulation costing real money.
- **Quant finance**: GPs model smooth surfaces - implied-volatility surfaces, yield curves, transaction-cost curves - with uncertainty, and BO tunes trading-strategy parameters when each backtest is slow (with the major caveat of overfitting the backtest: Chapter 22).

**In everyday, non-AI life:**

- **Tuning a recipe or a bike fit**: each try is costly, so you intuitively pick the next try near what worked (exploitation) or in an untried region (exploration) - EI makes that instinct precise.
- **Interpolating a weather map**: estimating temperature at an unmeasured location from nearby stations, with more confidence near stations, is kriging - a GP by another name, used for decades in geostatistics.

## Check your understanding

- Why does the GP posterior variance not depend on the observed $y$ values, only on the input locations?
- What happens to the posterior mean and variance at $x_*$ as $\ell\to0$? As $\ell\to\infty$?
- Explain why the marginal likelihood penalizes both too-simple and too-flexible kernels without a validation set.

## Exercises

### Exercise 1 - Conditioning a bivariate Normal
$(a,b)$ is Normal with means $0$, variances $1$ and $4$, and covariance $1.2$. Find the distribution of $a$ given $b=2$.

<details><summary>Show solution</summary>

$\Sigma_{ab}\Sigma_{bb}^{-1}=1.2/4=0.3$. Mean $=0.3\times2=0.6$. Variance $=1-1.2^2/4=1-0.36=0.64$. So $a\mid b=2\sim N(0.6,\ 0.64)$ (sd 0.8). The correlation is $1.2/\sqrt{1\cdot4}=0.6$, and $1-0.6^2=0.64$ confirms the variance reduction.

</details>

### Exercise 2 - One-point GP
A single training point $x=0$, $y=1$, RBF kernel with $\ell=1,\sigma_f^2=1$ and noise $\sigma_n^2=0.25$. Compute the posterior mean and variance at $x_*=1$.

<details><summary>Show solution</summary>

$K+\sigma_n^2=1.25$, $k_*=e^{-0.5}=0.6065$. Mean $=0.6065\times1/1.25=0.4852$. Variance $=1-0.6065^2/1.25=1-0.3679/1.25=1-0.2943=0.7057$.

The mean is shrunk well below the observed 1 for two reasons: the point is one length-scale away (correlation 0.61) and the noise term discounts the observation. The variance stays high (0.71 of the prior 1) because a single noisy point says little about a place a full length-scale away.

</details>

### Exercise 3 - Expected improvement
With incumbent $\tau=0.9$, candidate A has $(\mu,s)=(1.0,0.05)$ and candidate B has $(\mu,s)=(0.8,0.3)$. Which has the larger EI? (Use $\Phi(2)=0.9772$, $\phi(2)=0.0540$, $\Phi(-1/3)=0.3694$, $\phi(-1/3)=0.3774$.)

<details><summary>Show solution</summary>

A: $z=(1.0-0.9)/0.05=2$, $\mathrm{EI}=0.1(0.9772)+0.05(0.0540)=0.09772+0.0027=0.1004$.

B: $z=-0.333$, $\mathrm{EI}=(-0.1)(0.3694)+0.3(0.3774)=-0.03694+0.11322=0.0763$.

A wins: its mean is already above the incumbent with little doubt, so improvement is nearly certain. But if B's $s$ were 0.5 instead of 0.3, then $z=-0.2$ and $\mathrm{EI}=(-0.1)(0.4207)+0.5(0.3910)=0.1534$, overtaking A - uncertainty can outbid a good mean.

</details>

### Exercise 4 - Which kernel for which data?
You are tuning a learning rate and the validation loss as a function of $\log\eta$ is smooth overall but has small irregular bumps from seed noise. Which kernel and which noise setting do you choose, and why?

<details><summary>Show solution</summary>

Use **Matern 5/2** (or 3/2): the RBF assumes infinite smoothness and tends to be overconfident and to overfit local bumps, while Matern allows realistic roughness. Keep $\sigma_n^2$ **learnable and positive**, so the GP attributes the bump-to-bump jitter to noise rather than forcing the function through every point; the marginal likelihood will pick a noise level that balances fit and complexity. Model the input as $\log\eta$, since loss varies on a multiplicative scale in the learning rate.

</details>

### Exercise 5 - Conceptual: GP vs neural network surrogate
Give two reasons a GP rather than a neural network is the default surrogate in Bayesian optimization of an expensive objective.

<details><summary>Show solution</summary>

(1) **Data scale**: with 20-200 evaluations a neural network overfits and gives no reliable uncertainty, whereas a GP is exact, well-calibrated, and its $O(n^3)$ cost is trivial at that size. (2) **Closed-form uncertainty**: acquisition functions like EI and UCB need $\mu(x)$ and $s(x)$ analytically at thousands of candidate points - the GP supplies both in closed form, while a neural network would need an ensemble or approximate Bayesian machinery. In very high dimensions or at tens of thousands of evaluations the balance shifts toward neural or tree-based surrogates.

</details>

### Exercise 6 - Sampling from a GP
Two inputs have $k(x_1,x_1)=k(x_2,x_2)=1$ and $k(x_1,x_2)=0.8$. Find the Cholesky factor $L$ and use $\mathbf z=(1,-1)^\top$ to produce a sample $\mathbf f=L\mathbf z$.

<details><summary>Show solution</summary>

$K=\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}$. Cholesky: $L_{11}=1$, $L_{21}=0.8$, $L_{22}=\sqrt{1-0.64}=0.6$, so $L=\begin{pmatrix}1&0\\0.8&0.6\end{pmatrix}$. Then $\mathbf f=L\mathbf z=(1,\ 0.8-0.6)^\top=(1,\ 0.2)^\top$. Check: $LL^\top=\begin{pmatrix}1&0.8\\0.8&0.64+0.36\end{pmatrix}=K$. The second value is a draw from $N(0.8f_1,\,0.36)$ - exactly the conditioning rule from the first section.

</details>

## What's next

The following material moves from learning functions to using them in decisions at scale. The common thread from Chapters 17, 42 and 43 - maintain calibrated uncertainty and spend your next experiment where it is worth the most - is what turns statistics from description into action.

## References

[1] Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. ISBN 0-262-18253-X. <https://gaussianprocess.org/gpml/>

[2] Snoek, J., Larochelle, H., Adams, R. P. (2012). Practical Bayesian Optimization of Machine Learning Algorithms. *Advances in Neural Information Processing Systems 25 (NIPS 2012)*. <https://arxiv.org/abs/1206.2944>

[3] Srinivas, N., Krause, A., Kakade, S. M., Seeger, M. (2010). Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental Design. *Proceedings of the 27th International Conference on Machine Learning (ICML 2010)*. <https://arxiv.org/abs/0912.3995>

[4] Jones, D. R., Schonlau, M., Welch, W. J. (1998). Efficient Global Optimization of Expensive Black-Box Functions. *Journal of Global Optimization*, 13(4), 455-492. <https://doi.org/10.1023/A:1008306431147>

[5] Shahriari, B., Swersky, K., Wang, Z., Adams, R. P., de Freitas, N. (2016). Taking the Human Out of the Loop: A Review of Bayesian Optimization. *Proceedings of the IEEE*, 104(1), 148-175. <https://doi.org/10.1109/JPROC.2015.2494218>

[6] Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics 118, Springer, New York. ISBN 978-0-387-94724-2. <https://doi.org/10.1007/978-1-4612-0745-0>

[7] Lee, J., Bahri, Y., Novak, R., Schoenholz, S. S., Pennington, J., Sohl-Dickstein, J. (2018). Deep Neural Networks as Gaussian Processes. *International Conference on Learning Representations (ICLR 2018)*. <https://arxiv.org/abs/1711.00165>

[8] Jacot, A., Gabriel, F., Hongler, C. (2018). Neural Tangent Kernel: Convergence and Generalization in Neural Networks. *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*. <https://arxiv.org/abs/1806.07572>

[9] Balandat, M., Karrer, B., Jiang, D. R., Daulton, S., Letham, B., Wilson, A. G., et al. (2020). BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization. *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://arxiv.org/abs/1910.06403>
