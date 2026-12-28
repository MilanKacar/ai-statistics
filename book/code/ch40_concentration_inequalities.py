"""
Chapter 40 companion script: Concentration Inequalities

1) Markov and Chebyshev bounds vs. the exact tail of a simple distribution.
2) Hoeffding vs. exact binomial vs. CLT for n fair-coin flips (n=1000, t=0.05).
3) Sample-size formula n >= ln(2/delta)/(2 eps^2) and the union-bound (PAC) version.
4) Chernoff (MGF) bound for a Bernoulli sum, optimized over lambda.
5) Drawdown-style tail: sub-Gaussian bound vs. Gaussian vs. simulation.
Runs headless; saves one figure to /tmp.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(seed=40)

# ---------------------------------------------------------------------------
# 1) Markov and Chebyshev
# ---------------------------------------------------------------------------
print("=== Part 1: Markov and Chebyshev ===")
mean_x = 50.0
a = 200.0
print(f"Markov: X>=0, E[X]={mean_x}: P(X>={a:.0f}) <= {mean_x/a:.4f}")
x = rng.exponential(scale=mean_x, size=1_000_000)
print(f"  Exponential(mean 50) exact P(X>=200) = {np.exp(-a/mean_x):.4f}; simulated {np.mean(x>=a):.4f}")
for k in (2, 3, 5):
    print(f"Chebyshev k={k}: P(|X-mu|>={k} sigma) <= {1/k**2:.4f};  Normal exact = {2*stats.norm.sf(k):.5f}")
print()

# ---------------------------------------------------------------------------
# 2) Hoeffding vs exact vs CLT
# ---------------------------------------------------------------------------
print("=== Part 2: Hoeffding vs exact binomial vs CLT (n=1000, p=0.5, t=0.05) ===")
n, p, t = 1000, 0.5, 0.05
hoeff = 2 * np.exp(-2 * n * t**2)
# exact: |S/n - 0.5| >= 0.05  <=>  S <= 450 or S >= 550
exact = stats.binom.cdf(450, n, p) + stats.binom.sf(549, n, p)
se = np.sqrt(p * (1 - p) / n)
clt = 2 * stats.norm.sf(t / se)
cheb = p * (1 - p) / (n * t**2)
print(f"Chebyshev bound : {cheb:.5f}")
print(f"Hoeffding bound : {hoeff:.5f}")
print(f"Exact binomial  : {exact:.5f}")
print(f"CLT approximation: {clt:.5f}")
print()

# ---------------------------------------------------------------------------
# 3) Sample sizes
# ---------------------------------------------------------------------------
print("=== Part 3: sample size from Hoeffding and union bound ===")
eps, delta = 0.02, 0.05
n_single = np.log(2 / delta) / (2 * eps**2)
print(f"One classifier, eps={eps}, delta={delta}: n >= {n_single:.1f} -> {int(np.ceil(n_single))}")
H = 1000
eps2 = 0.05
n_union = (np.log(H) + np.log(2 / delta)) / (2 * eps2**2)
print(f"|H|={H} classifiers, eps={eps2}, delta={delta}: n >= {n_union:.1f} -> {int(np.ceil(n_union))}")
print(f"  (a single classifier at eps={eps2} would need {np.log(2/delta)/(2*eps2**2):.1f})")
print()

# ---------------------------------------------------------------------------
# 4) Chernoff bound for Bernoulli sum
# ---------------------------------------------------------------------------
print("=== Part 4: Chernoff bound, S ~ Binomial(100, 0.5), P(S >= 65) ===")
n4, p4, k4 = 100, 0.5, 65
lams = np.linspace(0.001, 2, 4000)
log_bound = -lams * k4 + n4 * np.log(1 - p4 + p4 * np.exp(lams))
best = np.argmin(log_bound)
print(f"optimal lambda = {lams[best]:.4f} (theory ln(0.65/0.35)={np.log(0.65/0.35):.4f})")
print(f"Chernoff bound = {np.exp(log_bound[best]):.5f}")
print(f"Hoeffding bound = {np.exp(-2*(n4)*0.15**2):.5f}")
print(f"Exact tail      = {stats.binom.sf(k4 - 1, n4, p4):.5f}")
print()

# ---------------------------------------------------------------------------
# 5) Drawdown-style tail
# ---------------------------------------------------------------------------
print("=== Part 5: P(cumulative return <= -20%) over 100 days, daily sd 1% ===")
n5, sigma, thr = 100, 0.01, 0.20
bound = np.exp(-thr**2 / (2 * n5 * sigma**2))
gauss = stats.norm.cdf(-thr / (sigma * np.sqrt(n5)))
r = rng.choice([-0.01, 0.01], size=(200_000, n5)).sum(axis=1)
print(f"Sub-Gaussian bound exp(-t^2/(2 n sigma^2)) = {bound:.4f}")
print(f"Gaussian (CLT) tail                        = {gauss:.4f}")
print(f"Simulated (+-1% coin-flip days)            = {np.mean(r <= -thr):.4f}")
print(f"Chebyshev (two-sided, /2)                  = {0.5/ (thr/(sigma*np.sqrt(n5)))**2:.4f}")

# Figure
ts = np.linspace(0.01, 0.15, 60)
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(ts, [stats.binom.cdf(n*(0.5-tt), n, 0.5) + stats.binom.sf(n*(0.5+tt)-1, n, 0.5) for tt in ts], label="exact")
ax.semilogy(ts, 2*np.exp(-2*n*ts**2), label="Hoeffding")
ax.semilogy(ts, np.minimum(1, 0.25/(n*ts**2)), label="Chebyshev")
ax.set_xlabel("deviation t"); ax.set_ylabel("P(|mean-0.5|>=t)"); ax.legend()
plt.tight_layout(); plt.savefig("/tmp/ch40_tails.png", dpi=80)
print("\nfigure saved to /tmp/ch40_tails.png")
