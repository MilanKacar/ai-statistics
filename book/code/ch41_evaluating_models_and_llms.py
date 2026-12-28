"""
Chapter 41 companion script: Evaluating Models and LLMs Statistically

1) Accuracy as a binomial proportion: Wald vs Wilson intervals.
2) Paired comparison of two models: McNemar test and paired bootstrap vs unpaired z-test.
3) Clustered questions: design effect and inflated standard error (with simulation).
4) Calibration: ECE and Brier score.
5) Power / sample size for an A/B test of model versions.
6) Multiple comparisons on a leaderboard (Bonferroni, Holm, Benjamini-Hochberg).
7) pass@k unbiased estimator.
8) LLM-as-judge agreement: Cohen's kappa.
Headless, no files written.
"""

import numpy as np
from math import comb
from scipy import stats

rng = np.random.default_rng(seed=41)
z = stats.norm.ppf(0.975)

# ---------------------------------------------------------------------------
# 1) Binomial proportion intervals
# ---------------------------------------------------------------------------
def wald(k, n):
    p = k / n; se = np.sqrt(p * (1 - p) / n)
    return p - z * se, p + z * se

def wilson(k, n):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

print("=== Part 1: accuracy confidence intervals ===")
for k, n in [(780, 1000), (48, 50), (9, 10)]:
    w, s = wald(k, n), wilson(k, n)
    print(f"{k}/{n}: acc={k/n:.3f}  Wald=({w[0]:.4f},{w[1]:.4f})  Wilson=({s[0]:.4f},{s[1]:.4f})")
print()

# ---------------------------------------------------------------------------
# 2) Paired comparison
# ---------------------------------------------------------------------------
print("=== Part 2: paired comparison of models A and B on the same 500 questions ===")
both, a_only, b_only, neither = 350, 60, 40, 50
n = both + a_only + b_only + neither
acc_a, acc_b = (both + a_only) / n, (both + b_only) / n
print(f"acc A={acc_a:.3f}, acc B={acc_b:.3f}, diff={acc_a-acc_b:.3f}")
chi2 = (a_only - b_only) ** 2 / (a_only + b_only)
print(f"McNemar chi2={chi2:.3f}, p={stats.chi2.sf(chi2, 1):.4f}")
print(f"Exact McNemar (binomial) p={stats.binomtest(a_only, a_only + b_only, 0.5).pvalue:.4f}")
se_unpaired = np.sqrt(acc_a * (1 - acc_a) / n + acc_b * (1 - acc_b) / n)
zu = (acc_a - acc_b) / se_unpaired
print(f"Unpaired z={zu:.3f}, p={2*stats.norm.sf(abs(zu)):.4f}  (ignores pairing: much less powerful)")
d = np.array([1] * a_only + [-1] * b_only + [0] * (both + neither))
boots = np.array([rng.choice(d, n).mean() for _ in range(5000)])
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"Paired bootstrap 95% CI for diff: ({lo:.4f}, {hi:.4f})")
print(f"Paired SE (analytic) = {d.std(ddof=1)/np.sqrt(n):.4f} vs unpaired SE = {se_unpaired:.4f}")
print()

# ---------------------------------------------------------------------------
# 3) Clustered questions
# ---------------------------------------------------------------------------
print("=== Part 3: clustered questions (design effect) ===")
n_total, m, rho, p = 1000, 10, 0.3, 0.78
deff = 1 + (m - 1) * rho
se_naive = np.sqrt(p * (1 - p) / n_total)
print(f"design effect = 1+({m}-1)*{rho} = {deff:.2f}; effective n = {n_total/deff:.1f}")
print(f"naive SE = {se_naive:.4f}; clustered SE = {se_naive*np.sqrt(deff):.4f}")
# simulate: 100 sources x 10 questions, source-level difficulty via beta-binomial with ICC 0.3
a_b = p * (1 / rho - 1), (1 - p) * (1 / rho - 1)   # beta params giving ICC rho
means = []
for _ in range(4000):
    ps = rng.beta(a_b[0], a_b[1], size=100)
    means.append(rng.binomial(m, ps).sum() / n_total)
print(f"simulated SD of accuracy across repeated benchmarks = {np.std(means):.4f}")
print()

# ---------------------------------------------------------------------------
# 4) Calibration
# ---------------------------------------------------------------------------
print("=== Part 4: ECE and Brier ===")
bins = [(100, 0.60, 0.50), (200, 0.80, 0.70), (100, 0.95, 0.90)]
N = sum(b[0] for b in bins)
ece = sum(c / N * abs(conf - acc) for c, conf, acc in bins)
print(f"ECE (hand example) = {ece:.4f}")
pr, y = np.array([0.9, 0.8, 0.3, 0.6]), np.array([1, 1, 0, 0])
print(f"Brier (hand example) = {np.mean((pr-y)**2):.4f}")
conf = rng.uniform(0.5, 1, 20000)
correct = rng.random(20000) < conf - 0.10          # overconfident by 10 points
edges = np.linspace(0.5, 1, 11)
idx = np.digitize(conf, edges[1:-1])
ece_sim = sum(np.mean(idx == b) * abs(conf[idx == b].mean() - correct[idx == b].mean()) for b in range(10))
print(f"simulated overconfident model: ECE={ece_sim:.4f}, Brier={np.mean((conf-correct)**2):.4f}")
print()

# ---------------------------------------------------------------------------
# 5) Power and sample size
# ---------------------------------------------------------------------------
print("=== Part 5: A/B sample size (p1=0.70 vs p2=0.72, alpha=0.05, power=0.80) ===")
p1, p2 = 0.70, 0.72
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
n_arm = (za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2
print(f"n per arm (independent) = {n_arm:.1f} -> {int(np.ceil(n_arm))}")
# paired: discordant rate q, diff delta=0.02 ; n = (za*sqrt(q)+zb*sqrt(q-delta^2))^2/delta^2
q, delta = 0.10, 0.02
n_pair = (za * np.sqrt(q) + zb * np.sqrt(q - delta**2)) ** 2 / delta**2
print(f"paired design, discordant rate {q}: n = {n_pair:.1f} -> {int(np.ceil(n_pair))}")
print()

# ---------------------------------------------------------------------------
# 6) Multiple comparisons
# ---------------------------------------------------------------------------
print("=== Part 6: leaderboard with 20 comparisons ===")
print(f"P(at least one false positive at alpha=.05) = {1-0.95**20:.4f}")
print(f"Bonferroni per-test alpha = {0.05/20:.4f}")
pv = np.array([0.001, 0.008, 0.012, 0.03, 0.04, 0.2, 0.5, 0.7])
m_ = len(pv); order = np.argsort(pv)
holm = [pv[i] <= 0.05 / (m_ - r) for r, i in enumerate(order)]
bh_thr = 0.05 * (np.arange(1, m_ + 1)) / m_
k_bh = max([r + 1 for r in range(m_) if pv[order][r] <= bh_thr[r]], default=0)
print(f"8 p-values {pv.tolist()}")
print(f"Bonferroni rejects: {int(np.sum(pv <= 0.05/m_))}; BH rejects: {k_bh}")
print()

# ---------------------------------------------------------------------------
# 7) pass@k
# ---------------------------------------------------------------------------
print("=== Part 7: pass@k (n=20 samples, c=5 correct) ===")
def pass_at_k(n, c, k):
    return 1.0 - comb(n - c, k) / comb(n, k)
for k in (1, 5, 10):
    print(f"pass@{k} = {pass_at_k(20, 5, k):.4f}   naive 1-(1-c/n)^k = {1-(1-5/20)**k:.4f}")
print()

# ---------------------------------------------------------------------------
# 8) Cohen's kappa
# ---------------------------------------------------------------------------
print("=== Part 8: judge vs human agreement ===")
yy, yn, ny, nn = 40, 10, 20, 30
tot = yy + yn + ny + nn
po = (yy + nn) / tot
pe = ((yy + yn) / tot) * ((yy + ny) / tot) + ((ny + nn) / tot) * ((yn + nn) / tot)
kappa = (po - pe) / (1 - pe)
print(f"observed agreement={po:.2f}, chance agreement={pe:.2f}, kappa={kappa:.3f}")
