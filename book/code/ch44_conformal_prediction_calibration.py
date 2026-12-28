"""
Chapter 44 companion script: Conformal Prediction and Calibrated Uncertainty

1) Tiny hand example: split conformal quantile with n=9 calibration scores.
2) Coverage simulation: split conformal intervals cover >= 1-alpha, and the
   coverage over many calibration sets follows a Beta distribution.
3) Conformalized quantile regression (CQR) on heteroscedastic data.
4) Classification prediction sets (score = 1 - softmax prob of true class).
5) Temperature scaling and expected calibration error (ECE).
Headless: matplotlib Agg, nothing saved to the repo.
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, special, stats
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(seed=44)

# ---------------------------------------------------------------------------
# 1) Tiny hand example
# ---------------------------------------------------------------------------
alpha = 0.2
scores = np.array([0.4, 1.1, 0.7, 2.3, 0.2, 1.6, 0.9, 0.5, 1.3])  # |y - yhat| on calibration set
n = len(scores)
k = math.ceil((n + 1) * (1 - alpha))
qhat = np.sort(scores)[k - 1]
print("=== Part 1: tiny split-conformal example ===")
print(f"n={n}, alpha={alpha}, k=ceil((n+1)(1-alpha))={k}, level={k/n:.4f}")
print(f"sorted scores: {np.sort(scores)}")
print(f"qhat (k-th smallest) = {qhat}")
yhat_new = 10.0
print(f"prediction interval for yhat={yhat_new}: [{yhat_new-qhat:.1f}, {yhat_new+qhat:.1f}]")
print(f"naive empirical 80% quantile (np.quantile) = {np.quantile(scores, 0.8):.3f} (too small)")
print()

# ---------------------------------------------------------------------------
# 2) Coverage simulation
# ---------------------------------------------------------------------------
def conformal_coverage(n_cal, alpha, n_trials, n_test=2000):
    covs = []
    kk = math.ceil((n_cal + 1) * (1 - alpha))
    for _ in range(n_trials):
        cal = np.abs(rng.standard_t(df=3, size=n_cal))   # heavy tailed scores, no model needed
        q = np.sort(cal)[kk - 1] if kk <= n_cal else np.inf
        test = np.abs(rng.standard_t(df=3, size=n_test))
        covs.append(np.mean(test <= q))
    return np.array(covs)

print("=== Part 2: coverage simulation (alpha=0.1) ===")
for n_cal in [9, 19, 99, 999]:
    covs = conformal_coverage(n_cal, 0.1, 1000)
    kk = math.ceil((n_cal + 1) * 0.9)
    exact = kk / (n_cal + 1)
    print(f"n_cal={n_cal:4d}: mean coverage={covs.mean():.4f}  "
          f"theory k/(n+1)={exact:.4f}  sd={covs.std():.4f}  min={covs.min():.3f}")
n_cal = 99
kk = math.ceil((n_cal + 1) * 0.9)
print(f"n=99: coverage ~ Beta({kk}, {n_cal+1-kk}); sd theory = "
      f"{stats.beta.std(kk, n_cal+1-kk):.4f}")
print()

# ---------------------------------------------------------------------------
# 3) Conformalized quantile regression
# ---------------------------------------------------------------------------
def make_data(m):
    x = rng.uniform(0, 5, m)
    y = np.sin(x) + (0.1 + 0.4 * x) * rng.normal(size=m)   # noise grows with x
    return x.reshape(-1, 1), y

Xtr, ytr = make_data(1500)
Xcal, ycal = make_data(1000)
Xte, yte = make_data(5000)
alpha = 0.1
lo = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2, n_estimators=100, max_depth=2, random_state=0).fit(Xtr, ytr)
hi = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha / 2, n_estimators=100, max_depth=2, random_state=0).fit(Xtr, ytr)
s = np.maximum(lo.predict(Xcal) - ycal, ycal - hi.predict(Xcal))   # CQR score
kk = math.ceil((len(s) + 1) * (1 - alpha))
q = np.sort(s)[kk - 1]
lo_t, hi_t = lo.predict(Xte) - q, hi.predict(Xte) + q
raw_cov = np.mean((yte >= lo.predict(Xte)) & (yte <= hi.predict(Xte)))
cqr_cov = np.mean((yte >= lo_t) & (yte <= hi_t))
width_lo = np.mean((hi_t - lo_t)[Xte[:, 0] < 1])
width_hi = np.mean((hi_t - lo_t)[Xte[:, 0] > 4])
print("=== Part 3: conformalized quantile regression (target 90%) ===")
print(f"raw quantile-regression coverage = {raw_cov:.3f}")
print(f"CQR correction q = {q:.3f}, CQR coverage = {cqr_cov:.3f}")
print(f"mean width for x<1: {width_lo:.2f}; for x>4: {width_hi:.2f} (adaptive)")
print()

# ---------------------------------------------------------------------------
# 4) Classification sets
# ---------------------------------------------------------------------------
K = 5
def sample_clf(m):
    logits = rng.normal(size=(m, K)) * 1.5
    probs = special.softmax(logits, axis=1)
    y = np.array([rng.choice(K, p=p) for p in probs])      # model is perfectly calibrated here
    return probs, y

pc, yc = sample_clf(2000)
pt, yt = sample_clf(5000)
sc = 1 - pc[np.arange(len(yc)), yc]
alpha = 0.1
kk = math.ceil((len(sc) + 1) * (1 - alpha))
qc = np.sort(sc)[kk - 1]
sets = pt >= 1 - qc
cov = sets[np.arange(len(yt)), yt].mean()
print("=== Part 4: classification prediction sets (target 90%) ===")
print(f"qhat={qc:.4f}; coverage={cov:.3f}; mean set size={sets.sum(1).mean():.2f} (of {K} classes)")
print()

# ---------------------------------------------------------------------------
# 5) Temperature scaling and ECE
# ---------------------------------------------------------------------------
def ece(probs, y, bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return total

def make_overconfident(m, T_true=2.5):
    z = rng.normal(size=(m, K)) * 1.2
    p_true = special.softmax(z, axis=1)
    y = np.array([rng.choice(K, p=p) for p in p_true])
    return z * T_true, y        # the model reports logits inflated by T_true

zv, yv = make_overconfident(3000)
zt, yt2 = make_overconfident(5000)

def nll(T):
    return -np.mean(np.log(special.softmax(zv / T, axis=1)[np.arange(len(yv)), yv]))

T_hat = optimize.minimize_scalar(nll, bounds=(0.1, 10), method="bounded").x
print("=== Part 5: temperature scaling (true inflation T=2.5) ===")
print(f"fitted T = {T_hat:.3f}")
print(f"test ECE before = {ece(special.softmax(zt, 1), yt2):.4f}; "
      f"after = {ece(special.softmax(zt / T_hat, 1), yt2):.4f}")
print(f"test NLL before = {-np.mean(np.log(special.softmax(zt,1)[np.arange(len(yt2)), yt2])):.4f}; "
      f"after = {-np.mean(np.log(special.softmax(zt/T_hat,1)[np.arange(len(yt2)), yt2])):.4f}")

# reliability diagram (saved nowhere; shown only as a figure object)
fig, ax = plt.subplots(figsize=(5, 5))
for name, p in [("before", special.softmax(zt, 1)), ("after", special.softmax(zt / T_hat, 1))]:
    conf, acc = p.max(1), (p.argmax(1) == yt2)
    edges = np.linspace(0, 1, 11)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum() > 20:
            xs.append(conf[m].mean()); ys.append(acc[m].mean())
    ax.plot(xs, ys, "o-", label=name)
ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend()
plt.close(fig)
