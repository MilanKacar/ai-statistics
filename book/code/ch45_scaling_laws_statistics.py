"""
Chapter 45 companion script: The Statistics of Scaling Laws

1) Hand-worked fit on a small synthetic table: log-space line vs nonlinear
   least squares for L(N) = a N^-b + c.
2) Bootstrap confidence interval on the exponent b.
3) Extrapolation risk: fit on small models, predict a 100x larger one.
4) Why a log-log line misleads when the irreducible loss c is ignored.
5) Chinchilla-style compute-optimal split via Lagrange multipliers.
Headless: matplotlib Agg, nothing saved.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize

rng = np.random.default_rng(seed=45)

# ---------------------------------------------------------------------------
# 1) Hand-worked synthetic table: N in millions of parameters
# ---------------------------------------------------------------------------
N = np.array([1, 3, 10, 30, 100, 300], dtype=float)
L = np.array([4.60, 3.84, 3.33, 3.05, 2.88, 2.80])

print("=== Part 1: fitting L(N) = a N^-b + c ===")
# (a) naive log-log line, ignoring c
slope, intercept = np.polyfit(np.log(N), np.log(L), 1)
print(f"naive log-log line: L ~ {np.exp(intercept):.3f} * N^{slope:.4f}  (exponent b_naive = {-slope:.4f})")

# (b) if c were known (c=2.6), the line in log(L-c) is exact-ish
c_known = 2.6
s2, i2 = np.polyfit(np.log(N), np.log(L - c_known), 1)
print(f"with c=2.6 known: a={np.exp(i2):.3f}, b={-s2:.4f}")

# (c) nonlinear least squares
def f(n, a, b, c):
    return a * n ** (-b) + c

popt, pcov = optimize.curve_fit(f, N, L, p0=[2, 0.5, 2.5], maxfev=20000)
resid = L - f(N, *popt)
print(f"NLS fit: a={popt[0]:.3f}, b={popt[1]:.4f}, c={popt[2]:.4f}; RSS={np.sum(resid**2):.5f}")
print(f"residuals: {np.round(resid, 4)}")
print(f"asymptotic SE: {np.sqrt(np.diag(pcov)).round(4)}")
print(f"prediction at N=1000: NLS = {f(1000, *popt):.4f}, naive log-log = {np.exp(intercept)*1000**slope:.4f}")
print()

# ---------------------------------------------------------------------------
# 2) Bootstrap CI on b (residual bootstrap)
# ---------------------------------------------------------------------------
print("=== Part 2: residual bootstrap CI for b ===")
fitted = f(N, *popt)
bs = []
for _ in range(2000):
    Lb = fitted + rng.choice(resid, size=len(N), replace=True) * np.sqrt(len(N) / (len(N) - 3))
    try:
        pb, _ = optimize.curve_fit(f, N, Lb, p0=popt, maxfev=20000)
        if 0 < pb[1] < 3:
            bs.append(pb)
    except RuntimeError:
        pass
bs = np.array(bs)
print(f"converged bootstrap fits: {len(bs)} / 2000")
print(f"b percentile 95% CI: [{np.percentile(bs[:,1], 2.5):.3f}, {np.percentile(bs[:,1], 97.5):.3f}]")
print(f"c percentile 95% CI: [{np.percentile(bs[:,2], 2.5):.3f}, {np.percentile(bs[:,2], 97.5):.3f}]")
pred_big = f(1e4, bs[:, 0], bs[:, 1], bs[:, 2])
print(f"prediction at N=10000: 95% band [{np.percentile(pred_big,2.5):.3f}, {np.percentile(pred_big,97.5):.3f}]")
print()

# ---------------------------------------------------------------------------
# 3) Extrapolation risk with a known truth
# ---------------------------------------------------------------------------
print("=== Part 3: extrapolation risk (truth: a=3.0, b=0.30, c=1.8, noise sd 0.02) ===")
true = (3.0, 0.30, 1.8)
Ns = np.logspace(0, 3, 7)                       # 1 .. 1000
Ls = f(Ns, *true) + rng.normal(0, 0.02, len(Ns))
for upto in [4, 5, 7]:
    p, _ = optimize.curve_fit(f, Ns[:upto], Ls[:upto], p0=[2, 0.4, 1.5], maxfev=50000)
    target = 1e5
    print(f"fit on N<={Ns[upto-1]:7.1f}: b={p[1]:.3f}, c={p[2]:.3f}, "
          f"pred(1e5)={f(target,*p):.3f}, truth={f(target,*true):.3f}")
print()

# ---------------------------------------------------------------------------
# 4) Why a log-log line misleads
# ---------------------------------------------------------------------------
print("=== Part 4: log-log line with hidden floor ===")
Nn = np.logspace(1, 4, 20)
Ln = f(Nn, 3.0, 0.30, 1.8)
sl, it = np.polyfit(np.log(Nn), np.log(Ln), 1)
r2 = np.corrcoef(np.log(Nn), np.log(Ln))[0, 1] ** 2
print(f"true b=0.30 but log-log slope = {-sl:.4f} with R^2 = {r2:.4f} (looks like a great line)")
print(f"line predicts loss at N=1e8: {np.exp(it)*1e8**sl:.3f}; truth: {f(1e8,3.0,0.30,1.8):.3f}")
print()

# ---------------------------------------------------------------------------
# 5) Compute-optimal allocation: L(N,D) = E + A/N^alpha + B/D^beta, C = 6 N D
# ---------------------------------------------------------------------------
print("=== Part 5: compute-optimal split via Lagrange multipliers ===")
E, A, B, al, be = 1.7, 400.0, 410.0, 0.34, 0.28

def loss_ND(N_, D_):
    return E + A / N_ ** al + B / D_ ** be

def optimal(C):
    # Lagrangian stationarity gives  alpha*A/N^alpha = beta*B/D^beta ; solve with C=6ND
    g = lambda logN: al * A / np.exp(logN) ** al - be * B / (C / (6 * np.exp(logN))) ** be
    logN = optimize.brentq(g, np.log(1e3), np.log(1e14))
    n_ = np.exp(logN)
    return n_, C / (6 * n_)

for C in [1e18, 1e20, 1e22]:
    n_, d_ = optimal(C)
    # brute-force check on a grid
    grid = np.logspace(np.log10(n_) - 1, np.log10(n_) + 1, 4001)
    brute = grid[np.argmin(loss_ND(grid, C / (6 * grid)))]
    print(f"C={C:.0e}: N*={n_:.3e}, D*={d_:.3e}, D/N={d_/n_:6.1f}, loss={loss_ND(n_, d_):.4f}, brute N={brute:.3e}")
a_exp = be / (al + be)
print(f"theory: N* ~ C^{a_exp:.4f}, D* ~ C^{al/(al+be):.4f}")
n1, _ = optimal(1e20); n2, _ = optimal(1e22)
print(f"measured N* exponent over 100x compute: {np.log(n2/n1)/np.log(100):.4f}")

# overall sanity figure (closed, not saved)
fig, ax = plt.subplots()
ax.loglog(N, L, "o"); xs = np.logspace(0, 3, 50); ax.loglog(xs, f(xs, *popt))
plt.close(fig)
