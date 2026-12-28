"""
Chapter 58 companion script: Flow Matching and Rectified Flow (toy, 1-D)

Setting (paper notation of Lipman et al. 2210.02747 / Liu et al. 2209.03003):
  t=0 is noise x0 ~ N(0,1), t=1 is data x1 ~ q (here a 2-mode Gaussian mixture).
  Straight path  x_t = (1-t) x0 + t x1,  target velocity  x1 - x0.

Parts
 1) Hand example: one training triple for the CFM loss.
 2) Closed-form marginal velocity u_t(x) = E[x1 - x0 | x_t = x] for a Gaussian mixture,
    checked against a binned (non-parametric) regression of the CFM target.
 3) Theorem 2 check: FM and CFM gradients agree for a tiny linear velocity model.
 4) ODE sampling with Euler steps: error vs number of steps.
 5) Reflow in 1-D (exact, no learning noise): straightness and 1-step error improve.
Everything is numpy/scipy only and finishes in a few seconds.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import brentq

rng = np.random.default_rng(58)

# ------------------------------------------------------------------ data: q = mixture
PI = np.array([0.5, 0.5]); M = np.array([-2.0, 2.0]); S = np.array([0.3, 0.3])

def sample_q(n):
    k = rng.choice(2, size=n, p=PI)
    return M[k] + S[k] * rng.standard_normal(n)

def q_cdf(x):
    return sum(p * stats.norm.cdf(x, m, s) for p, m, s in zip(PI, M, S))

# ------------------------------------------------------------------ 1) hand example
print("=== Part 1: one CFM training triple (hand example) ===")
x0, x1, t = -1.0, 3.0, 0.25
xt = (1 - t) * x0 + t * x1
target = x1 - x0
v_pred = 2.5
print(f"x0={x0}, x1={x1}, t={t} -> x_t=(1-t)x0+t x1 = {xt}")
print(f"target velocity x1-x0 = {target}; model predicts {v_pred}; squared error = {(v_pred-target)**2}")

# ------------------------------------------------------------------ 2) exact marginal velocity
def u_marginal(x, t):
    """E[x1 - x0 | x_t = x] for x0~N(0,1), x1~mixture, x_t=(1-t)x0+t x1 (exact)."""
    x = np.asarray(x, float)
    V = (1 - t) ** 2 + t ** 2 * S ** 2                    # var of x_t | component
    logw = np.log(PI) + stats.norm.logpdf(x[..., None], t * M, np.sqrt(V))
    w = np.exp(logw - logw.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    cond = M + (t * S ** 2 - (1 - t)) / V * (x[..., None] - t * M)   # Gaussian conditioning
    return (w * cond).sum(-1)

print("\n=== Part 2: closed-form marginal velocity vs binned regression of CFM target ===")
N = 600_000
X0 = rng.standard_normal(N); X1 = sample_q(N)
tt = 0.5
Xt = (1 - tt) * X0 + tt * X1; U = X1 - X0
for xc in [-1.5, -0.5, 0.0, 0.5, 1.5]:
    sel = np.abs(Xt - xc) < 0.05
    print(f"t=0.5, x={xc:+.1f}: binned mean target = {U[sel].mean():+.3f} (n={sel.sum()}),"
          f" closed form = {float(u_marginal(np.array(xc), tt)):+.3f}")

# ------------------------------------------------------------------ 3) Theorem 2 check
print("\n=== Part 3: FM and CFM gradients coincide (fixed t=0.5, model v(x)=a+b*x) ===")
a, b = 0.3, -0.7
vx = a + b * Xt
# d/d(a,b) of E||v - target||^2 = 2 E[(v-target) * (1, x)]
g_cfm = 2 * np.array([np.mean((vx - U)), np.mean((vx - U) * Xt)])
u_m = u_marginal(Xt, tt)
g_fm = 2 * np.array([np.mean((vx - u_m)), np.mean((vx - u_m) * Xt)])
print(f"CFM gradient (a,b) = {g_cfm.round(4)}")
print(f"FM  gradient (a,b) = {g_fm.round(4)}")
l_cfm = np.mean((vx - U) ** 2); l_fm = np.mean((vx - u_m) ** 2)
print(f"CFM loss = {l_cfm:.4f}, FM loss = {l_fm:.4f}; difference = {l_cfm-l_fm:.4f} "
      f"(= E||u_cond - u||^2, constant w.r.t. a,b)")
const = np.mean((U - u_m) ** 2)
print(f"E||u(x|x1) - u(x)||^2 = {const:.4f}")

# ------------------------------------------------------------------ 4) Euler sampling
def euler(vfun, z0, n_steps):
    z = z0.copy(); dt = 1.0 / n_steps; path = [z.copy()]
    for k in range(n_steps):
        z = z + dt * vfun(z, k * dt)
        path.append(z.copy())
    return z, np.array(path)

print("\n=== Part 4: Euler sampling with the exact velocity field ===")
Z0 = rng.standard_normal(20000)
data_ref = sample_q(200000)
print("steps | W1 to data | std of samples (data std = %.3f)" % data_ref.std())
res = {}
for n in [1, 2, 4, 8, 16, 64, 400]:
    z, path = euler(u_marginal, Z0, n)
    w1 = stats.wasserstein_distance(z, data_ref)
    res[n] = (z, path)
    print(f"{n:5d} | {w1:10.4f} | {z.std():.3f}")

# ------------------------------------------------------------------ 5) reflow in 1-D
print("\n=== Part 5: reflow (1-D, exact) ===")
# Exact flow map of rectified flow in 1-D = monotone quantile map T = F1^{-1} o Phi.
grid = np.linspace(-5, 5, 1501)
Tgrid = np.array([brentq(lambda y: q_cdf(y) - stats.norm.cdf(g), -8, 8) for g in grid])
T = lambda z: np.interp(z, grid, Tgrid)
z_fine, _ = euler(u_marginal, Z0, 400)
d = np.abs(z_fine - T(Z0))
print(f"|400-step Euler endpoint - quantile map T(z0)|: median {np.median(d):.4f}, 99th pct {np.percentile(d,99):.4f}, max {d.max():.4f}")

def v2(x, t):
    """Velocity of the 2-rectified flow trained on the deterministic coupling (z0, T(z0)).
    T is monotone, so z0 -> (1-t) z0 + t T(z0) is invertible: v2 = T(z0*) - z0*."""
    xs = (1 - t) * grid + t * Tgrid
    z0s = np.interp(x, xs, grid)
    return T(z0s) - z0s

def straightness(vfun, z0, n=400):
    z = z0.copy(); dt = 1.0 / n; vs = []
    for k in range(n):
        v = vfun(z, k * dt); vs.append(v); z = z + dt * v
    vs = np.array(vs)
    return np.mean((( z - z0)[None, :] - vs) ** 2)      # integral over t of E||(Z1-Z0) - v||^2

S1 = straightness(u_marginal, Z0); S2 = straightness(v2, Z0)
print(f"straightness S: 1-rectified = {S1:.4f}, 2-rectified = {S2:.6f}  (0 = perfectly straight)")
bound = np.mean((sample_q(N) - rng.standard_normal(N)) ** 2)   # E||X1-X0||^2, independent coupling
print("steps | W1 (1-rectified) | W1 (2-rectified)")
for n in [1, 2, 4, 8]:
    za, _ = euler(u_marginal, Z0, n); zb, _ = euler(v2, Z0, n)
    print(f"{n:5d} | {stats.wasserstein_distance(za, data_ref):16.4f} | "
          f"{stats.wasserstein_distance(zb, data_ref):16.4f}")
cost1 = np.mean((T(Z0) - Z0) ** 2)
print(f"transport cost E|Z1-Z0|^2 of rectified coupling = {cost1:.3f} vs independent coupling = {bound:.3f}")

# ------------------------------------------------------------------ figure (saved to /tmp)
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
idx = np.arange(40)
for ax, (n, name) in zip(axs[:2], [(400, "1-rectified, 400 Euler steps"), (1, "1-rectified, 1 Euler step")]):
    path = res[n][1]; ts = np.linspace(0, 1, n + 1)
    for i in idx: ax.plot(ts, path[:, i], lw=0.8)
    ax.set_title(name); ax.set_xlabel("t")
axs[2].hist(data_ref[:20000], 80, density=True, alpha=.4, label="data")
axs[2].hist(res[1][0], 80, density=True, alpha=.4, label="1 step")
axs[2].hist(res[8][0], 80, density=True, alpha=.4, label="8 steps"); axs[2].legend()
plt.tight_layout(); plt.savefig("/tmp/ch58_flow_matching.png", dpi=90)
print("\nSaved figure to /tmp/ch58_flow_matching.png")
