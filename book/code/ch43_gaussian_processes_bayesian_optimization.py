"""
Chapter 43 companion script: Gaussian Processes and Bayesian Optimization

1) 3-point GP regression by hand-formula (RBF kernel): posterior mean/variance
   at x*=0.5, log marginal likelihood, checked against sklearn.
2) Kernel comparison (RBF vs Matern 5/2 vs Matern 3/2) and marginal-likelihood
   selection of the length-scale.
3) Bayesian optimization of a 1-D black-box with Expected Improvement vs
   random search.
Headless (Agg); figure saved to /tmp.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern

def rbf(a, b, ell=1.0, sf2=1.0):
    d = a[:, None] - b[None, :]
    return sf2 * np.exp(-0.5 * d**2 / ell**2)

def matern(a, b, ell=1.0, nu=2.5):
    r = np.abs(a[:, None] - b[None, :]) / ell
    if nu == 1.5:
        return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    return (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)

# ---------------------------------------------------------------------------
# 1) Hand-worked 3-point example
# ---------------------------------------------------------------------------
print("=== Part 1: 3-point GP regression ===")
X = np.array([-1.0, 0.0, 1.0]); y = np.array([0.0, 1.0, 0.5]); xs = np.array([0.5])
sn2 = 0.1
K = rbf(X, X); Ks = rbf(X, xs); kss = rbf(xs, xs)
print("K (noise-free):\n", np.round(K, 4))
Ky = K + sn2 * np.eye(3)
print("K + 0.1 I:\n", np.round(Ky, 4))
alpha = np.linalg.solve(Ky, y)
print("alpha = (K+s2 I)^-1 y:", np.round(alpha, 4))
print("k* :", np.round(Ks.ravel(), 4))
mean = Ks.T @ alpha
v = np.linalg.solve(Ky, Ks)
var = kss - Ks.T @ v
print(f"posterior mean at 0.5 = {mean[0]:.4f}, variance = {var[0,0]:.4f}, sd = {np.sqrt(var[0,0]):.4f}")
print(f"95% interval for f(0.5): [{mean[0]-1.96*np.sqrt(var[0,0]):.3f}, {mean[0]+1.96*np.sqrt(var[0,0]):.3f}]")
sign, logdet = np.linalg.slogdet(Ky)
lml = -0.5 * y @ alpha - 0.5 * logdet - 1.5 * np.log(2 * np.pi)
print(f"log det = {logdet:.4f}, data-fit = {-0.5*y@alpha:.4f}, log marginal likelihood = {lml:.4f}")
gp = GaussianProcessRegressor(kernel=RBF(1.0, "fixed"), alpha=sn2, optimizer=None).fit(X[:, None], y)
m, s = gp.predict(np.array([[0.5]]), return_std=True)
print(f"sklearn check: mean={m[0]:.4f}, var={s[0]**2:.4f}, lml={gp.log_marginal_likelihood_value_:.4f}")

# ---------------------------------------------------------------------------
# 2) Kernels and length-scale selection
# ---------------------------------------------------------------------------
print("\n=== Part 2: kernels and marginal-likelihood length-scale ===")
rng = np.random.default_rng(3)
Xtr = np.sort(rng.uniform(-3, 3, 12)); ytr = np.sin(Xtr) + 0.1 * rng.normal(size=12)
Xte = np.linspace(-3, 3, 200)
def fit_rmse(kfun, ell):
    Kt = kfun(Xtr, Xtr, ell) + 0.01 * np.eye(12)
    mu = kfun(Xte, Xtr, ell) @ np.linalg.solve(Kt, ytr)
    return np.sqrt(np.mean((mu - np.sin(Xte))**2))
for nm, kf in [("RBF", rbf), ("Matern 5/2", lambda a, b, l: matern(a, b, l, 2.5)),
               ("Matern 3/2", lambda a, b, l: matern(a, b, l, 1.5))]:
    print(f"{nm:11s} RMSE vs truth (ell=1): {fit_rmse(kf, 1.0):.4f}")
best = None
for ell in [0.1, 0.3, 1.0, 3.0, 10.0]:
    Kt = rbf(Xtr, Xtr, ell) + 0.01 * np.eye(12)
    _, ld = np.linalg.slogdet(Kt)
    ll = -0.5 * ytr @ np.linalg.solve(Kt, ytr) - 0.5 * ld - 6 * np.log(2 * np.pi)
    print(f"ell={ell:5.1f}  log marginal likelihood = {ll:8.3f}")
    if best is None or ll > best[1]:
        best = (ell, ll)
print("best length-scale on grid:", best[0])

# ---------------------------------------------------------------------------
# 3) Bayesian optimization with Expected Improvement
# ---------------------------------------------------------------------------
print("\n=== Part 3: Bayesian optimization (EI) vs random search ===")
def f(x):  # black box to MAXIMIZE,
    return np.sin(3 * x) + 0.5 * np.cos(7 * x) - 0.3 * (x - 0.5)**2
grid = np.linspace(0, 2, 400)
fmax = f(grid).max()
def bo(seed, n_init=3, n_iter=12):
    r = np.random.default_rng(seed)
    xs_ = list(r.uniform(0, 2, n_init)); ys_ = [f(x) for x in xs_]
    for _ in range(n_iter):
        gp = GaussianProcessRegressor(Matern(0.3, (0.05, 2), nu=2.5), alpha=1e-6, normalize_y=True,
                                      n_restarts_optimizer=1, random_state=0).fit(np.array(xs_)[:, None], ys_)
        mu, sd = gp.predict(grid[:, None], return_std=True)
        z = (mu - max(ys_)) / np.maximum(sd, 1e-9)
        ei = (mu - max(ys_)) * norm.cdf(z) + sd * norm.pdf(z)
        xn = grid[int(np.argmax(ei))]
        xs_.append(xn); ys_.append(f(xn))
    return fmax - max(ys_)
def rand_search(seed, n=15):
    r = np.random.default_rng(seed)
    return fmax - max(f(r.uniform(0, 2, n)))
import warnings; warnings.filterwarnings("ignore")
bo_gap = [bo(s) for s in range(8)]
rs_gap = [rand_search(s) for s in range(8)]
print(f"true max = {fmax:.4f}")
print(f"mean simple regret after 15 evals: BO-EI = {np.mean(bo_gap):.4f}, random = {np.mean(rs_gap):.4f}")

plt.figure(figsize=(7, 4))
plt.plot(grid, f(grid)); plt.title("Black-box objective"); plt.tight_layout()
plt.savefig("/tmp/ch43_objective.png", dpi=80)
