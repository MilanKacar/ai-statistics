"""
Chapter 46 companion script: Stochastic Processes for Quants

1) Poisson process: pmf by hand, thinning and merging checked by simulation.
2) Random walk -> Brownian motion: variance t, quadratic variation, scaling.
3) Geometric Brownian motion: mean, median, tail probability vs. Monte Carlo.
4) Gambler's ruin and optional stopping: exact formulas vs. simulation.
5) Binomial tree pricing and its Black-Scholes limit.
Headless (Agg backend); one figure saved to /tmp.
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(seed=46)

# ---------------------------------------------------------------------------
# 1) Poisson process
# ---------------------------------------------------------------------------
lam, t = 3.0, 1.0
p5 = math.exp(-lam * t) * (lam * t) ** 5 / math.factorial(5)
print("=== Part 1: Poisson process ===")
print(f"P(N(1)=5) with rate 3: {p5:.4f} (scipy {stats.poisson.pmf(5, 3):.4f})")

n_sim = 200_000
counts = rng.poisson(lam * t, n_sim)
kept = rng.binomial(counts, 1 / 3)          # thinning: keep each arrival w.p. 1/3
print(f"Thinning: mean kept = {kept.mean():.3f} (theory 1.000), var kept = {kept.var():.3f} (theory 1.000)")
rejected = counts - kept
print(f"Corr(kept, rejected) = {np.corrcoef(kept, rejected)[0, 1]:.3f} (theory 0: independent streams)")

# Merging: rates 2 and 3 -> first arrival from stream 1 w.p. 2/5
t1 = rng.exponential(1 / 2.0, n_sim)
t2 = rng.exponential(1 / 3.0, n_sim)
print(f"Merging: P(stream 1 first) = {(t1 < t2).mean():.3f} (theory 0.400); "
      f"mean time to first merged arrival = {np.minimum(t1, t2).mean():.3f} (theory 0.200)")
print()

# ---------------------------------------------------------------------------
# 2) Random walk -> Brownian motion
# ---------------------------------------------------------------------------
print("=== Part 2: random walk to Brownian motion ===")
T, n_steps, n_paths = 1.0, 1000, 20_000
dt = T / n_steps
steps = rng.choice([-1.0, 1.0], size=(n_paths, n_steps)) * math.sqrt(dt)
W = np.cumsum(steps, axis=1)
print(f"Var(W_1) = {W[:, -1].var():.4f} (theory 1.0000); Var(W_0.25) = {W[:, 249].var():.4f} (theory 0.2500)")
qv = (steps ** 2).sum(axis=1)
print(f"Quadratic variation sum (dW)^2 = {qv.mean():.4f} with std {qv.std():.4f} (exactly 1 for +-sqrt(dt) steps)")
tv = np.abs(steps).sum(axis=1)
print(f"Total variation sum |dW| = {tv.mean():.2f} (= sqrt(n) = {math.sqrt(n_steps):.2f}, diverges as n grows)")
print(f"P(W_1 > 1) = {(W[:, -1] > 1).mean():.4f} (theory {1 - stats.norm.cdf(1):.4f})")
print(f"P(max W > 1) = {(W.max(axis=1) > 1).mean():.4f} (reflection: 2*P(W_1>1) = {2 * (1 - stats.norm.cdf(1)):.4f}, discrete walk a bit lower)")
print()

# ---------------------------------------------------------------------------
# 3) Geometric Brownian motion
# ---------------------------------------------------------------------------
print("=== Part 3: geometric Brownian motion ===")
S0, mu, sigma, T = 100.0, 0.08, 0.20, 1.0
Z = rng.standard_normal(1_000_000)
ST = S0 * np.exp((mu - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * Z)
print(f"E[S_T]: sim {ST.mean():.3f}, theory {S0 * math.exp(mu * T):.3f}")
print(f"Median S_T: sim {np.median(ST):.3f}, theory {S0 * math.exp((mu - 0.5 * sigma ** 2) * T):.3f}")
d = (math.log(1.10) - (mu - 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
print(f"P(S_T > 110): sim {(ST > 110).mean():.4f}, theory {1 - stats.norm.cdf(d):.4f} (d = {d:.4f})")
print(f"Var(S_T): sim {ST.var():.2f}, theory {S0 ** 2 * math.exp(2 * mu * T) * (math.exp(sigma ** 2 * T) - 1):.2f}")
print()

# ---------------------------------------------------------------------------
# 4) Gambler's ruin and optional stopping
# ---------------------------------------------------------------------------
print("=== Part 4: gambler's ruin ===")
def ruin_sim(start, target, p, n=100_000):
    wins, dur = 0, 0
    for _ in range(n):
        x, k = start, 0
        while 0 < x < target:
            x += 1 if rng.random() < p else -1
            k += 1
        wins += x == target
        dur += k
    return wins / n, dur / n

w, dur = ruin_sim(3, 10, 0.5, 40_000)
print(f"Fair, start 3 target 10: P(win) sim {w:.4f} (theory 0.3000), E[duration] sim {dur:.2f} (theory {3 * 7})")
p, q = 0.48, 0.52
r = q / p
theory = (1 - r ** 3) / (1 - r ** 10)
w, dur = ruin_sim(3, 10, p, 40_000)
print(f"Unfair p=0.48: P(win) sim {w:.4f} (theory {theory:.4f})")
print()

# ---------------------------------------------------------------------------
# 5) Binomial tree and Black-Scholes limit
# ---------------------------------------------------------------------------
print("=== Part 5: binomial tree pricing ===")
S, u, dn, rf = 100.0, 1.10, 0.90, 0.05
q_rn = (1 + rf - dn) / (u - dn)
call = (q_rn * max(S * u - 100, 0) + (1 - q_rn) * max(S * dn - 100, 0)) / (1 + rf)
print(f"Risk-neutral q = {q_rn:.4f}, one-period call price = {call:.4f}")
print(f"Real-world drift is irrelevant: price does not depend on the real up-probability.")

def crr_call(S0, K, r, sig, T, n):
    dt = T / n
    u_ = math.exp(sig * math.sqrt(dt)); d_ = 1 / u_
    q_ = (math.exp(r * dt) - d_) / (u_ - d_)
    j = np.arange(n + 1)
    payoff = np.maximum(S0 * u_ ** j * d_ ** (n - j) - K, 0)
    probs = stats.binom.pmf(j, n, q_)
    return math.exp(-r * T) * (probs * payoff).sum()

def bs_call(S0, K, r, sig, T):
    d1 = (math.log(S0 / K) + (r + 0.5 * sig ** 2) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return S0 * stats.norm.cdf(d1) - K * math.exp(-r * T) * stats.norm.cdf(d2)

bs = bs_call(100, 100, 0.05, 0.2, 1.0)
for n in (1, 10, 100, 1000):
    print(f"CRR n={n:5d}: call = {crr_call(100, 100, 0.05, 0.2, 1.0, n):.4f}  (Black-Scholes {bs:.4f})")
print()

# ---------------------------------------------------------------------------
# 6) Diffusion-model link: variance-preserving forward process
# ---------------------------------------------------------------------------
print("=== Part 6: forward diffusion is a discretized Ornstein-Uhlenbeck-type SDE ===")
betas = np.linspace(1e-4, 0.02, 1000)
abar = np.cumprod(1 - betas)
x = rng.normal(5.0, 0.1, 100_000)             # a 'clean' data distribution far from N(0,1)
x_t = np.sqrt(abar[-1]) * x + np.sqrt(1 - abar[-1]) * rng.standard_normal(x.size)
print(f"abar_T = {abar[-1]:.2e}; x_T mean {x_t.mean():.3f}, std {x_t.std():.3f} (close to N(0,1))")

# Figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tgrid = np.linspace(0, 1, n_steps)
for i in range(8):
    ax[0].plot(tgrid, W[i], lw=0.8)
ax[0].set_title("Random-walk paths scaled to Brownian motion")
ax[1].hist(ST, bins=100, density=True)
ax[1].set_title("GBM terminal prices are lognormal")
plt.tight_layout()
plt.savefig("/tmp/ch46_fig.png", dpi=80)
print("Figure saved to /tmp/ch46_fig.png")
