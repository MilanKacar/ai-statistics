"""
Chapter 42 companion script: Multi-Armed Bandits and Thompson Sampling

1) Hand-worked numbers: UCB1 indices and Thompson win probabilities for a
   3-arm Bernoulli example, plus the Hoeffding confidence radius.
2) Simulation: epsilon-greedy vs UCB1 vs Thompson sampling, cumulative regret
   averaged over many runs, compared with the Lai-Robbins log(T) lower bound.
3) LinUCB on a small synthetic contextual bandit.
Headless (Agg); figure saved to /tmp.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1) Hand-worked example
# ---------------------------------------------------------------------------
print("=== Part 1: hand-worked UCB1 and Thompson numbers ===")
t = 20
n = np.array([10, 6, 4])
wins = np.array([6, 3, 1])
mean = wins / n
bonus = np.sqrt(2 * np.log(t) / n)
ucb = mean + bonus
print(f"t={t}, ln t = {np.log(t):.4f}")
for name, a, b, c, d in zip("ABC", n, mean, bonus, ucb):
    print(f"arm {name}: n={a}, mean={b:.3f}, bonus={c:.4f}, UCB={d:.4f}")
print("UCB1 picks arm", "ABC"[int(np.argmax(ucb))])

rng0 = np.random.default_rng(0)
alpha, beta = 1 + wins, 1 + (n - wins)
print("Beta posteriors:", list(zip(alpha.tolist(), beta.tolist())))
print("posterior means:", np.round(alpha / (alpha + beta), 4))
draws = rng0.beta(alpha, beta, size=(400_000, 3))
print("P(arm is best) under posterior:", np.round(np.bincount(draws.argmax(1), minlength=3) / 400_000, 3))
# Hoeffding radius: P(|mean - mu| >= eps) <= 2 exp(-2 n eps^2); solve for eps at delta
delta = 0.05
print("Hoeffding radius at n=100, delta=0.05:", round(np.sqrt(np.log(2 / delta) / (2 * 100)), 4))

# ---------------------------------------------------------------------------
# 2) Simulation
# ---------------------------------------------------------------------------
mu = np.array([0.50, 0.45, 0.40, 0.30])
K, T, RUNS = len(mu), 3000, 60
best = mu.max()
gaps = best - mu

def run(policy, rng):
    cnt = np.zeros(K); s = np.zeros(K); regret = np.zeros(T)
    reg = 0.0
    for tt in range(T):
        if policy == "eps":
            a = rng.integers(K) if (rng.random() < 0.1 or tt < K) else int(np.argmax(s / np.maximum(cnt, 1)))
        elif policy == "ucb":
            a = tt if tt < K else int(np.argmax(s / cnt + np.sqrt(2 * np.log(tt + 1) / cnt)))
        else:
            a = int(np.argmax(rng.beta(1 + s, 1 + cnt - s)))
        r = float(rng.random() < mu[a])
        cnt[a] += 1; s[a] += r
        reg += gaps[a]; regret[tt] = reg
    return regret

rng = np.random.default_rng(42)
curves = {}
print("\n=== Part 2: cumulative regret at T=%d (mean of %d runs) ===" % (T, RUNS))
for p, label in [("eps", "epsilon-greedy (0.1)"), ("ucb", "UCB1"), ("ts", "Thompson")]:
    curves[label] = np.mean([run(p, rng) for _ in range(RUNS)], axis=0)
    print(f"{label:22s} regret = {curves[label][-1]:.1f}")
# Lai-Robbins asymptotic constant: sum_i gap_i / KL(mu_i || mu*)
def kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
lr = sum(g / kl(m, best) for g, m in zip(gaps, mu) if g > 0)
print(f"Lai-Robbins lower-bound slope: {lr:.2f} * ln T  ->  {lr*np.log(T):.1f} at T={T}")

plt.figure(figsize=(8, 5))
for label, c in curves.items():
    plt.plot(c, label=label)
plt.plot(lr * np.log(np.arange(1, T + 1)), "k--", label="Lai-Robbins ~ log T")
plt.xlabel("round"); plt.ylabel("cumulative regret"); plt.legend(); plt.tight_layout()
plt.savefig("/tmp/ch42_regret.png", dpi=80)

# ---------------------------------------------------------------------------
# 3) LinUCB
# ---------------------------------------------------------------------------
print("\n=== Part 3: LinUCB on a synthetic contextual bandit ===")
rng = np.random.default_rng(7)
d, K2, T2, alpha_ucb = 5, 6, 2000, 1.0
theta = rng.normal(size=d); theta /= np.linalg.norm(theta)
A = np.eye(d); b = np.zeros(d)
reg_lin, reg_rand = 0.0, 0.0
for tt in range(T2):
    X = rng.normal(size=(K2, d))
    Ainv = np.linalg.inv(A); th = Ainv @ b
    scores = X @ th + alpha_ucb * np.sqrt(np.einsum("ij,jk,ik->i", X, Ainv, X))
    a = int(np.argmax(scores))
    reward = X[a] @ theta + 0.1 * rng.normal()
    A += np.outer(X[a], X[a]); b += reward * X[a]
    reg_lin += (X @ theta).max() - X[a] @ theta
    reg_rand += (X @ theta).max() - (X @ theta).mean()
print(f"LinUCB regret after {T2} rounds: {reg_lin:.1f}  (uniformly random policy: {reg_rand:.1f})")
print(f"estimation error ||theta_hat - theta|| = {np.linalg.norm(np.linalg.solve(A, b) - theta):.4f}")
