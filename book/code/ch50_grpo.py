"""
Chapter 50 companion script: DeepSeekMath and GRPO (arXiv 2402.03300), toy numerics.

Prints every number quoted in the chapter:
  1) group-relative advantages (outcome supervision) for a group of G=8 outputs
  2) process-supervision advantages (sum of normalised future step rewards)
  3) the PPO-style clipped term for positive / negative advantages
  4) the k3 KL estimator  r - log r - 1  with r = pi_ref / pi_theta
  5) sanity checks: vectorised vs loop advantages; analytic gradient coefficient
     (paper Eq. 20: A + beta*(pi_ref/pi - 1)) vs finite differences of the objective
  6) a tiny 5-answer softmax "bandit" trained with GRPO (no critic) vs a baseline-free
     REINFORCE, to show what the group baseline buys you.
Headless, numpy only.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(50)

# ---------------------------------------------------------------- 1) outcome advantages
def group_adv(r):
    """A_i = (r_i - mean) / std, population std (ddof=0). Returns zeros if std == 0."""
    r = np.asarray(r, float)
    s = r.std()
    return np.zeros_like(r) if s == 0 else (r - r.mean()) / s

print("=== 1) Outcome-supervision advantages ===")
r = np.array([1, 0, 0, 1, 0, 0, 1, 0], float)       # G=8, 3 correct
a = group_adv(r)
print("rewards   :", r.tolist())
print(f"mean={r.mean():.3f} std={r.std():.4f}")
print("advantages:", np.round(a, 4).tolist())
print("sum of advantages (should be 0):", abs(round(float(a.sum()), 12)))
print("all-same group [1,1,1,1] ->", group_adv([1, 1, 1, 1]).tolist(), "(no learning signal)")
r2 = np.array([2, 0, 4, 2.0])
print("exercise group [2,0,4,2] ->", np.round(group_adv(r2), 4).tolist())

# ---------------------------------------------------------------- 2) process supervision
print("\n=== 2) Process-supervision advantages ===")
# 3 outputs, step rewards (from a process reward model), steps end at token index(j)
R = [[0.9, 0.8, 0.2], [0.7, 0.6], [0.3, 0.1, 0.1, 0.0]]
allr = np.concatenate([np.array(x) for x in R])
mu, sd = allr.mean(), allr.std()
print(f"mean(R)={mu:.4f} std(R)={sd:.4f}")
for i, steps in enumerate(R):
    norm = (np.array(steps) - mu) / sd
    # advantage of a token = sum of normalised rewards of steps ending at or after it
    # (token in step j gets sum_{k>=j} norm_k)
    adv_by_step = np.cumsum(norm[::-1])[::-1]
    print(f"output {i+1}: normalised step rewards {np.round(norm,3).tolist()} "
          f"-> advantage of tokens in step 1..K: {np.round(adv_by_step,3).tolist()}")

# ---------------------------------------------------------------- 3) clipping
print("\n=== 3) PPO-style clipped term (eps = 0.2) ===")
def clipped(ratio, A, eps=0.2):
    return min(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)
Apos, Aneg = a[0], a[1]
for ratio in (0.7, 1.0, 1.3):
    print(f"ratio={ratio}: A=+{Apos:.3f} -> {clipped(ratio, Apos):+.4f} | "
          f"A={Aneg:.3f} -> {clipped(ratio, Aneg):+.4f}")

# ---------------------------------------------------------------- 4) k3 KL estimator
print("\n=== 4) k3 KL estimator  r - log r - 1,  r = pi_ref / pi_theta ===")
def k3(p_ref, p):
    r = p_ref / p
    return r - np.log(r) - 1
for rr in (0.5, 0.8, 1.0, 1.25, 2.0):
    print(f"pi_ref/pi = {rr:4.2f} -> k3 = {rr - np.log(rr) - 1:.4f}")
# unbiasedness: sample o ~ pi, average k3 == KL(pi || pi_ref)
pi = np.array([0.5, 0.3, 0.2]); ref = np.array([0.3, 0.4, 0.3])
kl_true = float((pi * np.log(pi / ref)).sum())
o = rng.choice(3, size=400000, p=pi)
kl_mc = float(k3(ref[o], pi[o]).mean())
print(f"true KL(pi||ref) = {kl_true:.5f}; mean of k3 over 400k samples from pi = {kl_mc:.5f}")
print("k3 >= 0 for every sample:", bool((k3(ref[o], pi[o]) >= -1e-12).all()))

# ---------------------------------------------------------------- 5) sanity checks
print("\n=== 5) Sanity checks ===")
rs = rng.normal(size=(5, 16))
vec = (rs - rs.mean(1, keepdims=True)) / rs.std(1, keepdims=True)
loop = np.array([group_adv(x) for x in rs])
print("vectorised == loop advantages:", bool(np.allclose(vec, loop)))

# single-token softmax policy; J(theta) = ratio*A - beta*k3  (clip inactive at ratio ~ 1)
K = 4
theta0 = rng.normal(size=K)
ref_logits = rng.normal(size=K)
def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()
p_ref = softmax(ref_logits)
beta, A, act = 0.04, 1.3, 2
p_old = softmax(theta0)
def J(th):
    p = softmax(th)
    return p[act] / p_old[act] * A - beta * k3(p_ref[act], p[act])
fd = np.array([(J(theta0 + 1e-6 * np.eye(K)[j]) - J(theta0 - 1e-6 * np.eye(K)[j])) / 2e-6 for j in range(K)])
gc = A + beta * (p_ref[act] / p_old[act] - 1)          # paper Eq. 20 / gradient coefficient
analytic = gc * (np.eye(K)[act] - p_old)                # grad_logits log pi(a) = onehot - pi
print("finite-diff grad :", np.round(fd, 6).tolist())
print("A + beta(pi_ref/pi - 1) times grad log pi:", np.round(analytic, 6).tolist())
print("match:", bool(np.allclose(fd, analytic, atol=1e-6)))

# ---------------------------------------------------------------- 6) tiny GRPO bandit
print("\n=== 6) Toy bandit: 5 answers, answer 3 is correct ===")
K, CORRECT = 5, 3
def run(mode, steps=150, G=8, lr=0.5, seed=0):
    rg = np.random.default_rng(seed)
    th = np.zeros(K)
    hist = []
    for _ in range(steps):
        p = softmax(th)
        out = rg.choice(K, size=G, p=p)
        rew = (out == CORRECT).astype(float)
        adv = group_adv(rew) if mode == "grpo" else rew      # "reinforce" = raw reward, no baseline
        g = np.zeros(K)
        for o_, A_ in zip(out, adv):
            g += A_ * (np.eye(K)[o_] - p)
        th += lr * g / G
        hist.append(softmax(th)[CORRECT])
    return np.array(hist)
fig, ax = plt.subplots(figsize=(6, 3.5))
for mode in ("grpo", "reinforce"):
    curves = np.array([run(mode, seed=s) for s in range(20)])
    m = curves.mean(0)
    ax.plot(m, label=mode)
    first = int(np.argmax(m > 0.9)) if (m > 0.9).any() else -1
    print(f"{mode:9s}: mean P(correct) at step 10 = {m[9]:.3f}, step 50 = {m[49]:.3f}, "
          f"step 150 = {m[-1]:.3f}; first step with mean P>0.9: {first}")
ax.set_xlabel("step"); ax.set_ylabel("P(correct)"); ax.legend(); fig.tight_layout()
fig.savefig("/tmp/ch50_grpo_bandit.png", dpi=100)
print("saved /tmp/ch50_grpo_bandit.png")
