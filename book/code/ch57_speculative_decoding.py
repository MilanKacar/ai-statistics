"""
Chapter 57 companion script: Speculative decoding (arXiv 2211.17192, 2302.01318)

Notation follows Leviathan et al.: p = TARGET distribution, q = DRAFT distribution.
(Chen et al. use the opposite letters: q = target, p = draft.)

1) Exact algebra on a 3-token vocabulary: acceptance, residual, output = p
2) Monte Carlo of the single-token rule: output frequencies match p
3) Full Algorithm 1 (gamma drafts, one parallel target pass) with context-dependent
   (Markov) models: joint frequencies of the first two tokens match the target
4) Expected tokens per step (1 - a^(g+1)) / (1 - a) and speedup formula, checked by simulation
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(57)

def sample(dist):
    return rng.choice(len(dist), p=dist)

def residual(p, q):
    r = np.maximum(0.0, p - q)
    return r / r.sum()

# ---------------------------------------------------------------- 1) algebra
print("=== Part 1: exact algebra, vocabulary {A, B, C} ===")
p = np.array([0.6, 0.3, 0.1])     # target
q = np.array([0.2, 0.5, 0.3])     # draft
accept_prob = np.minimum(1.0, p / q)
print("p (target)          :", p)
print("q (draft)           :", q)
print("accept prob min(1,p/q):", np.round(accept_prob, 4))
acc_mass = q * accept_prob                       # P(draft = x and accepted) = min(p, q)
alpha = acc_mass.sum()
print("q*min(1,p/q) = min(p,q):", acc_mass, " -> alpha = sum = %.4f" % alpha)
res = residual(p, q)
print("max(0,p-q)          :", np.maximum(0, p - q), " (sum = %.4f = 1 - alpha)" % np.maximum(0, p - q).sum())
print("residual norm(max(0,p-q)):", res)
out = acc_mass + (1 - alpha) * res
print("P(output=x) = min(p,q) + (1-alpha)*residual:", np.round(out, 10))
print("equals p exactly:", np.allclose(out, p))
print()

# ---------------------------------------------------------------- 2) MC single
print("=== Part 2: Monte Carlo, single-token rule ===")
n = 200000
counts = np.zeros(3)
n_acc = 0
for _ in range(n):
    x = sample(q)
    if rng.random() < min(1.0, p[x] / q[x]):
        n_acc += 1
    else:
        x = sample(res)
    counts[x] += 1
freq = counts / n
print("empirical output freq:", np.round(freq, 4), " target p:", p)
print("max abs error = %.4f  (3 sigma ~ %.4f)" % (np.abs(freq - p).max(), 3 * np.sqrt(0.25 / n)))
print("empirical acceptance rate = %.4f vs alpha = %.4f" % (n_acc / n, alpha))
print("what if we skipped the residual and just resampled from p?  (wrong) ->",
      np.round(acc_mass + (1 - alpha) * p, 4))
print("what if we kept the draft token with no test?  output = q =", q)
print()

# ------------------------------------------------- 3) Algorithm 1, Markov models
print("=== Part 3: Algorithm 1 with context-dependent models ===")
V = 3
P = np.array([[0.6, 0.3, 0.1],    # target: p(next | previous)
              [0.1, 0.7, 0.2],
              [0.3, 0.3, 0.4]])
Q = np.array([[0.3, 0.4, 0.3],    # draft
              [0.3, 0.3, 0.4],
              [0.2, 0.2, 0.6]])
start = 0                          # prompt = a single token "0"

def spec_step(prefix_last, gamma):
    """One run of Algorithm 1. Returns list of new tokens."""
    xs, prev, qs = [], prefix_last, []
    for _ in range(gamma):
        qi = Q[prev]; qs.append(qi)
        x = sample(qi); xs.append(x); prev = x
    # "parallel" target pass: p_1..p_{gamma+1}
    contexts = [prefix_last] + xs
    ps = [P[c] for c in contexts]
    n_acc = gamma
    for i in range(gamma):
        r = rng.random()
        if r > ps[i][xs[i]] / qs[i][xs[i]]:
            n_acc = i
            break
    if n_acc < gamma:
        pp = residual(ps[n_acc], qs[n_acc])
    else:
        pp = ps[gamma]
    t = sample(pp)
    return xs[:n_acc] + [t]

gamma = 3
runs = 60000
joint = np.zeros((V, V))
for _ in range(runs):
    seq, last = [], start
    while len(seq) < 2:
        new = spec_step(last, gamma)
        seq += new
        last = seq[-1]
    joint[seq[0], seq[1]] += 1
joint /= runs
target_joint = P[start][:, None] * P
print("empirical joint of first two tokens:\n", np.round(joint, 4))
print("target joint p(x1) p(x2|x1):\n", np.round(target_joint, 4))
print("max abs error = %.4f (sampling noise ~ %.4f)" % (np.abs(joint - target_joint).max(), 3 * np.sqrt(0.25 / runs)))
print()

# ----------------------------------------------- 4) expected tokens / speedup
print("=== Part 4: expected tokens per step and speedup ===")
def exp_tokens(a, g):
    return (g + 1) if a == 1 else (1 - a ** (g + 1)) / (1 - a)
def speedup(a, g, c):
    return exp_tokens(a, g) / (g * c + 1)

def sim_tokens(p, q, g, steps=25000):
    """Context-free p,q (the paper's i.i.d. assumption): count tokens per step."""
    tot = 0
    res_ = residual(p, q)
    for _ in range(steps):
        n_acc = 0
        for _ in range(g):
            x = sample(q)
            if rng.random() <= min(1.0, p[x] / q[x]):
                n_acc += 1
            else:
                break
        tot += n_acc + 1                          # +1: residual token or bonus token
    return tot / steps

print(f"alpha = sum min(p,q) = {alpha:.4f}")
print(f"{'gamma':>6} {'formula':>9} {'simulated':>10}")
for g in [1, 2, 3, 4, 5, 8]:
    print(f"{g:>6} {exp_tokens(alpha, g):>9.4f} {sim_tokens(p, q, g):>10.4f}")
print()
print("hand check gamma=4, alpha=0.6: (1-0.6^5)/0.4 =", round((1 - 0.6**5) / 0.4, 4),
      " ; with c=0.05: speedup =", round(speedup(0.6, 4, 0.05), 4))
print("series check: 1+a+a^2+a^3+a^4 =", round(sum(0.6 ** i for i in range(5)), 4))
print()
print("speedup table, c = 0.05 (rows alpha, cols gamma)")
gs = [1, 2, 3, 4, 5, 7, 10]
print(f"{'alpha':>6}" + "".join(f"{g:>8}" for g in gs))
for a in [0.3, 0.5, 0.7, 0.8, 0.9]:
    print(f"{a:>6}" + "".join(f"{speedup(a, g, 0.05):>8.2f}" for g in gs))
print()
for a, c in [(0.8, 0.05), (0.6, 0.05), (0.5, 0.3)]:
    best = max(range(1, 40), key=lambda g: speedup(a, g, c))
    print(f"alpha={a}, c={c}: best gamma = {best}, speedup = {speedup(a, best, c):.3f}; "
          f"gamma=1 gives (1+a)/(1+c) = {(1+a)/(1+c):.3f}")
print("alpha <= c example: alpha=0.1, c=0.2 -> speedup at gamma=1 =", round(speedup(0.1, 1, 0.2), 3), "(< 1)")

# total-operations factor, Theorem 3.11
def ops_factor(a, g, chat):
    return (1 - a) * (g * chat + g + 1) / (1 - a ** (g + 1))
print("extra arithmetic (Thm 3.11), alpha=0.8, gamma=4, chat=0.05: x%.3f" % ops_factor(0.8, 4, 0.05))

print()
print("--- real-latency illustration (Chen et al. report 14.1 ms/token target, 1.8 ms/token draft) ---")
c_real = 1.8 / 14.1
print("c = 1.8/14.1 = %.4f" % c_real)
print("alpha=0.8, gamma=4: E[N]=%.4f, round cost=%.1f ms, per token=%.2f ms, speedup=%.3f" % (
    exp_tokens(0.8, 4), (1 + 4 * c_real) * 14.1, (1 + 4 * c_real) * 14.1 / exp_tokens(0.8, 4), speedup(0.8, 4, c_real)))
print("6 tokens: normal = %.1f ms, speculative = %.1f ms" % (6 * 14.1, 6 * (1 + 4 * c_real) * 14.1 / exp_tokens(0.8, 4)))
print("expected tokens per round, rows alpha, cols gamma = 1,2,4,8")
for a in [0.5, 0.7, 0.8, 0.9]:
    print("  alpha=%.1f: " % a + "  ".join("%.3f" % exp_tokens(a, g) for g in [1, 2, 4, 8]))
print("alpha=0.5, c=0.1 speedup by gamma:", [(g, round(speedup(0.5, g, 0.1), 4)) for g in range(1, 8)])
print("alpha=0.7, gamma=5, c=0.05: E[N]=%.3f speedup=%.3f" % (exp_tokens(0.7, 5), speedup(0.7, 5, 0.05)))
print("timeline picture: c=0.16, gamma=4: round = %.2f T, 2 rounds = %.2f T for 6 tokens, speedup %.3f" % (1 + 4*0.16, 2*(1+4*0.16), 6/(2*(1+4*0.16))))
print("P(N>=3) = alpha^2 = %.3f, P(N=gamma+1=3 for gamma=2) = %.3f" % (0.6**2, 0.6**2))

fig, ax = plt.subplots(figsize=(5.5, 3.8))
for g in [1, 3, 5, 10]:
    aa = np.linspace(0, 0.99, 100)
    ax.plot(aa, [exp_tokens(a, g) for a in aa], label=f"gamma={g}")
ax.set_xlabel("alpha"); ax.set_ylabel("expected tokens per step"); ax.legend()
fig.tight_layout(); fig.savefig("/tmp/ch57_spec.png", dpi=100)
print("saved /tmp/ch57_spec.png")
