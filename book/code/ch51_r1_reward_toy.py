"""
Chapter 51 companion script: DeepSeek-R1 (arXiv 2501.12948) - a toy GRPO run with a rule-based reward.

A "response" has two independent choices, each from a softmax head:
    format head  : 0 = ignores the <think>/<answer> template, 1 = follows it
    thinking head: 0 = short, 1 = medium, 2 = long reasoning
P(correct | thinking length) = [0.30, 0.60, 0.85]   (assumed: more thinking helps; toy numbers)
Reward (paper Eq. 4 shape):  Reward_rule = Reward_acc + Reward_format   (equal weights)
Training: GRPO-style outcome advantage A_i = (r_i - mean)/std inside each group of G outputs,
          one gradient step per batch, no critic, no learned reward model, no KL (toy).
Prints: reward / format rate / mean thinking length over training, fraction of zero-signal
        groups, comparison with the no-baseline estimator, and a direct check of the 'plain' variants.
Headless, numpy only.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P_CORRECT = np.array([0.30, 0.60, 0.85])
LENGTHS = np.array([200, 800, 2000])     # pretend token counts for the three thinking modes

def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

def train(norm, steps=200, Q=16, G=16, lr=0.3, seed=0):
    rg = np.random.default_rng(seed)
    th_f, th_t = np.zeros(2), np.zeros(3)
    log = {"reward": [], "fmt": [], "len": [], "zero": []}
    for _ in range(steps):
        pf, pt = softmax(th_f), softmax(th_t)
        gf, gt = np.zeros(2), np.zeros(3)
        rsum = fsum = lsum = 0.0; zero = 0
        for _q in range(Q):                          # Q prompts, each with its own group of G samples
            f = rg.choice(2, size=G, p=pf)
            t = rg.choice(3, size=G, p=pt)
            acc = (rg.random(G) < P_CORRECT[t]).astype(float)
            r = acc + f                              # Reward_acc + Reward_format
            if norm == "group":
                s = r.std()
                A = np.zeros(G) if s == 0 else (r - r.mean()) / s
                zero += int(s == 0)
            elif norm == "mean_only":
                A = r - r.mean()
            else:                                     # raw reward, no baseline
                A = r
            for i in range(G):
                gf += A[i] * (np.eye(2)[f[i]] - pf)
                gt += A[i] * (np.eye(3)[t[i]] - pt)
            rsum += r.mean(); fsum += f.mean(); lsum += LENGTHS[t].mean()
        th_f += lr * gf / (Q * G); th_t += lr * gt / (Q * G)
        log["reward"].append(rsum / Q); log["fmt"].append(fsum / Q)
        log["len"].append(lsum / Q); log["zero"].append(zero / Q)
    return {k: np.array(v) for k, v in log.items()}, softmax(th_f), softmax(th_t)

print("=== Toy R1-Zero-style run: reward = accuracy + format ===")
print(f"optimum reward = {1 + P_CORRECT.max():.2f}; random-init reward = "
      f"{0.5 + (P_CORRECT.mean()):.3f}; init mean length = {LENGTHS.mean():.0f} tokens")
curves = {}
for norm in ("group", "mean_only", "none"):
    runs = [train(norm, seed=s) for s in range(5)]
    L = {k: np.mean([r[0][k] for r in runs], axis=0) for k in runs[0][0]}
    curves[norm] = L
    pf = np.mean([r[1] for r in runs], axis=0); pt = np.mean([r[2] for r in runs], axis=0)
    print(f"\n[{norm:9s}] step 0 / 50 / 199:")
    for k in ("reward", "fmt", "len"):
        print(f"   {k:6s}: {L[k][0]:8.3f} / {L[k][49]:8.3f} / {L[k][-1]:8.3f}")
    print(f"   final P(format)={pf[1]:.3f}; P(short,medium,long)={np.round(pt,3).tolist()}")
g = curves["group"]
print(f"\nGRPO group-normalised: fraction of groups with std=0 (zero signal): "
      f"step 0 = {g['zero'][0]:.3f}, step 50 = {g['zero'][49]:.3f}, step 199 = {g['zero'][-1]:.3f}")
print("-> as the policy saturates, more groups are all-equal and carry no gradient.")

# Advantage arithmetic for one group, accuracy + format reward
r = np.array([2, 2, 1, 1, 1, 0, 2, 1.0])
A = (r - r.mean()) / r.std()
print(f"\nExample group rewards {r.tolist()} -> mean {r.mean():.3f}, std {r.std():.4f}, "
      f"advantages {np.round(A,3).tolist()}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for k, v in curves.items():
    ax[0].plot(v["reward"], label=k); ax[1].plot(v["len"], label=k)
ax[0].set_title("mean reward"); ax[1].set_title("mean thinking length (toy tokens)")
ax[0].legend(); fig.tight_layout(); fig.savefig("/tmp/ch51_r1_toy.png", dpi=100)
print("saved /tmp/ch51_r1_toy.png")
