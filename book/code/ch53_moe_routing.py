"""
Chapter 53 companion script: DeepSeekMoE routing, auxiliary-loss-free balancing, MTP loss

Follows DeepSeek-V3 (arXiv 2412.19437) section 2.1.2 and 2.2:
  s_{i,t} = sigmoid(u_t . e_i)                        (eq 15)
  top-K selection on s_{i,t} + b_i                    (eq 16)
  g_{i,t} = s_{i,t} / sum of selected s               (eq 13-14)   (b is NOT used for the gate value)
  bias update after each step: b_i -= gamma if overloaded, b_i += gamma if underloaded
  sequence-wise balance loss  alpha * sum_i f_i P_i   (eq 17-20)
  MTP loss  (lambda/D) sum_k L^k                      (eq 24-25)

1) toy router with skewed experts -> load imbalance
2) same router with the bias-update rule -> imbalance shrinks
3) hand-sized balance-loss numbers
4) tiny MTP loss with index bookkeeping
Headless; numpy only.
"""
import numpy as np

rng = np.random.default_rng(1)
sigmoid = lambda x: 1 / (1 + np.exp(-x))

# ---------------------------------------------------------------------------
N_r, K_r, d, T = 16, 4, 12, 2048          # routed experts, active per token, width, tokens per step
E = rng.normal(size=(N_r, d)) * 0.5        # expert centroids e_i
E[:, 0] += np.linspace(-1.0, 1.0, N_r)     # make some experts systematically more attractive
mean_dir = np.zeros(d); mean_dir[0] = 1.0  # tokens share a common direction -> skewed popularity


def batch():
    return rng.normal(size=(T, d)) + 1.0 * mean_dir


def route(U, b):
    s = sigmoid(U @ E.T)                                   # (T, N_r) affinities
    sel = np.argsort(-(s + b), axis=1)[:, :K_r]            # top-K on s + b
    mask = np.zeros_like(s); np.put_along_axis(mask, sel, 1.0, axis=1)
    gp = s * mask
    g = gp / gp.sum(axis=1, keepdims=True)                 # normalize among selected, bias not used
    return s, mask, g


def imbalance(load):
    """max load / mean load  (1.0 = perfectly balanced)"""
    return load.max() / load.mean()


print("=== Part 1: no balancing (b = 0) ===")
b = np.zeros(N_r)
s, mask, g = route(batch(), b)
load0 = mask.sum(0)
print("tokens per expert:", load0.astype(int).tolist())
print(f"mean = {load0.mean():.1f}, max = {load0.max():.0f}, min = {load0.min():.0f}, max/mean = {imbalance(load0):.2f}")
print("gate sums per token are 1:", np.allclose(g.sum(1), 1.0))

print("\n=== Part 2: auxiliary-loss-free bias updates ===")
gamma = 0.01
b = np.zeros(N_r)
hist = []
for step in range(301):
    U = batch()
    s, mask, g = route(U, b)
    load = mask.sum(0)
    hist.append(imbalance(load))
    if step in (0, 10, 25, 50, 100, 200, 300):
        print(f"step {step:3d}: max/mean = {hist[-1]:.3f}   min load = {load.min():.0f}  max load = {load.max():.0f}")
    b = b - gamma * (load > load.mean()) + gamma * (load < load.mean())   # the paper's rule
print("final bias range: [%.2f, %.2f]  (popular experts get negative bias)" % (b.min(), b.max()))
print(f"correlation(bias, original popularity) = {np.corrcoef(b, load0)[0,1]:.2f}")
U = batch()
_, mask_0, _ = route(U, np.zeros(N_r))
_, mask_b, g_b = route(U, b)
changed = (mask_0 != mask_b).any(1).mean()
print(f"fraction of tokens whose expert SET changed because of the bias: {changed:.2f}")
print("gates still sum to 1 per token (computed from raw s, not s+b):", np.allclose(g_b.sum(1), 1.0))
print("note: with constant gamma the imbalance keeps jittering around ~1.1 instead of reaching exactly 1.0.")

print("\n=== Part 3: sequence-wise balance loss, hand-sized ===")
# 4 experts, K=2, one sequence of T=3 tokens
Nr, K, Tt, alpha = 4, 2, 3, 0.0001
S = np.array([[0.9, 0.8, 0.1, 0.2],
              [0.7, 0.9, 0.2, 0.1],
              [0.8, 0.6, 0.3, 0.2]])
sel = np.argsort(-S, axis=1)[:, :K]
ind = np.zeros_like(S); np.put_along_axis(ind, sel, 1.0, axis=1)
f = Nr / (K * Tt) * ind.sum(0)
Sp = S / S.sum(1, keepdims=True)
P = Sp.mean(0)
print("f_i =", np.round(f, 4).tolist())
print("P_i =", np.round(P, 4).tolist())
print(f"sum_i f_i P_i = {np.sum(f*P):.4f}   (a perfectly balanced sequence gives sum f_i P_i = 1.0000)")
print(f"L_Bal (alpha={alpha}) = {alpha*np.sum(f*P):.6f}")
unif = np.full((Tt, Nr), 0.25); ind_u = np.array([[1,1,0,0],[0,0,1,1],[1,0,0,1]], float)
fu = Nr/(K*Tt)*ind_u.sum(0); Pu = (unif/unif.sum(1, keepdims=True)).mean(0)
print(f"balanced example: f = {fu.round(3).tolist()}, P = {Pu.round(3).tolist()}, sum f P = {np.sum(fu*Pu):.4f}")

print("\n=== Part 4: multi-token prediction loss bookkeeping ===")
V, Tm, D, lam = 5, 6, 1, 0.3
toks = rng.integers(0, V, size=Tm + 1)             # t_1..t_{T+1}   (index 0 = t_1)
print("tokens t_1..t_{T+1} =", toks.tolist())
def ce_depth(k):
    """L^k = -(1/T) sum_{i=2+k}^{T+1} log P_i^k[t_i]  with a random softmax head, for illustration"""
    P = np.exp(rng.normal(size=(Tm + 1, V))); P /= P.sum(1, keepdims=True)
    terms = [-np.log(P[i - 1, toks[i - 1]]) for i in range(2 + k, Tm + 2)]
    return sum(terms) / Tm, len(terms)
total = 0
for k in range(1, D + 1):
    Lk, n = ce_depth(k)
    print(f"depth k={k}: {n} loss terms (positions {2+k}..{Tm+1}), divided by T={Tm}: L^{k} = {Lk:.4f}")
    total += Lk
print(f"L_MTP = (lambda/D) sum_k L^k = ({lam}/{D}) * {total:.4f} = {lam/D*total:.4f}")
print("note: positions i=1..T hold the main-model targets t_{i+1}; MTP depth k targets t_{i+1+k}.")
