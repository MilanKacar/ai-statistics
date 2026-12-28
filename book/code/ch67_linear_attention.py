"""
Chapter 67 companion script: Linear attention, RWKV and Gated DeltaNet
Papers: arXiv 2006.16236 (Transformers are RNNs), 2305.13048 (RWKV), 2412.06464 (Gated Delta Networks)

Numpy only, headless, runs in a few seconds. Prints every number quoted in the chapter.

Parts
  1) Causal linear attention: parallel (quadratic) form == recurrent form S_i = S_{i-1} + phi(k_i) v_i^T.
  2) Hand-sized toy (3 tokens, 2 dims) and the associativity trick (QK^T)V = Q(K^T V).
  3) Memory: KV cache versus fixed state, with real-scale configurations; break-even length.
  4) RWKV: WKV closed form (paper eq. 16) == recurrence (eq. 20-22) == numerically safe form (eq. 23-28);
     parameter and FLOP formulas checked against the paper's Table 2.
  5) Delta rule: overwrite versus accumulate; memory collisions; gating clears memory.
  6) Gated delta rule identities: delta rule is one SGD step; chunkwise WY/UT form equals the recurrence;
     decayed linear attention parallel form with cumulative decay.
"""
import numpy as np

rng = np.random.default_rng(1)
np.set_printoptions(precision=4, suppress=True)

def elu1(x):                       # phi(x) = elu(x) + 1, paper eq. 7
    return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0.0)))

# ---------------------------------------------------------------- 1) causal linear attention
def softmax_causal(Q, K, V):
    N, D = Q.shape
    S = Q @ K.T / np.sqrt(D)
    S = np.where(np.tril(np.ones((N, N))) > 0, S, -np.inf)
    S = np.exp(S - S.max(1, keepdims=True)); S /= S.sum(1, keepdims=True)
    return S @ V

def linear_parallel(Q, K, V, phi=elu1):
    """paper eq. 8-9 written as an N x N matrix with a causal mask (quadratic form)."""
    A = phi(Q) @ phi(K).T
    A = A * np.tril(np.ones_like(A))
    return (A @ V) / A.sum(1, keepdims=True)

def linear_recurrent(Q, K, V, phi=elu1):
    """paper eq. 16-20: state s (D x M) and normaliser z (D)."""
    N, D = Q.shape; M = V.shape[1]
    s = np.zeros((D, M)); z = np.zeros(D); out = np.zeros((N, M))
    for i in range(N):
        s = s + np.outer(phi(K[i]), V[i])         # eq. 18
        z = z + phi(K[i])                         # eq. 19
        out[i] = (phi(Q[i]) @ s) / (phi(Q[i]) @ z)  # eq. 20 without the f_l(.+x) wrapper
    return out

print("=== Part 1: parallel == recurrent ===")
N, D, M = 12, 6, 5
Q, K, V = rng.standard_normal((N, D)), rng.standard_normal((N, D)), rng.standard_normal((N, M))
a, b = linear_parallel(Q, K, V), linear_recurrent(Q, K, V)
print("N=%d D=%d M=%d: max |parallel - recurrent| = %.2e" % (N, D, M, np.abs(a - b).max()))
print("softmax attention differs from linear attention (they are different functions): max |diff| = %.3f" %
      np.abs(softmax_causal(Q, K, V) - a).max())

# ---------------------------------------------------------------- 2) toy by hand
print("\n=== Part 2: hand-sized toy, phi = elu+1, 3 tokens, D=2 (keys/queries), M=2 (values) ===")
Kt = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, -1.0]])
Vt = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
Qt = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
print("phi(K) =\n", elu1(Kt))
s = np.zeros((2, 2)); z = np.zeros(2)
for i in range(3):
    s = s + np.outer(elu1(Kt[i]), Vt[i]); z = z + elu1(Kt[i])
    num = elu1(Qt[i]) @ s; den = elu1(Qt[i]) @ z
    print("step %d: S =\n%s\n  z = %s  numerator = %s  denominator = %.4f  output = %s" % (i + 1, s, z, num, den, num / den))
print("matches the quadratic form:", np.allclose(linear_parallel(Qt, Kt, Vt),
      np.array([(elu1(Qt[i]) @ sum(np.outer(elu1(Kt[j]), Vt[j]) for j in range(i + 1))) /
                (elu1(Qt[i]) @ sum(elu1(Kt[j]) for j in range(i + 1))) for i in range(3)])))
# associativity (non-causal, eq. 6)
Qn, Kn, Vn = rng.standard_normal((50, 8)), rng.standard_normal((50, 8)), rng.standard_normal((50, 8))
left = (elu1(Qn) @ elu1(Kn).T) @ Vn
right = elu1(Qn) @ (elu1(Kn).T @ Vn)
print("(phi(Q) phi(K)^T) V == phi(Q) (phi(K)^T V):", np.allclose(left, right), " max diff %.1e" % np.abs(left - right).max())
for Nn, Dd in [(1024, 64), (65536, 64), (65536, 128)]:
    print("N=%6d, D=M=%3d: softmax ~ N^2 D = %.2e mult-adds, linear ~ N D^2 = %.2e, ratio N/D = %.0f" % (
        Nn, Dd, Nn ** 2 * Dd, Nn * Dd ** 2, Nn / Dd))
print("paper MNIST generation: softmax 0.45 images/s vs linear 142.8 images/s -> %.0fx (paper prints 317x)" % (142.8 / 0.45))

# ---------------------------------------------------------------- 3) memory
print("\n=== Part 3: KV cache versus fixed state (our arithmetic; configs labelled) ===")
def kv_numbers_per_token(d_model, layers): return 2 * d_model * layers
d_model, layers = 4096, 32            # RWKV-7B config from the paper's Table 2: 32 layers, dimension 4096
kv_tok = kv_numbers_per_token(d_model, layers)
print("Transformer with d=%d, L=%d (RWKV 7B dims): KV cache = 2*d*L = %d numbers per token" % (d_model, layers, kv_tok))
for T_ in [1024, 8192, 131072]:
    n = kv_tok * T_
    print("  context %6d tokens: %.2e numbers = %.2f GB in 16-bit (2 bytes each)" % (T_, n, n * 2 / 1e9))
rwkv_state = 5 * d_model * layers     # paper Appendix D: five vectors of D numbers per layer
print("RWKV state (paper: 5 D L numbers) = %d numbers = %.2f MB in 16-bit, for ANY context length" % (rwkv_state, rwkv_state * 2 / 1e6))
print("  simplified RWKV state (4 D L, no helper exponent) = %d" % (4 * d_model * layers))
print("  ratio KV cache at 8192 tokens / RWKV state = %.0f" % (kv_tok * 8192 / rwkv_state))
# matrix-state linear attention, d_h x d_h per head
heads, dh = 32, 128
state = heads * dh * dh * layers
print("Matrix-state linear attention, %d heads x %d x %d x %d layers = %d numbers = %.1f MB in 16-bit" % (
    heads, dh, dh, layers, state, state * 2 / 1e6))
print("  KV cache of softmax attention with the same heads: %d numbers per token" % kv_tok)
print("  break-even context: state/kv_per_token = %.0f tokens (= d_h/2 per head)" % (state / kv_tok))
print("  at 131072 tokens the cache is %.0fx the state" % (kv_tok * 131072 / state))

# ---------------------------------------------------------------- 4) RWKV
print("\n=== Part 4: RWKV WKV operator ===")
def wkv_closed(k, v, w, u):
    """paper eq. 16, one channel. k, v: (T,), w >= 0 decay, u bonus for the current token."""
    T = len(k); out = np.zeros(T)
    for t in range(T):                       # python index t is the paper's t+1
        num = sum(np.exp(-(t - 1 - i) * w + k[i]) * v[i] for i in range(t)) + np.exp(u + k[t]) * v[t]
        den = sum(np.exp(-(t - 1 - i) * w + k[i]) for i in range(t)) + np.exp(u + k[t])
        out[t] = num / den
    return out

def wkv_recurrent(k, v, w, u):
    """paper eq. 19-22."""
    a = b = 0.0; out = np.zeros(len(k))
    for t in range(len(k)):
        out[t] = (a + np.exp(u + k[t]) * v[t]) / (b + np.exp(u + k[t]))
        a = np.exp(-w) * a + np.exp(k[t]) * v[t]
        b = np.exp(-w) * b + np.exp(k[t])
    return out

def wkv_safe(k, v, w, u):
    """paper eq. 23-28 with the shared exponent p; stays finite even for huge k."""
    out = np.zeros(len(k)); a = v[0] * 0.0; b = 0.0; p = -1e30
    for t in range(len(k)):
        q = max(p, u + k[t])
        out[t] = (np.exp(p - q) * a + np.exp(u + k[t] - q) * v[t]) / (np.exp(p - q) * b + np.exp(u + k[t] - q))
        q2 = max(p - w, k[t])
        a = np.exp(p - w - q2) * a + np.exp(k[t] - q2) * v[t]
        b = np.exp(p - w - q2) * b + np.exp(k[t] - q2)
        p = q2
    return out

T_ = 8
k = rng.standard_normal(T_); v = rng.standard_normal(T_); w, u = 0.7, 0.3
c1, c2, c3 = wkv_closed(k, v, w, u), wkv_recurrent(k, v, w, u), wkv_safe(k, v, w, u)
print("closed form vs recurrence max diff %.1e ; recurrence vs safe form %.1e" % (np.abs(c1 - c2).max(), np.abs(c2 - c3).max()))
kb = k * 400.0                                  # exponents far beyond float range
with np.errstate(all="ignore"):
    naive_ok = bool(np.all(np.isfinite(wkv_recurrent(kb, v, w, u))))
print("with k scaled by 400 the naive recurrence stays finite:", naive_ok, "(overflow);",
      "safe form stays finite:", bool(np.all(np.isfinite(wkv_safe(kb, v, w, u)))))
# toy numbers: 3 steps, v = 1, 2, 4; k = 0; w=ln2 (decay factor 1/2), u=0
kk, vv, ww, uu = np.zeros(3), np.array([1.0, 2.0, 4.0]), np.log(2.0), 0.0
print("toy: k=0, v=(1,2,4), w=ln2 (old weights halve each step), u=0 -> wkv =", wkv_recurrent(kk, vv, ww, uu))
print("  step 3 by hand: (0.5*1 + 1*2 + 1*4)/(0.5 + 1 + 1) = %.4f ; a_2 = %.2f, b_2 = %.2f" % ((0.5 * 1 + 2 + 4) / 2.5, 0.5 * 1 + 2, 0.5 + 1))
print("  with u=1 (bonus on the current token, factor e): step 3 =", wkv_recurrent(kk, vv, ww, 1.0)[2])
# token shift
x_prev, x_cur, mu = np.array([2.0, 0.0]), np.array([0.0, 4.0]), np.array([0.75, 0.25])
print("token shift mu*x_t + (1-mu)*x_{t-1} =", mu * x_cur + (1 - mu) * x_prev)
# Table 2 formulas
V = 50277
print("RWKV Table 2 check: params = 2VD + 13 D^2 L + D(11L+4)")
print("  FLOP/token: the paper's TEXT says 2(2VD + 13 D^2 L), but its TABLE values match 2(VD + 13 D^2 L) (embedding counted once)")
for name, L, Dm, p_paper, f_paper in [("169M", 12, 768, 1.693e8, 2.613e8), ("430M", 24, 1024, 4.304e8, 7.573e8), ("1.5B", 24, 2048, 1.515e9, 2.823e9),
                              ("3B", 32, 2560, 2.985e9, 5.710e9), ("7B", 32, 4096, 7.393e9, 1.437e10), ("14B", 40, 5120, 1.415e10, 2.778e10)]:
    p = 2 * V * Dm + 13 * Dm ** 2 * L + Dm * (11 * L + 4)
    f_text = 2 * (2 * V * Dm + 13 * Dm ** 2 * L)
    f_tab = 2 * (V * Dm + 13 * Dm ** 2 * L)
    print("  %-5s params %.4e (paper %.3e) | FLOP/token table %.3e, 2(VD+13D2L) = %.3e, text formula 2(2VD+13D2L) = %.3e" % (name, p, p_paper, f_paper, f_tab, f_text))

# ---------------------------------------------------------------- 5) delta rule
print("\n=== Part 5: delta rule versus plain accumulation ===")
def unit(x): return x / np.linalg.norm(x)
k1 = np.array([1.0, 0.0, 0.0, 0.0]); v_old = np.array([1.0, 0.0]); v_new = np.array([0.0, 1.0])
S_lin = np.outer(v_old, k1); S_lin = S_lin + np.outer(v_new, k1)          # accumulate
print("write (k1 -> (1,0)), then again (k1 -> (0,1))")
print("  linear attention  S k1 =", S_lin @ k1, "  (a blend of both: the old value is never removed)")
S_d = np.outer(v_old, k1)
for beta in [1.0, 0.5, 0.0]:
    S2 = S_d @ (np.eye(4) - beta * np.outer(k1, k1)) + beta * np.outer(v_new, k1)
    print("  delta rule beta=%.1f S k1 =" % beta, S2 @ k1)
alpha = 0.0
S2 = alpha * (S_d @ (np.eye(4) - np.outer(k1, k1))) + np.outer(v_new, k1)
print("  gated delta alpha=0, beta=1: S =\n", S2, "\n  (wiped and rewritten; an unrelated key k2 now reads", S2 @ np.array([0, 1.0, 0, 0]), ")")
# selective: delta rule leaves other keys alone
k2 = np.array([0.0, 1.0, 0.0, 0.0]); v2 = np.array([5.0, 5.0])
S = np.outer(v_old, k1) + np.outer(v2, k2)
S = S @ (np.eye(4) - np.outer(k1, k1)) + np.outer(v_new, k1)
print("  delta rule rewriting k1 keeps k2's memory:  S k2 =", S @ k2, "  S k1 =", S @ k1)
Sg = 0.5 * (np.outer(v_old, k1) + np.outer(v2, k2))
print("  decay-only (Mamba2-style, alpha=0.5) shrinks EVERYTHING:  S k1 =", Sg @ k1, " S k2 =", Sg @ k2)

def run_memory(rule, n_pairs, dk=16, dv=16, trials=200, seed=3):
    r = np.random.default_rng(seed); err_last = []; err_rand = []
    for _ in range(trials):
        Ks = np.array([unit(r.standard_normal(dk)) for _ in range(n_pairs)]); Vs = r.standard_normal((n_pairs, dv))
        S = np.zeros((dv, dk))
        for kk_, vv_ in zip(Ks, Vs):
            if rule == "linear": S = S + np.outer(vv_, kk_)
            else: S = S @ (np.eye(dk) - np.outer(kk_, kk_)) + np.outer(vv_, kk_)      # beta = 1
        rel = lambda j: np.linalg.norm(S @ Ks[j] - Vs[j]) / np.linalg.norm(Vs[j])
        err_last.append(rel(n_pairs - 1)); err_rand.append(rel(r.integers(n_pairs)))
    return np.mean(err_last), np.mean(err_rand)
print("\nRetrieval error (relative |S k_j - v_j| / |v_j|), key dimension d_k=16, unit-norm random keys, mean of 200 runs")
print("  pairs |  linear: last   random |  delta: last    random")
for n in [4, 8, 16, 32, 64]:
    l = run_memory("linear", n); dd = run_memory("delta", n)
    print("  %5d |  %6.3f  %6.3f   |  %6.3f  %6.3f" % (n, l[0], l[1], dd[0], dd[1]))
print("  (delta rule is exact for the most recent write when |k|=1, beta=1; both degrade once pairs exceed d_k)")

# ---------------------------------------------------------------- 6) identities
print("\n=== Part 6: gated delta rule identities ===")
dk_, dv_ = 5, 4
Sx = rng.standard_normal((dv_, dk_)); kx = unit(rng.standard_normal(dk_)); vx = rng.standard_normal(dv_); be = 0.6; al = 0.9
sgd = Sx - be * np.outer(Sx @ kx - vx, kx)                    # one SGD step on 1/2 |S k - v|^2
rule = Sx @ (np.eye(dk_) - be * np.outer(kx, kx)) + be * np.outer(vx, kx)
print("delta rule == one SGD step on 0.5|S k - v|^2 with learning rate beta: max diff %.1e" % np.abs(sgd - rule).max())
v_old_ = Sx @ kx
v_new_ = be * vx + (1 - be) * v_old_
print("== erase old value, write convex mix: max diff %.1e" % np.abs(Sx - np.outer(v_old_, kx) + np.outer(v_new_, kx) - rule).max())
gated = Sx @ (al * (np.eye(dk_) - be * np.outer(kx, kx))) + be * np.outer(vx, kx)
print("gated rule S(alpha(I - beta k k^T)) + beta v k^T, alpha=1 reduces to delta rule:",
      np.allclose(Sx @ (1.0 * (np.eye(dk_) - be * np.outer(kx, kx))) + be * np.outer(vx, kx), rule))
print("  gated rule with beta=0 is pure decay alpha*S:", np.allclose(Sx @ (al * np.eye(dk_)) + 0, al * Sx))
print("  gated rule with alpha=0 forgets everything but the new write:", np.allclose(Sx @ (0 * np.eye(dk_)) + be * np.outer(vx, kx), be * np.outer(vx, kx)))

# decayed linear attention: recurrent == parallel with Gamma
Lc, dkk, dvv = 10, 4, 3
Qd, Kd, Vd = rng.standard_normal((Lc, dkk)), rng.standard_normal((Lc, dkk)), rng.standard_normal((Lc, dvv))
alph = rng.uniform(0.6, 1.0, Lc)
S = np.zeros((dvv, dkk)); rec = []
for t in range(Lc):
    S = alph[t] * S + np.outer(Vd[t], Kd[t]); rec.append(S @ Qd[t])
rec = np.array(rec)
gam = np.cumprod(alph)
Gam = np.array([[gam[i] / gam[j] if i >= j else 0.0 for j in range(Lc)] for i in range(Lc)])
par = ((Qd @ Kd.T) * Gam) @ Vd
print("Mamba2-style decayed linear attention: recurrent vs (QK^T o Gamma)V max diff %.1e" % np.abs(rec - par).max())

# chunkwise WY/UT form of the (ungated) delta rule, paper eq. 6-9
C = 6
Kc = np.array([unit(r) for r in rng.standard_normal((C, dk_))]); Vc = rng.standard_normal((C, dv_))
Qc = rng.standard_normal((C, dk_)); betas = rng.uniform(0.3, 1.0, C)
S0 = rng.standard_normal((dv_, dk_))
S = S0.copy(); outs = []
for t in range(C):
    S = S @ (np.eye(dk_) - betas[t] * np.outer(Kc[t], Kc[t])) + betas[t] * np.outer(Vc[t], Kc[t])
    outs.append(S @ Qc[t])
outs = np.array(outs)
A = np.tril(np.diag(betas) @ (Kc @ Kc.T), -1)                    # strictLower(diag(beta) K K^T)
T_mat = np.linalg.inv(np.eye(C) + A) @ np.diag(betas)
W, U = T_mat @ Kc, T_mat @ Vc
S_next = S0 + (U - W @ S0.T).T @ Kc
O = Qc @ S0.T + (np.tril(Qc @ Kc.T)) @ (U - W @ S0.T)
print("chunkwise delta rule (UT transform): state diff %.1e, outputs diff %.1e (chunk of %d tokens in a few matmuls)" % (
    np.abs(S_next - S).max(), np.abs(O - outs).max(), C))

# state sizes
print("\nstate size of one head with d_k=d_v=128: %d numbers (same for Mamba2-style, DeltaNet, Gated DeltaNet)" % (128 * 128))
print("delta-rule cost per token: S k (d_v*d_k) + rank-1 update (d_v*d_k) + read (d_v*d_k) = %d mult-adds, independent of context" % (3 * 128 * 128))
print("paper S-NIAH-1 at 8K: DeltaNet 98.8, Mamba2 30.4, Gated DeltaNet 91.8 (reported by the authors)")
