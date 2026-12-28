"""
Chapter 54 companion script: FlashAttention - exact attention via tiling + online softmax.

1) Tiny 4-token example worked by hand in the chapter: print every rescaling step
   of the online softmax (running max m, running denominator l, running output O).
2) Naive attention (materialises the N x N matrices S and P) vs tiled attention
   (Algorithm 1 of arXiv 2205.14135, block sizes Br x Bc) -> identical to ~1e-12.
3) Backward-pass identities from Appendix B.2 (dS = P*(dP - D), D_i = do_i . o_i)
   checked against finite differences, using only stored O and L = m + log(l).
4) Count "HBM-like" element traffic for naive vs tiled to show the N^2 vs N^2 d^2 / M shape.
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=120)
rng = np.random.default_rng(54)


def naive_attention(Q, K, V):
    S = Q @ K.T                                   # N x N, written to "HBM"
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P = P / P.sum(axis=1, keepdims=True)          # N x N, written to "HBM"
    return P @ V, S, P


def flash_attention(Q, K, V, Br, Bc, verbose_row=None):
    """Algorithm 1 (forward) of the FlashAttention paper. Outer loop over K/V blocks j,
    inner loop over Q blocks i. O is kept NORMALISED after every update, as in the paper."""
    N, d = Q.shape
    O = np.zeros((N, d)); l = np.zeros(N); m = np.full(N, -np.inf)
    Tr, Tc = -(-N // Br), -(-N // Bc)
    for j in range(Tc):
        Kj, Vj = K[j*Bc:(j+1)*Bc], V[j*Bc:(j+1)*Bc]
        for i in range(Tr):
            sl = slice(i*Br, (i+1)*Br)
            Sij = Q[sl] @ Kj.T                              # on chip
            m_t = Sij.max(axis=1)                           # rowmax
            P_t = np.exp(Sij - m_t[:, None])
            l_t = P_t.sum(axis=1)                           # rowsum
            m_new = np.maximum(m[sl], m_t)
            a_old = np.exp(m[sl] - m_new)                   # rescales the old stuff
            a_blk = np.exp(m_t - m_new)                     # rescales the new block
            l_new = a_old * l[sl] + a_blk * l_t
            O[sl] = ((l[sl] * a_old)[:, None] * O[sl] + a_blk[:, None] * (P_t @ Vj)) / l_new[:, None]
            if verbose_row is not None and sl.start <= verbose_row < sl.stop:
                r = verbose_row - sl.start
                print(f"  block j={j+1}: block scores={Sij[r]}, m~={m_t[r]:.4f}, l~={l_t[r]:.6f}")
                print(f"           m_old={m[sl][r]:.4f} -> m_new={m_new[r]:.4f};  "
                      f"old factor e^(m_old-m_new)={a_old[r]:.6f}, new factor e^(m~-m_new)={a_blk[r]:.6f}")
                print(f"           l_new = {a_old[r]:.6f}*{l[sl][r]:.6f} + {a_blk[r]:.6f}*{l_t[r]:.6f} = {l_new[r]:.6f}")
                print(f"           O_row (normalised) = {O[sl][r]}")
            l[sl], m[sl] = l_new, m_new
    return O, m, l


# ---------------------------------------------------------------- 1) tiny example
print("=== Part 1: tiny 4-token example (d=2, one K/V block = 2 tokens) ===")
Q = np.array([[1., 1.], [0., 1.], [1., 0.], [2., -1.]])
K = np.array([[1., 0.], [1., 2.], [0., 0.], [1., 1.]])
V = np.array([[1., 0.], [0., 1.], [1., 1.], [2., 0.]])
O_ref, S, P = naive_attention(Q, K, V)
print("Scores of query 1 against the 4 keys: S[0] =", S[0])
print("Naive softmax weights P[0] =", P[0], " sum =", P[0].sum())
print("Naive output row 1 =", O_ref[0])
print("Tiled, processing keys in blocks of 2 (tracking query 1):")
O_t, m_fin, l_fin = flash_attention(Q, K, V, Br=4, Bc=2, verbose_row=0)
print("Final m (row 1) =", m_fin[0], " final l (row 1) =", round(l_fin[0], 6))
print("Logsumexp L = m + log l =", round(m_fin[0] + np.log(l_fin[0]), 6),
      " vs log(sum exp(S)) =", round(np.log(np.exp(S[0]).sum()), 6))
print("Max |tiled - naive| over all 4 rows =", np.abs(O_t - O_ref).max())

# Un-normalised variant (FlashAttention-2 idea): keep O~ unscaled, divide once at the end
print("\nUn-normalised bookkeeping for query 1 (divide by l only at the very end):")
s = S[0]; Ot = np.zeros(2); m = -np.inf; l = 0.0
for j in range(2):
    sb = s[2*j:2*j+2]; Vb = V[2*j:2*j+2]
    m_new = max(m, sb.max())
    scale = np.exp(m - m_new) if np.isfinite(m) else 0.0
    Ot = scale * Ot + np.exp(sb - m_new) @ Vb
    l = scale * l + np.exp(sb - m_new).sum()
    m = m_new
    print(f"  after block {j+1}: m={m:.4f}, l={l:.6f}, O~={Ot}")
print("  final O = O~ / l =", Ot / l)

# ---------------------------------------------------------------- 2) random equivalence
print("\n=== Part 2: tiled vs naive on random data ===")
for (N, d, Br, Bc) in [(8, 4, 3, 2), (64, 16, 16, 8), (257, 32, 40, 24), (500, 64, 64, 64)]:
    Qr, Kr, Vr = (rng.normal(size=(N, d)) for _ in range(3))
    On, _, _ = naive_attention(Qr, Kr, Vr)
    Of, _, _ = flash_attention(Qr, Kr, Vr, Br, Bc)
    print(f"N={N:4d} d={d:3d} Br={Br:3d} Bc={Bc:3d}  max abs diff = {np.abs(On - Of).max():.2e}")
Qr, Kr, Vr = (rng.normal(size=(64, 16)) * 30 for _ in range(3))   # huge scores: stability check
Of, _, _ = flash_attention(Qr, Kr, Vr, 16, 8)
On, _, _ = naive_attention(Qr, Kr, Vr)
print("Huge-score stress test (scores ~ 1e3): max abs diff =", f"{np.abs(On - Of).max():.2e}",
      " finite:", bool(np.isfinite(Of).all()))

# ---------------------------------------------------------------- 3) backward identities
print("\n=== Part 3: backward pass from stored O and L = m + log l (Appendix B.2) ===")
N, d = 6, 3
Qb, Kb, Vb = (rng.normal(size=(N, d)) for _ in range(3))
dO = rng.normal(size=(N, d))
O, S, P = naive_attention(Qb, Kb, Vb)
L = np.log(np.exp(S).sum(axis=1))                 # what FlashAttention stores (plus O)
P_re = np.exp(S - L[:, None])                     # recomputed, no softmax pass over stored P
print("Recomputed P from (S, L) matches stored P:", np.abs(P_re - P).max())
D = (dO * O).sum(axis=1)                          # D_i = do_i . o_i  (Eq. 4)
dV = P_re.T @ dO
dP = dO @ Vb.T
dS = P_re * (dP - D[:, None])                     # Eq. between (4) and (5)
dQ, dK = dS @ Kb, dS.T @ Qb
def loss(Q_, K_, V_):
    return (naive_attention(Q_, K_, V_)[0] * dO).sum()
def fd(arg, eps=1e-6):
    X = [Qb.copy(), Kb.copy(), Vb.copy()]
    G = np.zeros_like(X[arg])
    for idx in np.ndindex(*X[arg].shape):
        Xp = [x.copy() for x in X]; Xm = [x.copy() for x in X]
        Xp[arg][idx] += eps; Xm[arg][idx] -= eps
        G[idx] = (loss(*Xp) - loss(*Xm)) / (2 * eps)
    return G
for name, g, arg in [("dQ", dQ, 0), ("dK", dK, 1), ("dV", dV, 2)]:
    print(f"{name}: max |analytic - finite-difference| = {np.abs(g - fd(arg)).max():.2e}")

# ---------------------------------------------------------------- 4) traffic counting
print("\n=== Part 4: toy count of slow-memory element traffic (forward pass) ===")
def traffic_naive(N, d):
    # write S, read S, write P, read P, plus read Q,K,V and write O  (elements)
    return 4*N*d + 4*N*N
def traffic_flash(N, d, M):
    Bc = -(-M // (4*d)); Br = min(Bc, d)
    Tc, Tr = -(-N // Bc), -(-N // Br)
    # per outer step: load Kj,Vj; per inner step: load Qi,Oi,li,mi and write Oi,li,mi
    return Tc * (2*Bc*d + Tr * (2*Br*d + 2*Br*2 + Br*d))
for N, d, M in [(1024, 64, 100_000//2), (4096, 64, 100_000//2), (16384, 64, 100_000//2)]:
    tn, tf = traffic_naive(N, d), traffic_flash(N, d, M)
    print(f"N={N:6d} d={d} M={M}: naive ~{tn:.3e} elems, tiled ~{tf:.3e} elems, ratio={tn/tf:.1f}x"
          f"   (N^2 d^2/M = {N*N*d*d/M:.3e})")
print("(Toy counting model only - the paper's Theorem 2 is an asymptotic Theta statement; "
      "the paper's measured A100 figure for GPT-2 medium is 40.3 GB vs 4.4 GB of HBM traffic.)")

# ---------------------------------------------------------------- 5) "in numbers": real-scale arithmetic
print("\n=== Part 5: real-scale arithmetic (config values from the paper; the arithmetic is ours) ===")
MiB, GiB = 2**20, 2**30
for N in (1024, 16384, 65536):
    s = N * N * 2                                  # one N x N table in 16-bit numbers, one head, one sequence
    print(f"N={N:6d}: one N x N fp16 table = {s/MiB:10.1f} MiB  ({s/GiB:.3f} GiB)")
N, heads, batch = 1024, 16, 64                     # GPT-2 medium benchmark setting of the paper
tab = N * N * 2 * heads * batch
print(f"GPT-2 medium benchmark: S table for all {heads} heads x batch {batch} = {tab/GiB:.1f} GiB; S and P = {2*tab/GiB:.1f} GiB")
traffic = 4 * tab                                  # write S, read S, write P, read P (forward only)
for bw in (1.5e12, 2.0e12):
    print(f"  moving it (4 passes: write S, read S, write P, read P) = {traffic/GiB:.1f} GiB -> at {bw/1e12:.1f} TB/s: {traffic/bw*1e3:.1f} ms")
M, d = 50_000, 64                                   # ~100 KB of SRAM as 16-bit numbers, head dim 64
Bc = -(-M // (4 * d)); Br = min(Bc, d); Tc = -(-1024 // Bc); Tr = -(-1024 // Br)
print(f"block sizes for M={M}, d={d}: Bc=ceil(M/4d)={Bc}, Br=min(Bc,d)={Br}; N=1024 -> Tc={Tc}, Tr={Tr}")
print(f"  one S tile = {Br}x{Bc} = {Br*Bc} numbers = {Br*Bc*2/1024:.1f} KiB vs the full 1024x1024 table = {1024*1024*2/MiB:.0f} MiB")
print(f"paper table: FLOPs ratio {75.2/66.6:.3f}, HBM ratio {40.3/4.4:.2f}, runtime ratio {41.7/7.3:.2f}")
# backward toy: one query, two keys
Pr = np.array([0.25, 0.75]); Vv = np.array([[1., 0.], [0., 1.]]); do = np.array([1., 2.])
o = Pr @ Vv; dP = Vv @ do; Dd = Pr @ dP; dS = Pr * (dP - Dd)
print(f"backward toy: o={o}, dP={dP}, D=P.dP={Dd}, do.o={do@o}, dS={dS} (sums to {dS.sum()}), dv_j = P_j*do: {np.outer(Pr, do).tolist()}")
# softmax-split numbers used in text: scores [1000,1001]
x = np.array([1000., 1001.]); e = np.exp(x - x.max()); print("scores [1000,1001] stable softmax:", e / e.sum())
