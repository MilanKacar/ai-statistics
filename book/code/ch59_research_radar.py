"""
Chapter 59 companion script: Research Radar toy checks (numpy only, runs in about a second).

 A) Muon (arXiv 2502.16982): Newton-Schulz orthogonalization with the paper's coefficients,
    Lemma 1 (update RMS = sqrt(1/max(A,B))) and the 0.2*sqrt(max(A,B)) rescaling (eq. 4).
 B) GRPO-family fixes: Dr. GRPO (2503.20783), DAPO (2503.14476), GSPO (2507.18071).
 C) DeepSeek Sparse Attention (2512.02556): lightning indexer + top-k selection toy,
    check that top-k = L reproduces dense attention exactly.
"""
import numpy as np

rng = np.random.default_rng(59)

# ----------------------------------------------------------------------------- A) Muon
print("=== A) Muon ===")
a, b, c = 3.4445, -4.7750, 2.0315           # coefficients stated in the paper

def newton_schulz(M, steps=5):
    X = M / np.linalg.norm(M)                # X0 = M / ||M||_F
    for _ in range(steps):
        A = X @ X.T
        X = a * X + b * (A @ X) + c * (A @ A @ X)   # eq. 2
    return X

M = rng.standard_normal((6, 4))
U, S, Vt = np.linalg.svd(M, full_matrices=False)
exact = U @ Vt                               # (M M^T)^(-1/2) M = U V^T
print("singular values of M            :", S.round(3))
for N in [1, 2, 5, 10]:
    O = newton_schulz(M, N)
    sv = np.linalg.svd(O, compute_uv=False)
    print(f"N={N:2d}: singular values of O = {sv.round(3)}")
O5 = newton_schulz(M, 5)
print("max |NS(N=5) - U V^T| entrywise =", np.abs(O5 - exact).max().round(3),
      "(NS is only approximate: singular values land near, not exactly at, 1)")

for (A_, B_) in [(6, 4), (64, 16), (256, 1024)]:
    G = rng.standard_normal((A_, B_))
    u, s, vt = np.linalg.svd(G, full_matrices=False)
    O = u @ vt
    rms = np.sqrt(np.mean(O ** 2))
    print(f"shape [{A_},{B_}]: RMS(UV^T) = {rms:.4f}, sqrt(1/max) = {np.sqrt(1/max(A_,B_)):.4f}, "
          f"RMS of 0.2*sqrt(max)*UV^T = {0.2*np.sqrt(max(A_,B_))*rms:.4f}")

# ----------------------------------------------------------------------------- B) GRPO family
print("\n=== B) GRPO-family fixes ===")
R = np.array([1.0, 1.0, 0.0, 0.0]); L = np.array([10, 40, 10, 40]); G = len(R)
adv_std = (R - R.mean()) / R.std()           # population std, as in the earlier chapter
print("rewards", R, "lengths", L)
print("GRPO per-token coefficient  A_i/|o_i|        :", (adv_std / L).round(4))
print("Dr.GRPO per-token coefficient (R_i-mean)/MAX :", ((R - R.mean()) / 100).round(4), "(MAX_TOKENS=100, same for all)")
tot = L.sum()
print(f"DAPO token-level: every token weight 1/sum|o| = 1/{tot} = {1/tot:.5f}; "
      f"sequence totals |o_i|/sum|o| = {(L/tot).round(3)}")
print("GRPO sequence totals (A_i/|o_i| * |o_i|) = A_i:", adv_std.round(3))

# std (difficulty) bias: group of 8 with p correct
for k in [1, 4, 7]:
    r = np.array([1.0] * k + [0.0] * (8 - k))
    print(f"8 samples, {k} correct: std={r.std():.3f}, GRPO advantage of a correct sample = "
          f"{(1-r.mean())/r.std():.3f}, Dr.GRPO = {1-r.mean():.3f}")

eps = 0.2
for p in [0.01, 0.9]:
    print(f"Clip-Higher: pi_old={p}: upper bound with eps=0.2 -> {p*(1+eps):.4f}; with eps_high=0.28 -> {p*1.28:.4f}")

# GSPO sequence ratio
tok_ratio = np.array([1.3, 0.9, 1.1, 0.8])
seq_prod = tok_ratio.prod()
s = np.exp(np.mean(np.log(tok_ratio)))
print(f"token ratios {tok_ratio}: product (full sequence likelihood ratio) = {seq_prod:.4f}; "
      f"GSPO s = product^(1/|y|) = {s:.4f}")
# token-level clipping decisions vs sequence-level
A_pos = 1.0
clipped_tok = [bool(r > 1 + 0.2) for r in tok_ratio]
print("GRPO-style token clip (eps=0.2, A>0): clipped flags", clipped_tok, "-> clipped tokens contribute no gradient")
print("GSPO sequence clip (A>0, right range 4e-4 as used in the paper): clipped?", bool(s > 1 + 4e-4),
      "- one decision for the whole response; note GSPO ranges are orders of magnitude tighter than GRPO ranges")
# variance growth of raw sequence ratio with length
for n in [10, 100, 1000]:
    lr = rng.normal(0, 0.05, size=(20000, n)).sum(1)
    print(f"length {n:4d}: std of unnormalized seq ratio = {np.exp(lr).std():.3f}, "
          f"std of length-normalized s = {np.exp(lr / n).std():.4f}")

# ----------------------------------------------------------------------------- C) DSA toy
print("\n=== C) DeepSeek Sparse Attention (toy) ===")
Lq, d, dI, H = 12, 8, 4, 2
h = rng.standard_normal((Lq, d))
Wk = rng.standard_normal((d, d)); Wv = rng.standard_normal((d, d)); Wq = rng.standard_normal((d, d))
q, kk, v = h @ Wq, h @ Wk, h @ Wv
qI = rng.standard_normal((H, d, dI)); kI = rng.standard_normal((d, dI)); wI = rng.standard_normal((d, H))

def indexer(t):
    """I_{t,s} = sum_j w_{t,j} ReLU(q^I_{t,j} . k^I_s), s <= t   (paper eq. 1)."""
    qt = np.stack([h[t] @ qI[j] for j in range(H)])      # [H, dI]
    wt = h[t] @ wI                                       # [H]
    scores = np.maximum(qt @ (h[:t + 1] @ kI).T, 0.0)    # [H, t+1]
    return wt @ scores

def attn(t, idx):
    z = q[t] @ kk[idx].T / np.sqrt(d)
    p = np.exp(z - z.max()); p /= p.sum()
    return p @ v[idx], p

t = Lq - 1
I = indexer(t)
for k in [3, 6, Lq]:
    sel = np.sort(np.argsort(-I)[:k])
    out, _ = attn(t, sel)
    dense, pd = attn(t, np.arange(t + 1))
    print(f"top-k={k:2d}: selected {sel.tolist()}  ||sparse - dense|| = {np.linalg.norm(out - dense):.4f}")
dense, p_full = attn(t, np.arange(t + 1))
ind = np.exp(I - I.max()); ind /= ind.sum()
kl = np.sum(p_full * (np.log(p_full) - np.log(ind)))
print(f"warm-up KL( attention || softmax(indexer) ) at random init = {kl:.3f} (the training signal of eq. 3)")
Lctx, kk_ = 131072, 2048
print(f"per-query attended tokens at position L={Lctx}: dense {Lctx}, sparse {kk_}, ratio {Lctx/kk_:.0f}x "
      "(this is plain arithmetic, not a measured speedup)")
