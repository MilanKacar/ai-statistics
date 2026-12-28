"""
Chapter 56 companion script: LoRA and QLoRA explained (arXiv 2106.09685, 2305.14314)

1) Parameter-count table for LoRA on GPT-3-sized attention matrices
2) A low-rank perturbation: best rank-r fit (SVD) and a tiny LoRA trained by
   gradient descent with B = 0 initialisation; merge check W = W0 + (alpha/r) B A
3) A toy NF4-style quantile quantizer versus uniform 4-bit, measured on
   Gaussian "weights" with block-wise absmax scaling (block size 64)
4) Double-quantization memory arithmetic

Headless: numpy/scipy/matplotlib only. Figures go to /tmp.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(56)

# ---------------------------------------------------------------- 1) counts
print("=== Part 1: LoRA parameter counts ===")
d = k = 12288          # d_model of GPT-3 175B (as quoted in the LoRA paper)
layers = 96
full_matrix = d * k
print(f"one {d}x{k} matrix: {full_matrix:,} parameters")
print(f"{'r':>4} {'per matrix':>12} {'Wq,Wv x 96 layers':>20} {'fp16 MB':>9} {'% of one matrix':>16}")
for r in [1, 2, 4, 8, 64]:
    per = r * (d + k)
    total = per * 2 * layers
    print(f"{r:>4} {per:>12,} {total:>20,} {total*2/1e6:>9.1f} {100*per/full_matrix:>15.3f}%")
print(f"rank-4 total / 175e9 = {100*(4*(d+k)*2*layers)/175e9:.4f}% of GPT-3's parameters")
print()

# ------------------------------------------------- 2) low-rank perturbation
print("=== Part 2: low-rank update ===")
n = 64
W0 = rng.normal(size=(n, n)) / np.sqrt(n)
true_r = 3
dW = (rng.normal(size=(n, true_r)) @ rng.normal(size=(true_r, n))) * 0.1
dW += 0.002 * rng.normal(size=(n, n))          # small full-rank noise
U, S, Vt = np.linalg.svd(dW)
print("top singular values of the perturbation:", np.round(S[:6], 3))
print(f"{'r':>3} {'rel. error of best rank-r fit':>32} {'params r(2n)':>14} {'full n^2':>9}")
fro = np.linalg.norm(dW)
for r in [1, 2, 3, 4, 8, 16]:
    approx = (U[:, :r] * S[:r]) @ Vt[:r]
    print(f"{r:>3} {np.linalg.norm(dW-approx)/fro:>32.4f} {r*2*n:>14} {n*n:>9}")
print()

# tiny LoRA trained by gradient descent on a regression task y = (W0+dW) x
r, alpha = 4, 8
scale = alpha / r
X = rng.normal(size=(n, 2000))
Y = (W0 + dW) @ X
B = np.zeros((n, r))
A = rng.normal(size=(r, n)) / np.sqrt(n)
print(f"LoRA r={r}, alpha={alpha}, scale alpha/r={scale}; initial dW norm = {np.linalg.norm(scale*B@A):.1f}")
lr = 0.05
N = X.shape[1]
for step in range(1501):
    pred = W0 @ X + scale * B @ (A @ X)
    E_ = pred - Y
    loss = 0.5 * np.mean(np.sum(E_**2, axis=0))
    gB = scale * (E_ @ (A @ X).T) / N
    gA = scale * (B.T @ E_ @ X.T) / N
    B -= lr * gB
    A -= lr * gA
    if step in (0, 50, 200, 1500):
        print(f"step {step:>4}: loss = {loss:.5f}")
learned = scale * B @ A
print(f"rank of learned update: {np.linalg.matrix_rank(learned, tol=1e-8)} (<= r = {r})")
print(f"relative error vs true dW: {np.linalg.norm(learned-dW)/fro:.4f}  "
      f"(best possible rank-{r} SVD error: {np.linalg.norm(dW-(U[:,:r]*S[:r])@Vt[:r])/fro:.4f})")

# merge check
x = rng.normal(size=n)
h_unmerged = W0 @ x + scale * B @ (A @ x)
W_merged = W0 + scale * B @ A
h_merged = W_merged @ x
print(f"merge check max |difference| = {np.max(np.abs(h_unmerged-h_merged)):.2e}")
W_back = W_merged - scale * B @ A
print(f"un-merge recovers W0: max |W_back - W0| = {np.max(np.abs(W_back-W0)):.2e}")
print()

# ------------------------------------------------------------------ 3) NF4
print("=== Part 3: toy NormalFloat vs uniform 4-bit ===")
PAPER_NF4 = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                      -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                      0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
                      0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                      0.7229568362236023, 1.0])   # Appendix E of the QLoRA paper

def toy_normalfloat(kbits=4, offset=0.9677):
    """Asymmetric quantile data type: 2^(k-1) negative levels, 2^(k-1)+1 positive,
    one shared zero, then normalised to [-1, 1]. 'offset' keeps the extreme
    quantiles finite (a tuning choice of this toy; see chapter text)."""
    h = 2 ** (kbits - 1)
    pos = norm.ppf(np.linspace(0.5, offset, h + 1)[1:])      # h positive levels
    neg = -norm.ppf(np.linspace(0.5, offset, h)[1:])         # h-1 negative levels
    vals = np.concatenate([neg, [0.0], pos])                 # total 2h = 16
    vals = np.sort(vals)
    return vals / np.max(np.abs(vals))

NF_TOY = toy_normalfloat()
UNIFORM = np.linspace(-1, 1, 16)

def blockwise_quant(w, levels, block=64):
    w = w.reshape(-1, block)
    absmax = np.max(np.abs(w), axis=1, keepdims=True)
    z = w / absmax
    idx = np.argmin(np.abs(z[..., None] - levels[None, None, :]), axis=-1)
    return (levels[idx] * absmax).ravel()

w = rng.normal(0, 0.02, size=64 * 4000)
print("toy NF4 levels :", np.round(NF_TOY, 3))
print("paper NF4 levels:", np.round(PAPER_NF4, 3))
print(f"max |toy - paper| level difference: {np.max(np.abs(NF_TOY-PAPER_NF4)):.3f}")
res = {}
INT4 = np.arange(-7, 8) / 7.0      # symmetric absmax int4: 15 levels incl. exact zero
for name, lv in [("uniform 16 levels", UNIFORM), ("int4 (-7..7)/7", INT4), ("toy NF4", NF_TOY), ("paper NF4", PAPER_NF4)]:
    q = blockwise_quant(w, lv)
    mse = np.mean((q - w) ** 2)
    res[name] = mse
    print(f"{name:>18}: MSE = {mse:.3e}   RMSE/sigma = {np.sqrt(mse)/w.std():.4f}")
print(f"MSE ratio uniform / paper NF4 = {res['uniform 16 levels']/res['paper NF4']:.3f}")
print(f"MSE ratio int4 / paper NF4     = {res['int4 (-7..7)/7']/res['paper NF4']:.3f}")
print(f"MSE ratio uniform / toy NF4   = {res['uniform 16 levels']/res['toy NF4']:.3f}")

# equal-count property of quantile bins (idea behind "information-theoretically optimal")
z = rng.normal(size=64 * 6000)
def occupancy_idx(w_, levels, block=64):
    w_ = w_.reshape(-1, block)
    zz = w_ / np.max(np.abs(w_), axis=1, keepdims=True)
    idx = np.argmin(np.abs(zz[..., None] - levels[None, None, :]), axis=-1)
    return np.bincount(idx.ravel(), minlength=len(levels)) / idx.size
occ_nf = occupancy_idx(z, PAPER_NF4)
occ_un = occupancy_idx(z, UNIFORM)
print("bin occupancy (fraction of weights), paper NF4:", np.round(occ_nf, 3))
print("bin occupancy (fraction of weights), uniform  :", np.round(occ_un, 3))
ent = lambda o: -np.sum(o[o>0]*np.log2(o[o>0]))
print(f"entropy of the 4-bit code (max 4.000 bits): NF4 = {ent(occ_nf):.3f}, uniform = {ent(occ_un):.3f}")
print(f"occupancy std: NF4 = {occ_nf.std():.4f}, uniform = {occ_un.std():.4f}  (ideal equal bins = 0)")
print()

# toy numbers used in the chapter text
print("--- chapter toy numbers ---")
xx = np.array([0.02, -0.5, 0.1, 0.04]); cc = 127 / np.abs(xx).max()
print("absmax int8 with outlier: c=%.0f codes=%s dequant=%s step=%.5f" % (cc, np.round(cc*xx), np.round(np.round(cc*xx)/cc, 4), 1/cc))
print("same without outlier (absmax 0.1): step=%.5f" % (1/(127/0.1)))
Wt = np.eye(2); Bt = np.array([[1.], [2.]]); At = np.array([[3., -1.]]); xt = np.array([2., 0.]); yt = np.array([4., 5.]); st = 0.5
ht = Wt @ xt + st * Bt @ (At @ xt); gt = ht - yt
print("h =", ht, " g = h - y =", gt, " dL/dB =", (st * np.outer(gt, At @ xt)).ravel(), " dL/dA =", (st * (Bt.T @ gt)[:, None] * xt[None, :]).ravel())
B0t = np.zeros((2, 1)); h0 = Wt @ xt; g0 = h0 - yt
print("B=0: h =", h0, " g =", g0, " dL/dB =", (st * np.outer(g0, At @ xt)).ravel(), " dL/dA =", st * (B0t.T @ g0))
B1t = B0t - 0.01 * st * np.outer(g0, At @ xt); h1 = Wt @ xt + st * B1t @ (At @ xt); g1 = h1 - yt
print("after one SGD step lr=0.01: B =", B1t.ravel(), " h =", h1, " g =", g1, " dL/dA =", st * (B1t.T @ g1)[:, None] * xt[None, :])
print("log-likelihood of tokens with probs .5,.25,.8:", np.log([.5, .25, .8]).sum())
print("100 tasks: full copies = %.0f GB, LoRA = %.1f GB" % (100*350, 350 + 100*0.035))
print("Adam fp32 moments (8 B/param): LoRA r=4 = %.0f MB, full 175B = %.2f TB" % (18874368*8/1e6, 175e9*8/1e12))
for N in (7e9, 65e9):
    print("N=%.0fB: 16-bit %.1f GB, NF4 no-DQ (4.5 b) %.2f GB, NF4+DQ (4.127 b) %.2f GB" % (N/1e9, N*2/1e9, N*4.5/8/1e9, N*(4+0.127)/8/1e9))
print("middle NF4 cell boundaries:", (PAPER_NF4[6]+0)/2, (0+PAPER_NF4[8])/2)
print()

# --------------------------------------------------------- 4) double quant
print("=== Part 4: double quantization arithmetic ===")
single = 32 / 64
double = 8 / 64 + 32 / (64 * 256)
print(f"single: 32/64 = {single:.3f} bits per parameter")
print(f"double: 8/64 + 32/(64*256) = {double:.4f} bits per parameter")
print(f"saving: {single-double:.3f} bits per parameter; for 65e9 params = {(single-double)*65e9/8/1e9:.2f} GB")
print(f"4-bit weights + double-quant constants = {4+double:.3f} bits/param; "
      f"7B model = {(4+double)*7e9/8/1e9:.2f} GB (weights only)")

# figure
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(S[:12], "o-")
ax[0].set_title("singular values of a perturbation")
ax[1].hlines(0, -1.1, 1.1, color="gray", lw=0.5)
ax[1].plot(UNIFORM, np.full(16, 0.1), "|", ms=20, label="uniform")
ax[1].plot(PAPER_NF4, np.full(16, -0.1), "|", ms=20, label="NF4")
ax[1].set_ylim(-0.5, 0.5); ax[1].legend(); ax[1].set_title("16 levels in [-1, 1]")
fig.tight_layout(); fig.savefig("/tmp/ch56_lora.png", dpi=100)
print("saved /tmp/ch56_lora.png")
