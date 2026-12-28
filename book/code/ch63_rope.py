"""
Chapter 63 companion script: RoPE and long context (RoFormer, Position Interpolation, YaRN).

1) Hand example in 4 dimensions (2 rotating pairs): rotate q and k, show the dot product
   depends only on the offset n-m.
2) Numerical check of the relative-position property in d=128 (many random shifts),
   rotation matrix form R_m^T R_n = R_{n-m}, and that rotation keeps vector norms.
3) The frequency schedule theta_i = 10000^(-2i/d) and wavelengths for d=128; rotations inside L=2048.
4) Why extrapolation fails: replicate the PI paper's Fig. 2 experiment (least-squares fit of a(s)=sum h_j e^{i s theta_j}
   on [0,2048], then evaluate on [0,4096]).
5) Position Interpolation: scale positions m -> m*L/L'; angles compress; the 'interpolation bound' constant d/(32 ln c).
6) YaRN: NTK-aware base change, NTK-by-parts ramp (alpha=1, beta=32) and attention temperature 0.1 ln s + 1.
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=130)
rng = np.random.default_rng(63)


def rope(x, m, thetas):
    """Rotate consecutive pairs (x[2j], x[2j+1]) by angle m*thetas[j]."""
    x = np.asarray(x, float).reshape(-1, 2)
    c, s = np.cos(m * thetas), np.sin(m * thetas)
    out = np.stack([x[:, 0] * c - x[:, 1] * s, x[:, 0] * s + x[:, 1] * c], 1)
    return out.reshape(-1)


def freqs(d, base=10000.0):
    return base ** (-2.0 * np.arange(d // 2) / d)


print("=== 1. Hand example, d=4 ===")
th = freqs(4)
print("thetas =", th, "(theta_0=1 rad/token, theta_1=0.01 rad/token)")
q, k = np.array([1.0, 0.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0, 1.0])
for m, n in [(0, 0), (3, 1), (5, 3), (10, 8), (102, 100)]:
    print(f"  m={m:3d} n={n:3d} n-m={n-m:3d}: q_m.k_n = {rope(q, m, th) @ rope(k, n, th):.6f}")
print("  q rotated to position 3:", rope(q, 3, th))

print("\n=== 2. Relative-position property, d=128 ===")
d = 128
th = freqs(d)
q, k = rng.normal(size=d), rng.normal(size=d)
base = rope(q, 7, th) @ rope(k, 19, th)
errs = [abs(rope(q, 7 + s, th) @ rope(k, 19 + s, th) - base) for s in (1, 10, 1000, 123456)]
print(f"  score at (m,n)=(7,19): {base:.6f}; max |difference| after shifting both by 1,10,1000,123456: {max(errs):.2e}")
print(f"  ||q||={np.linalg.norm(q):.6f}, ||rope(q, 5000)||={np.linalg.norm(rope(q, 5000, th)):.6f}")


def Rmat(m, thetas):
    n = 2 * len(thetas)
    R = np.zeros((n, n))
    for j, t in enumerate(thetas):
        c, s = np.cos(m * t), np.sin(m * t)
        R[2*j:2*j+2, 2*j:2*j+2] = [[c, -s], [s, c]]
    return R

lhs = Rmat(7, th).T @ Rmat(19, th)
print(f"  max |R_7^T R_19 - R_12| = {np.abs(lhs - Rmat(12, th)).max():.2e}")
print(f"  max |R_m R_m^T - I| = {np.abs(Rmat(33, th) @ Rmat(33, th).T - np.eye(d)).max():.2e}")

print("\n=== 3. Frequency schedule, d=128, base 10000 ===")
L = 2048
print("   i      theta_i      wavelength 2pi/theta   rotations in L=2048")
for i in (0, 8, 16, 32, 48, 56, 63):
    lam = 2 * np.pi / th[i]
    print(f"  {i:3d}  {th[i]:12.6f}  {lam:16.1f}  {L/lam:12.3f}")
print(f"  pairs whose wavelength exceeds 2048 (never complete a turn in training): {(2*np.pi/th > L).sum()} of 64")
print(f"  pairs whose wavelength exceeds 4096: {(2*np.pi/th > 4096).sum()} of 64")

print("\n=== 4. Extrapolation experiment (PI paper Fig. 2 setup: d=128, L=2048, random targets) ===")
x = np.arange(L)
y = rng.standard_normal(L)
X = np.concatenate([np.sin(np.outer(x, th)), np.cos(np.outer(x, th))], 1)
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
x2 = np.arange(2 * L)
X2 = np.concatenate([np.sin(np.outer(x2, th)), np.cos(np.outer(x2, th))], 1)
y2 = X2 @ coef
print(f"  max |a(s)| on trained range [0,2048): {np.abs(y2[:L]).max():.2f}  (targets were N(0,1), max |y| = {np.abs(y).max():.2f})")
print(f"  max |a(s)| on unseen range [2048,4096): {np.abs(y2[L:]).max():.2f}")
x3 = np.arange(25, 75, 0.125)
X3 = np.concatenate([np.sin(np.outer(x3, th)), np.cos(np.outer(x3, th))], 1)
y3 = X3 @ coef
print(f"  max |a(s)| at fractional positions in [25,75): {np.abs(y3).max():.2f} (interpolation stays tame)")
print(f"  typical |a| in [0,2048): {np.abs(y2[:L]).mean():.2f} vs [2048,4096): {np.abs(y2[L:]).mean():.3g}")
print("  (the exact size of the blow-up depends on the solver and the random targets; the paper's figure shows values beyond 8000)")
eps = 1.0
coef_r = np.linalg.solve(X.T @ X + eps * np.eye(X.shape[1]), X.T @ y)
y2r = X2 @ coef_r
print(f"  with ridge regularisation (eps={eps}): max |a| in [0,2048) = {np.abs(y2r[:L]).max():.2f}, in [2048,4096) = {np.abs(y2r[L:]).max():.2f}")

print("\n=== 5. Position Interpolation ===")
Lp = 4096
print(f"  scale factor L/L' = {L}/{Lp} = {L/Lp}")
for m in (0, 1, 1000, 3000, 4095):
    print(f"  position {m:5d} -> {m*L/Lp:8.1f}; angle of fastest pair (theta_0=1): {m*1.0:8.1f} rad -> {m*L/Lp*1.0:8.1f} rad")
print(f"  neighbouring tokens (distance 1) now differ by {L/Lp} rad instead of 1 rad in the fastest pair")
c = 10000
print(f"  Theorem 2.1: |a(s)-a_linear(s)| <= d*max|h|*(s-s1)(s2-s)/(8 ln c); (s-s1)(s2-s) <= 1/4 -> d*max|h|/(32 ln c)")
print(f"  32 ln(10000) = {32*np.log(c):.2f} (paper: 294.73); at d=128 the bound is {128/(32*np.log(c)):.3f} * max|h|")
print(f"  extrapolation bound is at least 2*d*max|h| -> ratio >= 2*32*ln(c) = {2*32*np.log(c):.0f} (paper: ~600x)")

print("\n=== 6. NTK-aware, NTK-by-parts and YaRN (d=128, L=2048, s=16, alpha=1, beta=32) ===")
s = 16.0
b = 10000.0
bp = b * s ** (d / (d - 2))
print(f"  NTK-aware base b' = b * s^(d/(d-2)) = {bp:.0f}")
th_ntk = bp ** (-2.0 * np.arange(d // 2) / d)
print(f"  lowest-frequency pair: theta'/theta = {th_ntk[-1]/th[-1]:.5f} (target 1/s = {1/s:.5f}); highest: {th_ntk[0]/th[0]:.3f}")
lam = 2 * np.pi / th
r = 2048 / lam
alpha, beta = 1.0, 32.0
gamma = np.clip((r - alpha) / (beta - alpha), 0, 1)
th_new = (1 - gamma) * th / s + gamma * th
print("   i     r=L/lambda    gamma    theta_i     YaRN theta'    ratio theta'/theta")
for i in (0, 8, 16, 20, 24, 28, 32, 40, 63):
    print(f"  {i:3d}  {r[i]:11.3f}  {gamma[i]:7.3f}  {th[i]:10.6f}  {th_new[i]:12.8f}  {th_new[i]/th[i]:10.4f}")
print(f"  pairs untouched (gamma=1): {(gamma==1).sum()}, fully interpolated (gamma=0): {(gamma==0).sum()}, blended: {((gamma>0)&(gamma<1)).sum()}")
print(f"  PI would scale every pair by 1/s = {1/s}")
mscale = 0.1 * np.log(s) + 1
print(f"  YaRN sqrt(1/t) = 0.1 ln s + 1 = {mscale:.4f}; logits multiplied by 1/t = {mscale**2:.4f}; t = {1/mscale**2:.4f}")
for sc in (2, 4, 8, 16, 32):
    print(f"    s={sc:2d}: sqrt(1/t) = {0.1*np.log(sc)+1:.4f}, 1/t = {(0.1*np.log(sc)+1)**2:.4f}")
# check temperature trick: scaling q and k by sqrt(1/t) == dividing logits by t
q, k = rng.normal(size=d), rng.normal(size=d)
l1 = (mscale * rope(q, 100, th_new)) @ (mscale * rope(k, 40, th_new)) / np.sqrt(d)
l2 = (rope(q, 100, th_new) @ rope(k, 40, th_new)) / np.sqrt(d) / (1 / mscale**2)
print(f"  scaling q,k by sqrt(1/t) vs dividing logit by t: {l1:.6f} vs {l2:.6f}")
# wavelength after YaRN
print("  wavelengths (tokens) at i=0, 32, 63 before -> after YaRN:",
      [(round(float(2*np.pi/th[i]), 1), round(float(2*np.pi/th_new[i]), 1)) for i in (0, 32, 63)])

print("\n=== 7. Tiny YaRN by hand: d=8, L=512, s=4, alpha=1, beta=32 ===")
d8, L8, s8 = 8, 512, 4.0
t8 = 10000.0 ** (-2.0 * np.arange(d8 // 2) / d8)
r8 = L8 / (2 * np.pi / t8)
g8 = np.clip((r8 - 1.0) / 31.0, 0, 1)
tn = (1 - g8) * t8 / s8 + g8 * t8
print("  theta   =", t8)
print("  r=L/lam =", r8)
print("  gamma   =", g8)
print("  theta'  =", tn)
print("  ratio   =", tn / t8)
print("\n  PI by hand: L=4 -> L'=8, positions 0..7 become", np.arange(8) * 4 / 8)
print("  NTK-aware d=8, s=4: b' =", 10000 * 4 ** (8 / 6))

print("\n=== 8. Real-scale cost of a YaRN fine-tune (paper settings, my arithmetic) ===")
tok = 400 * 64 * 65536
print(f"  400 steps x batch 64 x 65,536 tokens = {tok:,} tokens = {tok/2e12:.4%} of Llama 2's 2.0T pretraining tokens")
