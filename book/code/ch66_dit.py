"""
Chapter 66 companion script: Diffusion Transformers (DiT), arXiv 2212.09748

Numpy only, headless, runs in well under a second. Prints every number quoted in the chapter.

Parts
  1) Patchify / unpatchify round trip and token-count formula T = (I/p)^2 (paper numbers).
  2) Gflops: our own multiply-add count versus the numbers the paper reports (Table 1, text).
  3) Parameter count of a DiT-XL/2 built from the paper's description (our count, not from the paper).
  4) Timestep embedding, adaLN modulation (shift, scale, gate) on a toy block.
  5) adaLN-Zero: the whole block is the identity at initialisation, yet gradients still flow.
  6) Final layer: p*p*2C numbers per token, rearranged into noise + covariance maps.
  7) Small facts: noise schedule, guidance-scale rule, sampling compute comparison.
"""
import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1) patchify
def patchify(z, p):
    """z: (I, I, C) -> tokens (T, p*p*C), T=(I/p)^2, row-major over patches."""
    I, _, C = z.shape
    g = I // p
    x = z.reshape(g, p, g, p, C).transpose(0, 2, 1, 3, 4)     # (g, g, p, p, C)
    return x.reshape(g * g, p * p * C)

def unpatchify(tok, p, I, C):
    g = I // p
    x = tok.reshape(g, g, p, p, C).transpose(0, 2, 1, 3, 4)   # (g, p, g, p, C)
    return x.reshape(I, I, C)

print("=== Part 1: patchify ===")
z = rng.standard_normal((8, 8, 4))
tok = patchify(z, 2)
print("toy latent 8x8x4, p=2 -> tokens", tok.shape, "(T=16, p*p*C=16)")
print("round trip exact:", np.array_equal(unpatchify(tok, 2, 8, 4), z))
# which numbers land in token 0?  the 2x2 corner of every channel
print("token 0 equals the top-left 2x2x4 corner:", np.array_equal(tok[0], z[:2, :2, :].reshape(-1)))
for I, p in [(32, 2), (32, 4), (32, 8), (64, 2)]:
    print("I=%d p=%d -> T=(I/p)^2 = %d tokens" % (I, p, (I // p) ** 2))
print("256x256x3 image -> VAE (downsample 8) -> latent", 256 // 8, "x", 256 // 8, "x 4;",
      "numbers in pixels:", 256 * 256 * 3, "numbers in latent:", 32 * 32 * 4,
      "ratio:", 256 * 256 * 3 / (32 * 32 * 4))
print("halving p quadruples T: T(p=4)/T(p=8) =", 64 // 16, "; T(p=2)/T(p=4) =", 256 // 64)

# ---------------------------------------------------------------- 2) Gflops
print("\n=== Part 2: Gflops (our multiply-add count vs paper) ===")
CFG = {"S": (12, 384, 6), "B": (12, 768, 12), "L": (24, 1024, 16), "XL": (28, 1152, 16)}
PAPER = {("S", 4): 1.4, ("B", 4): 5.6, ("L", 4): 19.7, ("XL", 4): 29.1, ("XL", 2): 118.6}

def macs(name, p, I=32, C=4):
    N, d, _ = CFG[name]
    T = (I // p) ** 2
    per_block_tokens = T * 12 * d * d + 2 * T * T * d      # qkv+proj (4d^2) + mlp (8d^2); QK^T and PV
    per_block_cond = 6 * d * d                              # adaLN-Zero MLP, once per image
    embed = T * p * p * C * d                               # patchify linear
    final = T * d * p * p * 2 * C + 2 * d * d               # final linear + its 2-vector adaLN
    time_mlp = 256 * d + d * d
    return N * (per_block_tokens + per_block_cond) + embed + final + time_mlp

for (n, p), g in PAPER.items():
    m = macs(n, p) / 1e9
    print("DiT-%s/%d: paper %.1f Gflops, our multiply-adds %.2f G (ratio %.3f)" % (n, p, g, m, m / g))
print("\nflops ratio XL/2 over XL/4: paper %.2f, ours %.2f (T ratio is 4)" % (118.6 / 29.1, macs('XL', 2) / macs('XL', 4)))
print("cross-attention overhead (137.6 vs 118.6):  %.1f%%" % (100 * (137.6 / 118.6 - 1)))
print("in-context overhead      (119.4 vs 118.6):  %.2f%%" % (100 * (119.4 / 118.6 - 1)))
print("512x512: latent 64x64x4, p=2 -> T=%d tokens; paper 524.6 Gflops, ours %.1f" % ((64 // 2) ** 2, macs('XL', 2, I=64) / 1e9))
print("ADM at 512: 1983 Gflops, ADM-U 2813 vs XL/2 524.6 -> ratios %.2f, %.2f" % (1983 / 524.6, 2813 / 524.6))
print("256: ADM 1120 / DiT-XL/2 118.6 = %.2f ; LDM-4 103.6" % (1120 / 118.6))
# sampling compute (paper section 5.2)
print("sampling: XL/2 x 128 steps = %.1f Tflops (118.6 Gflops x 128); L/2 x 1000 steps = 80.7 Tflops (paper) -> L/2 costs %.2fx more" % (118.6 * 128 / 1000, 80.7 / 15.2))
print("  implied L/2 forward cost = 80.7 Tflops / 1000 steps = %.1f Gflops" % 80.7)
# training compute by the paper's rule: Gflops * batch * steps * 3
tc = 118.6e9 * 256 * 7e6 * 3
print("training compute rule for XL/2: 118.6e9*256*7e6*3 = %.3e flops (paper's rule; Gflops as paper counts)" % tc)
print("  = %.1f x 10^11 Gflops in the paper's units (our arithmetic with their rule)" % (tc / 1e9 / 1e11))

# ---------------------------------------------------------------- 3) parameters
print("\n=== Part 3: parameter count of DiT-XL/2 (our count from the description, not a paper number) ===")
def params(name, p, C=4, classes=1000):
    N, d, _ = CFG[name]
    attn = 3 * d * d + 3 * d + d * d + d
    mlp = d * 4 * d + 4 * d + 4 * d * d + d
    ada = d * 6 * d + 6 * d
    block = attn + mlp + ada
    patch = p * p * C * d + d
    tmlp = 256 * d + d + d * d + d
    lab = (classes + 1) * d
    final = d * 2 * d + 2 * d + d * p * p * 2 * C + p * p * 2 * C
    return block, N * block + patch + tmlp + lab + final
blk, tot = params("XL", 2)
print("one block: attention %d + MLP %d + adaLN %d = %d (about 18 d^2 = %d)" % (
    4 * 1152 * 1152 + 4 * 1152, 8 * 1152 * 1152 + 5 * 1152, 6 * 1152 * 1152 + 6 * 1152, blk, 18 * 1152 ** 2))
print("DiT-XL: 28 blocks -> %.1f M in blocks; whole model about %.1f M" % (28 * blk / 1e6, tot / 1e6))
print("p=2 vs p=8 parameter difference (XL): %d params (only patch embed and final layer change)" % (params('XL', 2)[1] - params('XL', 8)[1]))
print("adaLN share of the block parameters: %.1f%%" % (100 * 6 * 1152 ** 2 / blk))

# ---------------------------------------------------------------- 4) conditioning
print("\n=== Part 4: timestep embedding and adaLN modulation ===")
def timestep_embedding(t, dim=8, max_period=10000):
    half = dim // 2
    freqs = np.exp(-np.log(max_period) * np.arange(half) / half)
    a = t * freqs
    return np.concatenate([np.cos(a), np.sin(a)])
print("sinusoidal embedding of t=10, dim 8 (toy; paper uses 256):", np.round(timestep_embedding(10), 4))

def silu(x): return x / (1 + np.exp(-x))
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def layernorm(x, eps=1e-6): return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)
def modulate(x, shift, scale): return x * (1 + scale) + shift   # the released code's convention

x = np.array([[1.0, 2.0, 3.0, 6.0]])
shift = np.array([0.5, 0.5, 0.5, 0.5]); scale = np.array([1.0, 0.0, -0.5, 0.0])
print("toy token x:", x[0], " layernorm:", np.round(layernorm(x)[0], 4))
print("modulate(LN(x), shift=0.5, scale=[1,0,-.5,0]):", np.round(modulate(layernorm(x), shift, scale)[0], 4))
print("with scale=0 and shift=0 modulate is plain LayerNorm:", np.allclose(modulate(layernorm(x), 0, 0), layernorm(x)))

# ---------------------------------------------------------------- 5) adaLN-Zero block
class DiTBlock:
    def __init__(self, d, heads, zero_init=True, rng=rng):
        self.d, self.h = d, heads
        s = 0.2
        self.Wqkv = rng.standard_normal((d, 3 * d)) * s
        self.Wo = rng.standard_normal((d, d)) * s
        self.W1 = rng.standard_normal((d, 4 * d)) * s
        self.W2 = rng.standard_normal((4 * d, d)) * s
        self.Wm = (np.zeros((d, 6 * d)) if zero_init else rng.standard_normal((d, 6 * d)) * s)
        self.bm = np.zeros(6 * d)

    def attn(self, x):
        T, d = x.shape; h = self.h; dh = d // h
        q, k, v = np.split(x @ self.Wqkv, 3, axis=-1)
        q, k, v = [a.reshape(T, h, dh).transpose(1, 0, 2) for a in (q, k, v)]
        s = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        return (s @ v).transpose(1, 0, 2).reshape(T, d) @ self.Wo

    def mlp(self, x): return gelu(x @ self.W1) @ self.W2

    def __call__(self, x, c):
        m = silu(c) @ self.Wm + self.bm                     # (6d,)
        sh1, sc1, g1, sh2, sc2, g2 = np.split(m, 6)
        x = x + g1 * self.attn(modulate(layernorm(x), sh1, sc1))
        x = x + g2 * self.mlp(modulate(layernorm(x), sh2, sc2))
        return x

print("\n=== Part 5: adaLN-Zero is the identity at initialisation ===")
d, T = 8, 5
x = rng.standard_normal((T, d)); c = rng.standard_normal(d)
blk0 = DiTBlock(d, 2, zero_init=True)
print("zero-initialised modulation MLP: max |block(x) - x| =", np.abs(blk0(x, c) - x).max())
blk1 = DiTBlock(d, 2, zero_init=False)
print("random-initialised modulation (plain adaLN style): max |block(x) - x| = %.3f" % np.abs(blk1(x, c) - x).max())

# gradients at initialisation, by central finite differences on a scalar loss
target = rng.standard_normal((T, d))
def loss(blk): return 0.5 * np.sum((blk(x, c) - target) ** 2)
def fd_grad(blk, arr, idx, eps=1e-6):
    old = arr[idx]
    arr[idx] = old + eps; lp = loss(blk)
    arr[idx] = old - eps; lm = loss(blk)
    arr[idx] = old
    return (lp - lm) / (2 * eps)
g_gate = fd_grad(blk0, blk0.Wm, (0, 2 * d))        # weight feeding the attention gate g1[0]
g_shift = fd_grad(blk0, blk0.Wm, (0, 0))           # weight feeding shift1[0]
g_wo = fd_grad(blk0, blk0.Wo, (0, 0))              # attention output projection
g_w2 = fd_grad(blk0, blk0.W2, (0, 0))              # MLP output projection
print("at init, dLoss/d(gate weight)  = %+.4f   (nonzero: the gate can start to open)" % g_gate)
print("at init, dLoss/d(shift weight) = %+.4f   (zero: gate is 0, so shift has no effect yet)" % g_shift)
print("at init, dLoss/d(Wo)           = %+.4f   (zero: the branch output is multiplied by gate 0)" % g_wo)
print("at init, dLoss/d(W2)           = %+.4f" % g_w2)
# a few SGD steps on the gate weights only: block moves away from identity
lr = 0.01
loss_before = loss(blk0)
for step in range(200):
    gW = np.zeros_like(blk0.Wm)
    for j in [2 * d + i for i in range(d)] + [5 * d + i for i in range(d)]:   # gate columns
        for i in range(d):
            gW[i, j] = fd_grad(blk0, blk0.Wm, (i, j))
    blk0.Wm -= lr * gW
print("after 200 steps on the gate weights only: max |block(x)-x| = %.4f, loss %.2f -> %.2f" % (np.abs(blk0(x, c) - x).max(), loss_before, loss(blk0)))

# the stack of N identity blocks is the identity
stack = [DiTBlock(d, 2, zero_init=True) for _ in range(28)]
h = x.copy()
for b in stack: h = b(h, c)
print("stack of 28 zero-init blocks: max |out - x| =", np.abs(h - x).max())

# ---------------------------------------------------------------- 6) final layer
print("\n=== Part 6: final layer ===")
C, p, Isz = 4, 2, 32
per_token = p * p * 2 * C
print("each token decoded to p*p*2C = %d numbers; %d tokens -> %d numbers = %dx%dx%d (noise %dx%dx%d + covariance %dx%dx%d)" % (
    per_token, (Isz // p) ** 2, (Isz // p) ** 2 * per_token, Isz, Isz, 2 * C, Isz, Isz, C, Isz, Isz, C))
dec = rng.standard_normal(((Isz // p) ** 2, per_token))
maps = unpatchify(dec.reshape(-1, p * p * 2 * C), p, Isz, 2 * C)
eps_hat, sigma_hat = maps[..., :C], maps[..., C:]
print("output split:", eps_hat.shape, sigma_hat.shape)

# ---------------------------------------------------------------- 7) small facts
print("\n=== Part 7: small facts ===")
betas = np.linspace(1e-4, 2e-2, 1000)
abar = np.cumprod(1 - betas)
for t in [1, 100, 250, 500, 1000]:
    print("t=%4d: abar=%.6f  signal weight sqrt(abar)=%.4f  noise weight sqrt(1-abar)=%.4f" % (
        t, abar[t - 1], np.sqrt(abar[t - 1]), np.sqrt(1 - abar[t - 1])))
x0 = np.array([1.0, -1.0]); eps = np.array([0.5, 0.5]); t = 500
xt = np.sqrt(abar[t - 1]) * x0 + np.sqrt(1 - abar[t - 1]) * eps
print("toy x0=(1,-1), eps=(.5,.5), t=500 -> x_t =", np.round(xt, 4))
print("L_simple for a prediction eps_hat=(0.3,0.9):", np.sum((np.array([0.3, 0.9]) - eps) ** 2))
e_u, e_c = np.array([0.2, 0.1]), np.array([0.6, -0.3])
for s in [1.0, 1.5, 4.0]:
    print("classifier-free guidance s=%.1f: eps_u + s*(eps_c - eps_u) =" % s, np.round(e_u + s * (e_c - e_u), 3))
print("paper's channel rule: 3-channel scale 1+x ~ 4-channel scale 1+3x/4; x=0.5 -> %.3f" % (1 + 0.75 * 0.5))
print("lr 1e-4, batch 256, EMA decay 0.9999 -> EMA averages about %d recent steps" % round(1 / (1 - 0.9999)))
print("XL/2 trains at 5.7 it/s: 7M steps = %.1f days (our arithmetic, TPU v3-256 as stated)" % (7e6 / 5.7 / 86400))
