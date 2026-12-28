"""
Chapter 61 companion script: the modern LLM block (Llama 3, arXiv 2407.21783)

1) RMSNorm vs LayerNorm on a 4-number example.
2) RoPE on a 2-D pair: rotation, and "scores depend only on the position gap".
3) SwiGLU on a tiny example, and why the FFN width is ~ (8/3)d-ish.
4) Toy Llama-style decoder block in numpy (RMSNorm pre-norm, GQA, RoPE, SwiGLU) with shape asserts,
   and prefill + KV-cache decode == full recompute.
5) Parameter-count calculator from the paper's Table 3 config (8B, 70B, 405B) - does it match?
6) KV-cache memory: MHA vs GQA, per token and for 8K / 128K context.
Headless; numpy only; about a second.
"""
import numpy as np

rng = np.random.default_rng(1)
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def silu(x):
    return x / (1 + np.exp(-x))


print("=" * 70)
print("1) RMSNorm vs LayerNorm")
print("=" * 70)
x = np.array([1., 2., 3., 6.])
rms = np.sqrt((x ** 2).mean() + 1e-5)
print("x =", x, " mean(x^2) =", (x ** 2).mean(), " rms =", round(float(rms), 4))
print("RMSNorm(x) (gain 1) =", x / rms, "  its mean square =", ((x / rms) ** 2).mean().round(4))
ln = (x - x.mean()) / np.sqrt(x.var() + 1e-5)
print("LayerNorm(x)        =", ln, " (mean", ln.mean().round(4), ", var", ln.var().round(4), ")")
print("RMSNorm keeps the direction of x (just rescales); LayerNorm also subtracts the mean.")
print("scale invariance: RMSNorm(10x) == RMSNorm(x):", np.allclose((10 * x) / np.sqrt(((10 * x) ** 2).mean() + 1e-12), x / np.sqrt((x ** 2).mean() + 1e-12)))

print()
print("=" * 70)
print("2) RoPE")
print("=" * 70)


def rope(x, pos, theta=10000.0):
    """x: (..., T, dim) or (T, dim); pos: (T,). Rotates consecutive pairs (x0,x1),(x2,x3)... by pos*theta^(-2i/dim)."""
    dim = x.shape[-1]
    inv = theta ** (-np.arange(0, dim, 2) / dim)           # (dim/2,)
    ang = pos[:, None] * inv[None, :]                       # (T, dim/2)
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


v = np.array([[1.0, 0.0]])
for p_ in (0, 1, 2, 3):
    print("pos", p_, "rotated (1,0) by", p_, "rad ->", rope(v, np.array([p_]), theta=10000)[0])
print("check angle 1 rad: (cos 1, sin 1) =", (np.cos(1), np.sin(1)))
q = rng.standard_normal(8)
k = rng.standard_normal(8)
for (m, n) in ((5, 2), (13, 10), (103, 100)):
    sc = (rope(q[None], np.array([m])) @ rope(k[None], np.array([n])).T)[0, 0]
    print(f"positions ({m:3d},{n:3d}) gap {m-n}: score = {sc:.6f}")
print("same gap -> same score: the score depends on the relative position only.")
print("norm preserved:", np.linalg.norm(q).round(5), np.linalg.norm(rope(q[None], np.array([777]))[0]).round(5))
# effect of theta = 500000 on slowest wavelength (paper: base frequency 500,000), head dim 128
for th in (10000.0, 500000.0):
    inv = th ** (-np.arange(0, 128, 2) / 128)
    print(f"theta={th:9.0f}: slowest wavelength = 2*pi/{inv[-1]:.3e} = {2*np.pi/inv[-1]:,.0f} positions; fastest = {2*np.pi:.2f}")

print()
print("=" * 70)
print("3) SwiGLU")
print("=" * 70)
xx = np.array([1.0, -2.0])
W1 = np.array([[1., 0.5, -1.], [0.5, 1., 2.]])     # gate
W3 = np.array([[2., 1., 0.], [0., 1., 1.]])        # up
W2 = np.array([[1., 0.], [0., 1.], [1., 1.]])      # down
g = xx @ W1; u = xx @ W3
print("x W1 =", g, " silu =", silu(g), "\nx W3 =", u)
h = silu(g) * u
print("gated hidden =", h, " output =", h @ W2)
d_ = 4096
print("params: classic FFN 4d: 2*d*4d =", 2 * d_ * 4 * d_, "; SwiGLU 3 matrices with hidden (8/3)d =", 3 * d_ * int(8 * d_ / 3),
      " (about equal);   Llama 3 8B actual hidden 14336 = 3.5d ->", 3 * d_ * 14336)

print()
print("=" * 70)
print("4) Toy Llama-style block with GQA + RoPE + SwiGLU + KV cache")
print("=" * 70)
D, NH, NKV, HD, FF, NL, VOC = 16, 4, 2, 4, 24, 2, 13
assert NH * HD == D and NH % NKV == 0
G = NH // NKV   # query heads per KV head


def init(*shape, s=0.25):
    return rng.standard_normal(shape) * s


class Block:
    def __init__(self):
        self.g1, self.g2 = np.ones(D), np.ones(D)
        self.Wq, self.Wk, self.Wv, self.Wo = init(D, NH * HD), init(D, NKV * HD), init(D, NKV * HD), init(NH * HD, D)
        self.W1, self.W3, self.W2 = init(D, FF), init(D, FF), init(FF, D)

    @staticmethod
    def rms(x, g):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5) * g

    def attn(self, h, pos, cache=None):
        """h: (T,D) normalized input; pos: (T,) absolute positions. cache: dict with 'k','v' (NKV, S, HD) or None."""
        T = h.shape[0]
        q = (h @ self.Wq).reshape(T, NH, HD).transpose(1, 0, 2)        # (NH, T, HD)
        k = (h @ self.Wk).reshape(T, NKV, HD).transpose(1, 0, 2)       # (NKV, T, HD)
        v = (h @ self.Wv).reshape(T, NKV, HD).transpose(1, 0, 2)
        q = np.stack([rope(q[i], pos) for i in range(NH)])
        k = np.stack([rope(k[i], pos) for i in range(NKV)])            # keys are cached AFTER rotation
        if cache is not None:
            if "k" in cache:
                k = np.concatenate([cache["k"], k], axis=1)
                v = np.concatenate([cache["v"], v], axis=1)
            cache["k"], cache["v"] = k, v
        S = k.shape[1]
        assert q.shape == (NH, T, HD) and k.shape == (NKV, S, HD) and v.shape == (NKV, S, HD)
        kk = np.repeat(k, G, axis=0)                                    # share each KV head with G query heads
        vv = np.repeat(v, G, axis=0)
        sc = q @ kk.transpose(0, 2, 1) / np.sqrt(HD)                    # (NH, T, S)
        qpos = pos[:, None]; kpos = np.arange(S)[None, :]
        sc = np.where(kpos > qpos, -np.inf, sc)                         # causal mask by absolute position
        o = (softmax(sc) @ vv).transpose(1, 0, 2).reshape(T, NH * HD)
        return o @ self.Wo

    def __call__(self, x, pos, cache=None):
        x = x + self.attn(self.rms(x, self.g1), pos, cache)             # pre-norm, residual
        h = self.rms(x, self.g2)
        x = x + (silu(h @ self.W1) * (h @ self.W3)) @ self.W2           # SwiGLU FFN, residual
        assert x.shape == (x.shape[0], D)
        return x


class Llama:
    def __init__(self):
        self.E = init(VOC, D, s=0.5)
        self.blocks = [Block() for _ in range(NL)]
        self.gf = np.ones(D)
        self.head = init(D, VOC)                                         # untied LM head (like Llama 3)

    def forward(self, toks, start=0, caches=None):
        pos = np.arange(start, start + len(toks))
        x = self.E[toks]
        for i, b in enumerate(self.blocks):
            x = b(x, pos, None if caches is None else caches[i])
        logits = Block.rms(x, self.gf) @ self.head
        assert logits.shape == (len(toks), VOC)
        return logits


m = Llama()
toks = np.array([3, 1, 4, 1, 5, 9, 2, 6])
full = m.forward(toks)
print("full forward logits shape:", full.shape)
# prefill 5 tokens, then decode 3 tokens one by one with the cache
caches = [dict() for _ in range(NL)]
out = [m.forward(toks[:5], 0, caches)]
for t in range(5, 8):
    out.append(m.forward(toks[t:t + 1], t, caches))
inc = np.concatenate(out)
print("max |full - (prefill + cached decode)| =", np.abs(full - inc).max())
assert np.allclose(full, inc)
print("cache per layer after 8 tokens: K", caches[0]["k"].shape, "V", caches[0]["v"].shape, "(n_kv, tokens, head_dim)")
# causality
t2 = toks.copy(); t2[-1] = 0
assert np.allclose(m.forward(t2)[:-1], full[:-1])
print("causality check passed; GQA: NH=%d query heads share NKV=%d KV heads (group size %d)" % (NH, NKV, G))
# GQA with NKV = NH equals MHA shape-wise, NKV=1 is MQA - sizes of the KV cache per token per layer
for nk in (NH, NKV, 1):
    print(f"  n_kv={nk}: cache numbers per token per layer = 2*{nk}*{HD} = {2*nk*HD}")

print()
print("=" * 70)
print("5) Parameter counts from the Table 3 config")
print("=" * 70)


def llama_params(L, d, ff, nh, nkv, vocab, tied=False):
    hd = d // nh
    attn = d * nh * hd + 2 * d * nkv * hd + nh * hd * d          # Wq, Wk+Wv, Wo
    ffn = 3 * d * ff                                              # W1, W3, W2
    norms = 2 * d                                                 # two RMSNorm gains per block
    per_layer = attn + ffn + norms
    emb = vocab * d
    head = 0 if tied else vocab * d
    total = L * per_layer + emb + head + d                        # + final norm
    return dict(attn=attn, ffn=ffn, per_layer=per_layer, emb=emb, head=head, total=total)


cfgs = {"8B": (32, 4096, 14336, 32, 8, 8), "70B": (80, 8192, 28672, 64, 8, 70), "405B": (126, 16384, 53248, 128, 8, 405)}
for name, (L, d, ff, nh, nkv, claimed) in cfgs.items():
    for vocab in (128000, 128256):
        r = llama_params(L, d, ff, nh, nkv, vocab)
        print(f"{name:4s} vocab={vocab}: attn/layer={r['attn']/1e6:8.2f}M ffn/layer={r['ffn']/1e6:8.2f}M "
              f"layers={L*r['per_layer']/1e9:8.3f}B emb+head={(r['emb']+r['head'])/1e9:6.3f}B  TOTAL={r['total']/1e9:8.3f}B (name says {claimed}B)")
r = llama_params(32, 4096, 14336, 32, 8, 128256)
print("8B detail: attn", r["attn"], " = Wq", 4096 * 4096, "+ Wk", 4096 * 1024, "+ Wv", 4096 * 1024, "+ Wo", 4096 * 4096)
print("8B: share of parameters in FFN:", round(32 * r["ffn"] / r["total"], 3), " in attention:", round(32 * r["attn"] / r["total"], 3),
      " in embeddings+head:", round((r["emb"] + r["head"]) / r["total"], 3))
print("MHA instead of GQA (nkv=32) would add per layer:", 2 * 4096 * (4096 - 1024), "params ->", 32 * 2 * 4096 * (4096 - 1024) / 1e9, "B total")

print()
print("=" * 70)
print("6) KV cache memory (bf16 = 2 bytes)")
print("=" * 70)


def kv_bytes_per_token(L, nkv, hd, bytes_=2):
    return 2 * L * nkv * hd * bytes_


for name, (L, d, ff, nh, nkv, _) in cfgs.items():
    hd = d // nh
    gqa = kv_bytes_per_token(L, nkv, hd)
    mha = kv_bytes_per_token(L, nh, hd)
    print(f"{name:4s}: head_dim={hd}, GQA {gqa:,} B/token ({gqa/1024:.0f} KiB); MHA would be {mha/1024:.0f} KiB ({nh//nkv}x)")
    for ctx in (8192, 131072):
        print(f"      context {ctx:7d}: GQA {gqa*ctx/2**30:6.2f} GiB   MHA {mha*ctx/2**30:7.2f} GiB per sequence")
w8 = llama_params(32, 4096, 14336, 32, 8, 128256)["total"] * 2 / 2 ** 30
print(f"8B weights in bf16: {w8:.1f} GiB. One 128K-token sequence's KV cache (16 GiB) is {16/w8:.2f}x the weights.")
print("how many 8K sequences fit in 80 GB (74.5 GiB) after 8B weights:", int((80e9 / 2**30 - w8) / (kv_bytes_per_token(32, 8, 128) * 8192 / 2**30)))
print("\nAll checks passed.")
