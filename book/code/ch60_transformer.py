"""
Chapter 60 companion script: "Attention Is All You Need" (arXiv 1706.03762, v7)

1) Why 1/sqrt(d_k): variance of a dot product, and softmax saturation, checked numerically.
2) Scaled dot-product attention on 3 tokens by hand (numbers quoted in the chapter).
3) Sinusoidal positional encoding: values, and the "PE(pos+k) is a linear function of PE(pos)" claim.
4) Learning-rate schedule (eq. 3, warmup 4000) and label smoothing on a toy vocabulary.
5) Parameter counts for the base and big models, and training-FLOP estimates (Table 2 method).
6) A tiny encoder-decoder Transformer (N=2, d_model=8, h=2, d_ff=16) in numpy:
   shape asserts, causal-mask check, incremental-decoding equivalence, cross-attention check.
Headless; numpy only; runs in about a second.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


print("=" * 70)
print("1) Why divide by sqrt(d_k)  (paper footnote 1: var(q.k) = d_k)")
print("=" * 70)
for dk in (4, 64, 512):
    q = rng.standard_normal((200000, dk))
    k = rng.standard_normal((200000, dk))
    dots = (q * k).sum(1)
    print(f"d_k={dk:4d}: mean={dots.mean():+.3f}  var={dots.var():8.2f} (theory {dk})  "
          f"var of scaled dot={dots.var()/dk:.3f}  (theory 1)")

# softmax saturation: 8 keys, d_k = 512
dk, n = 512, 8
q = rng.standard_normal(dk)
K = rng.standard_normal((n, dk))
s_raw = K @ q
s_scaled = s_raw / np.sqrt(dk)
for name, s in (("unscaled", s_raw), ("scaled  ", s_scaled)):
    p = softmax(s)
    # softmax Jacobian diag-ish: d p_i / d s_i = p_i (1-p_i); size of the gradient signal
    jac = np.diag(p) - np.outer(p, p)
    print(f"{name}: max weight={p.max():.4f}  entropy={-(p*np.log(p+1e-300)).sum():.3f} (max {np.log(n):.3f})  "
          f"|Jacobian|_F={np.linalg.norm(jac):.5f}")

# hand example: variance of the sum of d_k products
print("\nTwo-dimensional by hand: q=(1,-1), k=(2,1): q.k =", 1*2 + (-1)*1)

print()
print("=" * 70)
print("2) Scaled dot-product attention by hand: 3 tokens, d_k = d_v = 2")
print("=" * 70)
Q = np.array([[1., 0.], [0., 1.], [1., 1.]])
K = np.array([[1., 0.], [0., 1.], [1., 1.]])
V = np.array([[1., 0.], [0., 2.], [3., 3.]])
S = Q @ K.T
print("Q K^T =\n", S)
S_scaled = S / np.sqrt(2)
print("divided by sqrt(2) =\n", S_scaled)
P = softmax(S_scaled)
print("softmax rows =\n", P, "\nrow sums", P.sum(1))
print("output P V =\n", P @ V)
mask = np.triu(np.ones((3, 3), bool), 1)
Pm = softmax(np.where(mask, -np.inf, S_scaled))
print("with causal mask:\n", Pm, "\noutput =\n", Pm @ V)

print()
print("=" * 70)
print("3) Sinusoidal positional encoding, d_model = 4")
print("=" * 70)


def pos_enc(n, d):
    pe = np.zeros((n, d))
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    ang = pos / 10000 ** (i / d)
    pe[:, 0::2] = np.sin(ang)
    pe[:, 1::2] = np.cos(ang)
    return pe


print(pos_enc(4, 4))
d = 512
print("wavelengths for d_model=512: first pair", 2 * np.pi, " last pair", 2 * np.pi * 10000 ** ((d - 2) / d),
      "(paper: 2pi .. 10000*2pi)")
# linear-offset claim: for each frequency w, [sin(w(p+k)), cos(w(p+k))] = R(w k) [sin(wp), cos(wp)]
k_off, p0, dm = 3, 7, 8
pe = pos_enc(20, dm)
ok = True
for j in range(dm // 2):
    w = 1 / 10000 ** (2 * j / dm)
    R = np.array([[np.cos(w * k_off), np.sin(w * k_off)], [-np.sin(w * k_off), np.cos(w * k_off)]])
    pair = pe[p0, 2 * j:2 * j + 2]          # (sin, cos)
    pred = R @ pair
    ok &= np.allclose(pred, pe[p0 + k_off, 2 * j:2 * j + 2])
print("PE(pos+k) = block-rotation(k) @ PE(pos) holds:", ok)
print("PE(5).PE(5) =", round(float(pe[5] @ pe[5]), 4), " (= d_model/2 =", dm / 2, ")")
print("PE(5).PE(6) =", round(float(pe[5] @ pe[6]), 4), " PE(5).PE(8) =", round(float(pe[5] @ pe[8]), 4),
      " PE(5).PE(15) =", round(float(pe[5] @ pe[15]), 4))

print()
print("=" * 70)
print("4) Learning-rate schedule (eq. 3) and label smoothing")
print("=" * 70)


def lrate(step, dm=512, warm=4000):
    return dm ** -0.5 * min(step ** -0.5, step * warm ** -1.5)


for st in (1, 100, 1000, 4000, 8000, 16000, 100000):
    print(f"step {st:6d}: lrate = {lrate(st):.6e}")
print("peak at 4000:", lrate(4000), " check formula 512^-0.5 * 4000^-0.5 =", 512 ** -0.5 * 4000 ** -0.5)
print("big model (d_model=1024) at 4000:", lrate(4000, 1024))

# label smoothing, V = 5 toy vocab, true class 2, eps = 0.1, uniform over the other V-1 classes
V_, eps, true = 5, 0.1, 2
logits = np.array([0.5, 0.2, 2.0, -0.3, 0.0])
p = softmax(logits)
target_hard = np.eye(V_)[true]
target_soft = np.full(V_, eps / (V_ - 1)); target_soft[true] = 1 - eps
ce_h = -(target_hard * np.log(p)).sum()
ce_s = -(target_soft * np.log(p)).sum()
print("p =", p)
print("soft target =", target_soft, " sum", target_soft.sum())
print(f"hard CE = {ce_h:.4f}   smoothed CE = {ce_s:.4f}")
# the best the model can do under smoothing: p = target_soft
print(f"smoothed CE at its own optimum = entropy of soft target = {-(target_soft*np.log(target_soft)).sum():.4f}"
      f"  (hard CE optimum = 0)")
print("max prob the optimum assigns to true token:", 1 - eps)
# at real vocabulary size 37000 with eps = 0.1
V37 = 37000
H = -((1 - eps) * np.log(1 - eps) + (V37 - 1) * (eps / (V37 - 1)) * np.log(eps / (V37 - 1)))
print(f"V=37000: floor of smoothed loss = {H:.3f} nats (instead of 0)")

print()
print("=" * 70)
print("5) Parameter counts and training cost")
print("=" * 70)


def count(dm, dff, vocab, N=6, bias=True):
    attn = 4 * dm * dm + (4 * dm if bias else 0)
    ffn = 2 * dm * dff + (dff + dm if bias else 0)
    ln = 2 * dm
    enc = attn + ffn + 2 * ln
    dec = 2 * attn + ffn + 3 * ln
    emb = vocab * dm   # shared embedding / output matrix (paper section 3.4)
    return emb, N * enc, N * dec, emb + N * enc + N * dec


for name, dm, dff, vocab, paper in (("base", 512, 2048, 37000, 65), ("big", 1024, 4096, 37000, 213)):
    emb, e, dd, tot = count(dm, dff, vocab)
    print(f"{name}: embedding {emb/1e6:.1f}M + encoder {e/1e6:.1f}M + decoder {dd/1e6:.1f}M = {tot/1e6:.1f}M"
          f"   (paper Table 3: {paper}M)")
print("encoder layer base without biases/LN: attn", 4 * 512 * 512, " ffn", 2 * 512 * 2048)
# attention params are independent of h:
for h in (1, 8, 16):
    print(f"h={h:2d}, d_k=d_v={512//h:3d}: W^Q,W^K,W^V params = {3*h*512*(512//h)}, W^O = {h*(512//h)*512}")

# Table 2 method: time x GPUs x TFLOPS
print(f"base training FLOPs ~ {12*3600*8*9.5e12:.2e}  (Table 2: 3.3e18)")
print(f"big  training FLOPs ~ {3.5*24*3600*8*9.5e12:.2e}  (Table 2: 2.3e19)")
print("base: 100000 steps * 0.4 s =", 100000 * 0.4 / 3600, "hours; tokens/step ~ 50000 ->", 100000 * 50000 / 1e9, "B tokens seen")

# complexity table (Table 1): self-attention n^2 d vs recurrent n d^2
for n_, d_ in ((100, 512), (512, 512), (2000, 512)):
    print(f"n={n_:5d}, d={d_}: self-attn n^2 d = {n_*n_*d_:.3e}   recurrent n d^2 = {n_*d_*d_:.3e}")

print()
print("=" * 70)
print("6) Tiny encoder-decoder Transformer in numpy")
print("=" * 70)
D, H, DFF, NL, VOC = 8, 2, 16, 2, 11
DK = D // H


def init(*shape, s=0.3):
    return rng.standard_normal(shape) * s


def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


class MHA:
    def __init__(self):
        self.Wq, self.Wk, self.Wv, self.Wo = init(D, D), init(D, D), init(D, D), init(D, D)

    def __call__(self, xq, xkv, mask=None, return_w=False):
        Tq, Tk = xq.shape[0], xkv.shape[0]
        q = (xq @ self.Wq).reshape(Tq, H, DK).transpose(1, 0, 2)    # (h, Tq, dk)
        k = (xkv @ self.Wk).reshape(Tk, H, DK).transpose(1, 0, 2)
        v = (xkv @ self.Wv).reshape(Tk, H, DK).transpose(1, 0, 2)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(DK)                  # (h, Tq, Tk)
        if mask is not None:
            s = np.where(mask[None], -np.inf, s)
        w = softmax(s)
        o = (w @ v).transpose(1, 0, 2).reshape(Tq, H * DK)          # concat heads
        out = o @ self.Wo
        assert out.shape == (Tq, D)
        return (out, w) if return_w else out


class FFN:
    def __init__(self):
        self.W1, self.b1, self.W2, self.b2 = init(D, DFF), init(DFF), init(DFF, D), init(D)

    def __call__(self, x):
        return np.maximum(0, x @ self.W1 + self.b1) @ self.W2 + self.b2


class LN:
    def __init__(self):
        self.g, self.b = np.ones(D), np.zeros(D)

    def __call__(self, x):
        return layer_norm(x, self.g, self.b)


class EncLayer:
    def __init__(self):
        self.att, self.ffn, self.n1, self.n2 = MHA(), FFN(), LN(), LN()

    def __call__(self, x):
        x = self.n1(x + self.att(x, x))            # LayerNorm(x + Sublayer(x))
        return self.n2(x + self.ffn(x))


class DecLayer:
    def __init__(self):
        self.self_att, self.cross, self.ffn = MHA(), MHA(), FFN()
        self.n1, self.n2, self.n3 = LN(), LN(), LN()

    def __call__(self, y, z, return_w=False):
        T = y.shape[0]
        causal = np.triu(np.ones((T, T), bool), 1)
        a, w_self = self.self_att(y, y, mask=causal, return_w=True)
        y = self.n1(y + a)
        c, w_cross = self.cross(y, z, return_w=True)   # queries: decoder; keys/values: encoder output z
        y = self.n2(y + c)
        y = self.n3(y + self.ffn(y))
        return (y, w_self, w_cross) if return_w else y


class Transformer:
    def __init__(self):
        self.E = init(VOC, D, s=0.5)               # one shared matrix: input emb, output emb, pre-softmax linear
        self.enc = [EncLayer() for _ in range(NL)]
        self.dec = [DecLayer() for _ in range(NL)]
        self.pe = pos_enc(64, D)

    def embed(self, toks):
        return self.E[toks] * np.sqrt(D) + self.pe[:len(toks)]   # x sqrt(d_model), + positional encoding

    def encode(self, src):
        x = self.embed(src)
        for l in self.enc:
            x = l(x)
        return x

    def decode(self, tgt_in, z, return_w=False):
        y = self.embed(tgt_in)
        ws = None
        for l in self.dec:
            if return_w:
                y, ws_self, ws_cross = l(y, z, True)
                ws = (ws_self, ws_cross)
            else:
                y = l(y, z)
        logits = y @ self.E.T                      # (T, VOC), weight sharing with the embedding
        assert logits.shape == (len(tgt_in), VOC)
        return (logits, ws) if return_w else logits


model = Transformer()
src = np.array([3, 5, 1, 7, 2])        # 5 source tokens
tgt_in = np.array([0, 4, 6, 8])         # 4 decoder inputs (shifted right: starts with <bos>=0)
z = model.encode(src)
assert z.shape == (5, D)
logits, (w_self, w_cross) = model.decode(tgt_in, z, return_w=True)
print("encoder output z shape:", z.shape, " decoder logits shape:", logits.shape)
print("self-attn weights shape (h,T,T):", w_self.shape, " cross-attn weights shape (h,T_tgt,T_src):", w_cross.shape)
assert np.allclose(w_self.sum(-1), 1) and np.allclose(w_cross.sum(-1), 1)
assert np.allclose(np.triu(w_self[0], 1), 0), "causal mask leaks"
print("decoder self-attention weights, head 0 (lower triangular):\n", w_self[0])

# causal check: change the LAST decoder input, earlier logits must not move
tgt2 = tgt_in.copy(); tgt2[-1] = 9
logits2 = model.decode(tgt2, z)
print("max |change| in positions 0..2 when last input token changes:", np.abs(logits2[:3] - logits[:3]).max())
print("change at the last position:", np.abs(logits2[3] - logits[3]).max())
assert np.allclose(logits2[:3], logits[:3])
# changing a middle token only affects positions >= it
tgt3 = tgt_in.copy(); tgt3[1] = 9
l3 = model.decode(tgt3, z)
assert np.allclose(l3[0], logits[0]) and not np.allclose(l3[1], logits[1])
print("changing input token 1 leaves position 0 untouched: OK")

# incremental decoding: logits for prefix t equal the first t rows of the full run (autoregressive consistency)
for t in range(1, len(tgt_in) + 1):
    assert np.allclose(model.decode(tgt_in[:t], z), logits[:t])
print("running the decoder on every prefix reproduces the full-run logits: OK")

# the decoder output depends on the source only through z (cross-attention)
src2 = src.copy(); src2[0] = 10
l_src = model.decode(tgt_in, model.encode(src2))
print("changing a source token changes decoder logits by", np.abs(l_src - logits).max())

# encoder is permutation-equivariant WITHOUT positional encodings, and not with them
def encode_nope(model, src):
    x = model.E[src] * np.sqrt(D)
    for l in model.enc:
        x = l(x)
    return x

perm = rng.permutation(5)
a = encode_nope(model, src)[perm]
b = encode_nope(model, src[perm])
print("no PE: encode(permuted) == permuted(encode):", np.allclose(a, b))
print("with PE:                                  ", np.allclose(model.encode(src)[perm], model.encode(src[perm])))

# next-token distribution at the last position
pnext = softmax(logits[-1])
print("next-token distribution sums to", pnext.sum().round(6), " argmax token", pnext.argmax())
print("\nAll checks passed.")
