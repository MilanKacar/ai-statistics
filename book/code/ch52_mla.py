"""
Chapter 52 companion script: Multi-head Latent Attention (DeepSeek-V2 / V3)

1) Hand-sized example: score q^T (W^UK c) equals (W^UK^T q)^T c   (the absorption trick).
2) Toy MLA layer in numpy, paper notation (arXiv 2405.04434 eqs. 9-19):
   - naive form: up-project latents to full keys/values, then ordinary attention
   - absorbed form: never build keys/values; work in the latent space
   verify both give the same output, using decoupled RoPE.
3) Why decoupling is needed: if RoPE is applied to the up-projected key, the
   matrix sitting between q and c_j depends on the position gap, so it cannot be
   absorbed once into the query.
4) KV-cache elements per token for MHA / GQA / MQA / MLA, toy and paper configs.
Headless; numpy only; runs in a second or two.
"""
import numpy as np

rng = np.random.default_rng(0)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def rope_matrix(pos, dim, base=10000.0):
    """Block-diagonal rotation matrix R_pos (dim x dim); pairs (0,1),(2,3),..."""
    R = np.zeros((dim, dim))
    for p in range(dim // 2):
        theta = pos * base ** (-2.0 * p / dim)
        c, s = np.cos(theta), np.sin(theta)
        R[2 * p:2 * p + 2, 2 * p:2 * p + 2] = [[c, -s], [s, c]]
    return R


# ---------------------------------------------------------------------------
print("=== Part 1: absorption on a hand-sized example ===")
WUK = np.array([[1., 0.], [1., 1.]])      # d_h x d_c  (one head, d_h=2, d_c=2)
q = np.array([2., 1.])
c = np.array([1., 2.])
k = WUK @ c
print("key k = W^UK c               =", k)
print("naive score  q.k             =", q @ k)
qabs = WUK.T @ q
print("absorbed query W^UK^T q      =", qabs)
print("absorbed score (W^UK^T q).c  =", qabs @ c)

# ---------------------------------------------------------------------------
print("\n=== Part 2: toy MLA layer, naive vs absorbed ===")
d, nh, dh, dc, dcq, dhR, T = 32, 4, 8, 6, 12, 4, 7
s = 0.3
WDKV = rng.normal(size=(dc, d)) * s            # eq 9
WUK = rng.normal(size=(nh * dh, dc)) * s       # eq 10
WUV = rng.normal(size=(nh * dh, dc)) * s       # eq 11
WDQ = rng.normal(size=(dcq, d)) * s            # eq 12
WUQ = rng.normal(size=(nh * dh, dcq)) * s      # eq 13
WQR = rng.normal(size=(nh * dhR, dcq)) * s     # eq 14
WKR = rng.normal(size=(dhR, d)) * s            # eq 15
WO = rng.normal(size=(d, nh * dh)) * s         # eq 19
H = rng.normal(size=(T, d))                    # hidden states h_1..h_T


def mla_naive(H):
    T = H.shape[0]
    cKV = H @ WDKV.T                               # (T, dc)
    kC = (cKV @ WUK.T).reshape(T, nh, dh)
    vC = (cKV @ WUV.T).reshape(T, nh, dh)
    kR = np.stack([rope_matrix(t, dhR) @ (WKR @ H[t]) for t in range(T)])   # shared, (T,dhR)
    cQ = H @ WDQ.T
    qC = (cQ @ WUQ.T).reshape(T, nh, dh)
    qR = np.stack([(rope_matrix(t, dhR) @ (WQR @ cQ[t]).reshape(nh, dhR).T).T for t in range(T)])  # (T,nh,dhR)
    out = np.zeros((T, d))
    for t in range(T):
        heads = []
        for i in range(nh):
            qi = np.concatenate([qC[t, i], qR[t, i]])
            sc = np.array([qi @ np.concatenate([kC[j, i], kR[j]]) for j in range(t + 1)]) / np.sqrt(dh + dhR)
            a = softmax(sc)
            heads.append(sum(a[j] * vC[j, i] for j in range(t + 1)))
        out[t] = WO @ np.concatenate(heads)
    return out


def mla_absorbed(H):
    """Cache only cKV (dc) and kR (dhR) per token. Never form k^C or v^C."""
    T = H.shape[0]
    cKV = H @ WDKV.T
    kR = np.stack([rope_matrix(t, dhR) @ (WKR @ H[t]) for t in range(T)])
    cQ = H @ WDQ.T
    qC = (cQ @ WUQ.T).reshape(T, nh, dh)
    qR = np.stack([(rope_matrix(t, dhR) @ (WQR @ cQ[t]).reshape(nh, dhR).T).T for t in range(T)])
    WUK_h = WUK.reshape(nh, dh, dc)
    WUV_h = WUV.reshape(nh, dh, dc)
    WO_h = WO.reshape(d, nh, dh)
    out = np.zeros((T, d))
    for t in range(T):
        u = np.zeros(d)
        for i in range(nh):
            q_abs = WUK_h[i].T @ qC[t, i]                       # (dc,)  W^UK absorbed into the query
            sc = (cKV[:t + 1] @ q_abs + kR[:t + 1] @ qR[t, i]) / np.sqrt(dh + dhR)
            a = softmax(sc)
            o_lat = a @ cKV[:t + 1]                              # attention in latent space (dc,)
            W_abs = WO_h[:, i, :] @ WUV_h[i]                     # (d, dc)  W^UV absorbed into W^O
            u += W_abs @ o_lat
        out[t] = u
    return out


A, B = mla_naive(H), mla_absorbed(H)
print(f"output shape {A.shape}; max |naive - absorbed| = {np.abs(A - B).max():.2e}")
assert np.allclose(A, B, atol=1e-10)
print("check passed: absorbed MLA == naive MLA")

# ---------------------------------------------------------------------------
print("\n=== Part 3: why RoPE cannot sit on the up-projected key ===")
# If k_j = R_j W^UK c_j, then q_t^T k_j = (W^UQ-side q)^T R_t^T R_j W^UK c_j
# = q^T R_{j-t} W^UK c_j : the matrix between q and c_j is W^UK^T R_{t-j} ... depends on t-j.
Wk = WUK.reshape(nh, dh, dc)[0]
dh_even = dh
mats = [Wk.T @ rope_matrix(-g, dh_even) for g in range(4)]   # acts on q: depends on gap g=t-j
for g in range(1, 4):
    print(f"gap {g}: ||M_gap - M_0|| = {np.linalg.norm(mats[g] - mats[0]):.3f}  (non-zero => no single absorbed matrix)")
print("M depends on the gap t-j, so it changes with every cached token: keys would have to be rebuilt.")

# ---------------------------------------------------------------------------
print("\n=== Part 4: KV cache elements per token (paper Table 1 formulas) ===")
def cache(nh, dh, l, ng=None, dc=None, dhR=None):
    return {"MHA": 2 * nh * dh * l, "GQA": None if ng is None else 2 * ng * dh * l,
            "MQA": 2 * dh * l, "MLA": None if dc is None else (dc + dhR) * l}

print("Toy config  : n_h=4 d_h=8 d_c=6 d_h^R=4 l=1, GQA n_g=2")
print(" ", cache(4, 8, 1, ng=2, dc=6, dhR=4))
for name, nh_, dh_, l_, dc_, dr_ in [("DeepSeek-V2 (n_h=128,d_h=128,d_c=512,d_hR=64,l=60)", 128, 128, 60, 512, 64),
                                     ("DeepSeek-V3 (n_h=128,d_h=128,d_c=512,d_hR=64,l=61)", 128, 128, 61, 512, 64)]:
    c_ = cache(nh_, dh_, l_, ng=8, dc=dc_, dhR=dr_)
    print(name)
    for k_, v_ in c_.items():
        print(f"  {k_:3s}: {v_:>9,d} elements/token  = {v_*2/1024:8.1f} KiB/token at 2 bytes/element")
    for k_ in ("MHA", "MLA"):
        print(f"  {k_} cache for ONE 128K-token sequence: {c_[k_]*2*131072/2**30:7.1f} GiB (2 bytes/element)")
    print(f"  MHA / MLA ratio = {c_['MHA']/c_['MLA']:.1f}x   (the GQA row uses an illustrative n_g=8)")
print("Paper rule: d_c=4 d_h, d_h^R=d_h/2  ->  (d_c+d_h^R) l = 4.5 d_h l  = GQA with n_g =", 4.5 / 2, "groups")

# ---------------------------------------------------------------------------
print("\n=== Part 5: the 'In numbers' examples used in the chapter ===")
# (a) one head, d_h=2, three cached tokens "the cat sat", query from "sat"
q = np.array([1., 0.]); K = np.array([[1., 0.], [0., 1.], [1., 1.]]); V = np.array([[1., 0.], [0., 1.], [1., 1.]])
sc = K @ q / np.sqrt(2); a = softmax(sc)
print("(a) scores/sqrt(d_h) =", np.round(sc, 4), " weights =", np.round(a, 4), " output =", np.round(a @ V, 4))
print("    cache per layer for n_h=2, d_h=2, 3 tokens:", 2 * 2 * 2 * 3, "numbers")
# (b) toy compression d=4 -> d_c=2
h = np.array([1., 2., 0., 1.]); WDKV_t = np.array([[1, 0, 1, 0], [0, 1, 0, 1.]])
WUK_t = np.array([[1, 0], [0, 1], [1, 1], [1, -1.]]); WUV_t = np.array([[2, 0], [0, 2], [1, 0], [0, 1.]])
c_t = WDKV_t @ h
print("(b) c =", c_t, " k =", WUK_t @ c_t, " v =", WUV_t @ c_t, " stored 2 numbers instead of", 4 + 4)
# (c) real-scale cost of scoring ONE new token against t cached tokens (content part only)
nhdh, dc_, nh_, t_ = 128 * 128, 512, 128, 4096
naive = nhdh * dc_ * t_                       # rebuild all keys from latents
absorbed = nh_ * 128 * dc_ + t_ * nh_ * dc_   # build absorbed queries once + latent dot products
print(f"(c) multiply-adds, t={t_}: rebuild keys {naive:,}  vs absorbed {absorbed:,}  ratio {naive/absorbed:.1f}x")
# (d) RoPE: 2-D, 30 degrees per position, q = k = (1,0): score depends only on the gap
for g in range(4):
    th = np.deg2rad(30) * g
    print(f"(d) gap {g}: score = {np.cos(th):.4f}")
# (e) per-layer cache numbers at the paper widths
print("(e) per layer, n_h=128, d_h=128:", dict(MHA=2*128*128, GQA_8groups=2*8*128, MQA=2*128, MLA=512+64))
print("    scale sqrt(d_h+d_h^R) =", round(np.sqrt(192), 3), " vs sqrt(d_h) =", round(np.sqrt(128), 3))
print("    latent reduction h->c^KV: 7168/512 =", 7168 / 512, " (V2 d=5120:", round(5120 / 512, 1), ")")
print("    V3 cache for 128K tokens, MLA:", round(35136 * 2 * 131072 / 2**30, 2), "GiB;  80 GB card holds about", int(80e9 / (35136 * 2 * 131072)), "such sequences (cache only, 2 bytes/element)")
