"""
Chapter 65 companion script: sliding-window / global attention (Longformer) and Native Sparse Attention (NSA)

Longformer (arXiv 2004.05150): sliding window w (w/2 each side), optional dilation, global tokens, cost O(n*w).
NSA (arXiv 2502.11089), for one query q_t:
  o*_t = sum_{c in {cmp,slc,win}} g_t^c * Attn(q_t, K~_t^c, V~_t^c)            (eq 5)
  K~^cmp = { phi(k_{id+1 : id+l}) | 0 <= i <= floor((t-l)/d) }                  (eq 7)
  p^cmp  = Softmax(q^T K~^cmp)                                                  (eq 8)
  p^slc[j] = sum_m sum_n p^cmp[(l'/d) j - m - n]                                (eq 9)
  p^slc' = sum over the query heads of a GQA group                              (eq 10)
  I_t = top-n blocks by p^slc'; K~^slc = concat of those blocks                 (eq 11-12)
  K~^win = k_{t-w:t}                                                            (Section 3.3.3)
Toy implementation (separate K,V per branch, sigmoid gates) + sanity checks + real-scale counts.
Headless; numpy only.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=120)
rng = np.random.default_rng(3)
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def attn(q, K, V):
    """Attn(q,K,V) = softmax(q K^T / sqrt(dk)) V for one query (paper eq 2)."""
    s = K @ q / np.sqrt(len(q))
    return softmax(s) @ V


print("=" * 70)
print("1) Attention masks as pictures (T=16, causal; '#' = key is read, '.' = skipped)")
T = 16
full = np.tril(np.ones((T, T), bool))
w = 4
sliding = np.array([[(j <= i) and (i - j < w) for j in range(T)] for i in range(T)])   # causal version: last w tokens
glob = {0, 1}                                                                          # global tokens (task-chosen)
gl = sliding.copy()
for g in glob:
    gl[:, g] |= np.tril(np.ones((T, T), bool))[:, g]      # everybody reads the global token (causal toy)
    gl[g, :] |= np.tril(np.ones((T, T), bool))[g, :]      # global token reads everything allowed
def show(M, name):
    print("  %s  (keys read: %d of %d causal pairs)" % (name, M.sum(), full.sum()))
    for r in M: print("    " + "".join("#" if x else "." for x in r))
show(full, "full causal")
show(sliding, "sliding window w=4")
show(gl, "sliding window + 2 global tokens")

print("=" * 70)
print("2) Longformer cost and receptive field (paper formulas; numbers are my arithmetic)")
n, w, layers = 4096, 512, 12
print("  n=%d, w=%d: full pairs n^2 = %s, windowed pairs n*w = %s -> %.1fx fewer" %
      (n, w, format(n * n, ","), format(n * w, ","), n * n / (n * w)))
print("  receptive field of %d stacked windowed layers: l*w = %d tokens (n=%d: reaches the whole input: %s)" %
      (layers, layers * w, n, layers * w >= n))
for dil in (1, 2, 4):
    print("  with dilation d=%d: l*d*w = %d" % (dil, layers * dil * w))
g = 8
print("  adding g=%d global tokens costs about 2*g*n = %s extra pairs (still O(n))" % (g, format(2 * g * n, ",")))

print("=" * 70)
print("3) Toy NSA on one sequence")
Tn, dk, dv = 512, 8, 8
l, ds, lp, nsel, wwin = 8, 4, 16, 4, 16          # compression block l, stride d, selection block l', blocks n, window w
H = 2                                           # two query heads share one KV group (GQA)
x = rng.normal(size=(Tn, 16))
Wq = rng.normal(size=(H, 16, dk)) * 0.5
Wk = {c: rng.normal(size=(16, dk)) * 0.5 for c in ("cmp", "slc", "win")}   # independent K, V per branch
Wv = {c: rng.normal(size=(16, dv)) * 0.5 for c in ("cmp", "slc", "win")}
Wg = rng.normal(size=(H, 16, 3)) * 0.5          # gate MLP (one linear layer here) + sigmoid
Wphi = rng.normal(size=(l * dk, dk)) * 0.3      # toy phi: position-aware linear map of the flattened block
pos_enc = rng.normal(size=(l, dk)) * 0.1        # intra-block position encoding
Q = np.einsum("td,hdk->htk", x, Wq)
K = {c: x @ Wk[c] for c in Wk}
V = {c: x @ Wv[c] for c in Wv}


def phi(block):                                 # (l, dk) -> (dk,)
    return np.tanh(((block + pos_enc).reshape(-1)) @ Wphi)


def compress(arr, t):                           # blocks fully inside tokens 0..t (t is a 0-indexed position)
    nblk = (t + 1 - l) // ds + 1 if t + 1 >= l else 0
    return np.array([phi(arr[i * ds: i * ds + l]) for i in range(nblk)]).reshape(nblk, -1)


Wphiv = rng.normal(size=(l * dv, dv)) * 0.3
def compress_v(arr, t):
    nblk = (t + 1 - l) // ds + 1 if t + 1 >= l else 0
    return np.array([np.tanh(((arr[i * ds: i * ds + l]).reshape(-1)) @ Wphiv) for i in range(nblk)]).reshape(nblk, -1)


def nsa_query(t, return_info=False, sel_override=None):
    Kc, Vc = compress(K["cmp"], t), compress_v(V["cmp"], t)
    nb = (t // lp) + 1                                         # selection blocks that start at or before t
    p_slc_h = []
    for h in range(H):
        out = np.zeros(max(nb, 1))
        if len(Kc):
            p_cmp = softmax(Kc @ Q[h, t] / np.sqrt(dk))        # eq 8 (with the 1/sqrt(dk) of eq 2)
            for j in range(nb):                                # eq 9
                s = 0.0
                for m in range(lp // ds):
                    for nn in range(l // ds):
                        idx = (lp // ds) * j - m - nn
                        if 0 <= idx < len(p_cmp): s += p_cmp[idx]
                out[j] = s
        p_slc_h.append(out)
    p_slc = np.sum(p_slc_h, axis=0)                            # eq 10: sum over heads in the group
    forced = {0, nb - 1, max(nb - 2, 0)}                       # initial block + 2 local blocks (paper: fixed; exact rule is my reading)
    order = [j for j in np.argsort(-p_slc) if j not in forced]
    chosen = sorted(list(forced) + order[: max(0, nsel - len(forced))]) if sel_override is None else sel_override
    idx = np.concatenate([np.arange(j * lp, min((j + 1) * lp, t + 1)) for j in chosen])   # causal: never read the future
    lo = max(0, t - wwin + 1)
    outs = []
    for h in range(H):
        gate = sigmoid(x[t] @ Wg[h])                           # (3,) = g^cmp, g^slc, g^win
        o_c = attn(Q[h, t], Kc, Vc) if len(Kc) else np.zeros(dv)
        o_s = attn(Q[h, t], K["slc"][idx], V["slc"][idx])
        o_w = attn(Q[h, t], K["win"][lo: t + 1], V["win"][lo: t + 1])
        outs.append(gate[0] * o_c + gate[1] * o_s + gate[2] * o_w)   # eq 5
    info = dict(n_cmp=len(Kc), n_slc=len(idx), n_win=t + 1 - lo, blocks=chosen, p_slc=p_slc, gate=gate)
    return (np.array(outs), info) if return_info else np.array(outs)


t = 500
o, info = nsa_query(t, return_info=True)
print("  query position t=%d (0-indexed), l=%d d=%d l'=%d n=%d w=%d, H=%d heads in the GQA group" % (t, l, ds, lp, nsel, wwin, H))
print("  compressed keys: %d (formula floor((t+1-l)/d)+1 = %d)" % (info["n_cmp"], (t + 1 - l) // ds + 1))
print("  block importance p_slc' (sum over heads):", info["p_slc"])
print("  selected blocks:", [int(b) for b in info["blocks"]], "-> tokens", info["n_slc"], "; window tokens:", info["n_win"])
print("  last head's gates (cmp, slc, win):", info["gate"])
total_keys = info["n_cmp"] + info["n_slc"] + info["n_win"]
print("  keys read by NSA at t=%d: %d  versus full attention: %d" % (t, total_keys, t + 1))
print("  output (H x dv) first row:", o[0])

# sanity 1: if every block is selected, the selection branch is exactly full causal attention over the slc keys
t = 100
nb = t // lp + 1
all_idx = np.arange(0, t + 1)
ref = attn(Q[0, t], K["slc"][all_idx], V["slc"][all_idx])
idx_all = np.concatenate([np.arange(j * lp, min((j + 1) * lp, t + 1)) for j in range(nb)])
o_s = attn(Q[0, t], K["slc"][idx_all], V["slc"][idx_all])
print("  sanity 1: selecting ALL %d blocks reproduces full attention, max diff %.1e" % (nb, np.abs(ref - o_s).max()))
assert np.allclose(ref, o_s)
# sanity 2: window w >= t+1 means the window branch also equals full attention
lo = max(0, t - 1000 + 1)
o_w = attn(Q[0, t], K["win"][lo: t + 1], V["win"][lo: t + 1])
ref_w = attn(Q[0, t], K["win"][: t + 1], V["win"][: t + 1])
print("  sanity 2: window larger than the context equals full attention, max diff %.1e" % np.abs(o_w - ref_w).max())
assert np.allclose(o_w, ref_w)
# sanity 3: eq 9 with l'=l=d gives p_slc = p_cmp
p = softmax(rng.normal(size=10))
l1 = ds1 = lp1 = 4
slc = [sum(p[(lp1 // ds1) * j - m - nn] for m in range(lp1 // ds1) for nn in range(l1 // ds1) if 0 <= (lp1 // ds1) * j - m - nn < len(p)) for j in range(10)]
print("  sanity 3: eq 9 with l'=l=d reduces to p_slc = p_cmp:", np.allclose(slc, p))
assert np.allclose(slc, p)
# worked example of eq 9 (the chapter's numbers): l=4, d=2, l'=8 -> sum over m=0..3, n=0..1 of p_cmp[4j - m - n]
pc = np.array([0.05, 0.10, 0.30, 0.20, 0.05, 0.05, 0.15, 0.10])
j = 1
terms = [(m, nn, 4 * j - m - nn) for m in range(4) for nn in range(2)]
vals = [pc[i] for _, _, i in terms if 0 <= i < len(pc)]
print("  eq 9 example: p_cmp = %s ; j=1 uses indices %s -> p_slc[1] = %.2f" %
      (pc, sorted(set(i for _, _, i in terms if 0 <= i < len(pc))), sum(vals)))
print("  (indices repeat: index 3 appears %d times, 2 appears %d times -- overlapping compression blocks vote more for the block they overlap most)" %
      (sum(1 for _, _, i in terms if i == 3), sum(1 for _, _, i in terms if i == 2)))

# caveat (my own check): which compression blocks actually overlap selection block j=1 (tokens 8..15) when l=4, d=2, l'=8?
l_, d_, lp_ = 4, 2, 8
j = 1
ov = [i for i in range(8) if i * d_ <= (j + 1) * lp_ - 1 and i * d_ + l_ - 1 >= j * lp_]
print("  geometric overlap for j=1 (0-indexed blocks start at i*d): compression blocks", ov,
      "; eq 9 as printed uses", sorted(set(i for _, _, i in terms if 0 <= i < len(pc))),
      "-> the printed indices point at earlier compression blocks than the geometric overlap; the paper does not spell out its indexing")


print("=" * 70)
print("4) Keys read per query at paper scale (config l=32, d=16, l'=64, n=16, w=512 from Sections 4.1 and 5)")
L_, D_, LP, NN, WW = 32, 16, 64, 16, 512
print("  %8s %10s %8s %8s %8s %10s %10s %12s" % ("context", "full", "cmp", "slc", "win", "NSA total", "paper T4", "full/NSA"))
paper = {8192: 2048, 16384: 2560, 32768: 3584, 65536: 5632}
for s in (8192, 16384, 32768, 65536):
    cmp_ = (s - L_) // D_
    tot = cmp_ + NN * LP + WW
    print("  %8d %10d %8d %8d %8d %10d %10d %11.1fx" % (s, s, cmp_, NN * LP, WW, tot, paper[s], s / tot))
print("  (paper Table 4 rounds to 2048, 2560, 3584, 5632; paper's expected decoding speedups 4x, 6.4x, 9.1x, 11.6x = full/paper-total)")
for s in (8192, 16384, 32768, 65536):
    print("    %6d: %.2fx" % (s, s / paper[s]))
# whole-sequence (training / prefill) pairs, causal
s = 65536
tt = np.arange(1, s + 1)
cmp_ = np.where(tt >= L_, (tt - L_) // D_ + 1, 0)
slc_ = np.minimum(NN * LP, tt)
win_ = np.minimum(WW, tt)
nsa_pairs = (cmp_ + slc_ + win_).sum()
full_pairs = s * (s + 1) // 2
print("  64K causal sequence: full pairs %.3e, NSA pairs %.3e -> %.1fx fewer query-key products (my arithmetic; the paper's measured speedups are 9.0x fwd, 6.0x bwd)" %
      (full_pairs, nsa_pairs, full_pairs / nsa_pairs))
# KV cache read per decoded token (bf16) for the 27B model: GQA 4 groups, dk=192, dv=128, 30 layers
kv_per_tok = 4 * (192 + 128) * 2 * 30
print("  KV bytes per token (4 groups x (192+128) x 2 bytes x 30 layers) = %d bytes = %.1f KB; the paper gives each branch its own K,V, so the real cache is larger than this single-set figure (I did not find the paper's cache size)" % (kv_per_tok, kv_per_tok / 1024))
print("  reading 64K tokens of KV per decode step = %.2f GB versus NSA's 5632 tokens = %.2f GB (cache of one sequence; arithmetic mine)" %
      (65536 * kv_per_tok / 1e9, 5632 * kv_per_tok / 1e9))

print("=" * 70)
print("5) Pattern comparison at T=16 for the chapter's picture")
sel_blocks = np.zeros((T, T), bool)
for i in range(T):
    sel_blocks[i, max(0, i - 3): i + 1] = True            # window of 4
    sel_blocks[i, 0:2] = True                              # initial block of 2
    if i >= 8: sel_blocks[i, 4:6] |= True                  # some selected block
sel_blocks &= full
show(sel_blocks, "NSA-like (window + initial block + a chosen block)")
