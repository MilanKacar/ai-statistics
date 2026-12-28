"""
Chapter 62 companion script: GQA, the KV cache and PagedAttention.

1) KV-cache calculator: 2 x layers x kv_heads x head_dim x bytes per token, then x tokens.
   Checks the vLLM paper's OPT-13B numbers (800 KB per token, 1.6 GB for 2048 tokens,
   15.7K slots in 12 GB) and prints MHA vs GQA vs MQA for the same shape.
2) Decoding is memory-bound: bytes read per decoded token (weights + KV) vs FLOPs.
3) Toy GQA attention: query heads share K/V heads; GQA with g=H equals MHA, and a GQA layer equals
   an MHA layer whose K/V heads are copies. Mean-pooling of K/V projection matrices (uptraining init).
4) Toy paged allocator (block table, free list, reference counts, copy-on-write) replaying the
   vLLM paper's Fig. 6 / Fig. 8 example, then contiguous-reservation vs paged waste on random requests.
"""
import numpy as np

rng = np.random.default_rng(62)
KIB, GIB = 1024, 1024 ** 3


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per


print("=== 1. KV-cache calculator ===")
# vLLM paper (Sec. 3): OPT-13B, hidden 5120, 40 layers, FP16
per_tok = 2 * 5120 * 40 * 2
print(f"OPT-13B paper formula 2*5120*40*2 = {per_tok} bytes = {per_tok/KIB:.0f} KiB per token")
print(f"  x 2048 tokens = {per_tok*2048/1e9:.2f} GB (decimal) = {per_tok*2048/GIB:.3f} GiB   (paper says 'as much as 1.6 GB')")
print(f"  12 GiB / per-token = {12*GIB/per_tok:.0f} slots  (paper Table 1: 15.7K slots for 12 GB)")
print(f"  26 GB weights + 12 GB KV on a 40 GB A100: weights are {26/40:.0%} of memory (paper: ~65%)")

# Assumption (mine): OPT-13B-like shape with 40 heads of dim 128 (5120 = 40*128)
L, H, dh = 40, 40, 128
print("\nOPT-13B-like shape (40 layers, 40 query heads, head_dim 128, FP16) - head count is my assumption")
for name, g in [("MHA (g=40)", 40), ("GQA-8", 8), ("MQA (g=1)", 1)]:
    b = kv_bytes_per_token(L, g, dh)
    ctx = 2048
    print(f"  {name:11s}: {b/KIB:7.1f} KiB/token, {b*ctx/GIB:6.3f} GiB per 2048-token request, "
          f"{12*GIB/(b*ctx):6.1f} requests fit in 12 GiB")

# Llama-2-70B-like (public config: 80 layers, 64 q heads, 8 kv heads, head_dim 128) - not verified in the papers
print("\n70B-like shape (80 layers, 64 q heads, head_dim 128) - config from public model card, NOT verified in the papers")
for name, g in [("MHA (g=64)", 64), ("GQA-8", 8), ("MQA (g=1)", 1)]:
    b = kv_bytes_per_token(80, g, 128)
    print(f"  {name:11s}: {b/KIB:8.1f} KiB/token, 4096 tokens = {b*4096/GIB:6.2f} GiB, 32768 tokens = {b*32768/GIB:7.2f} GiB")
b8 = kv_bytes_per_token(80, 8, 128)
print(f"  GQA-8 at batch 16 x 4096 tokens: {16*4096*b8/GIB:.1f} GiB of KV cache")

print("\n=== 2. Why decoding is memory-bound (OPT-13B, FP16, batch B, context 2048) ===")
w_bytes = 26e9  # paper Table 1: parameter size 26 GB
flops_tok = 2 * 13e9  # ~2 FLOPs per parameter per token (my rule of thumb)
bw = 1.5e12  # A100 HBM ~1.5-2.0 TB/s (FlashAttention paper, cited in ch54)
for B in (1, 16, 64):
    kv_read = B * per_tok * 2048
    total = w_bytes + kv_read
    print(f"  B={B:3d}: read weights {w_bytes/1e9:.0f} GB + KV {kv_read/1e9:6.1f} GB per step -> "
          f"{total/bw*1e3:6.1f} ms/step at 1.5 TB/s; FLOPs/byte = {B*flops_tok/total:6.2f}")
print("  Large-batch ceiling of FLOPs/byte = 2P / (KV bytes per token x context)  [weights become negligible]:")
for name, g in [("MHA", 40), ("GQA-8", 8), ("MQA", 1)]:
    kvb = kv_bytes_per_token(40, g, 128) * 2048
    print(f"    {name:6s}: KV bytes per sequence = {kvb/1e9:5.2f} GB -> ceiling {flops_tok/kvb:6.1f} FLOPs/byte")
print("  (A100 FP16 peak ~312 TFLOP/s = ~200 FLOP/byte at 1.5 TB/s: public spec, not from the papers)")

print("\n=== 3. Toy GQA attention ===")
d_model, H, G, dh, T = 8, 4, 2, 2, 5
Wq = rng.normal(size=(H, d_model, dh))
Wk = rng.normal(size=(G, d_model, dh))
Wv = rng.normal(size=(G, d_model, dh))
x = rng.normal(size=(T, d_model))


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def attention(x, Wq, Wk, Wv):
    H, G = Wq.shape[0], Wk.shape[0]
    K = np.stack([x @ Wk[g] for g in range(G)])          # (G,T,dh)  <- this is what gets cached
    V = np.stack([x @ Wv[g] for g in range(G)])
    out = []
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for h in range(H):
        g = h // (H // G)                                  # which group this query head belongs to
        q = x @ Wq[h]
        out.append(softmax(q @ K[g].T / np.sqrt(dh) + mask) @ V[g])
    return np.concatenate(out, -1), K.size + V.size


o_gqa, cache_gqa = attention(x, Wq, Wk, Wv)
Wk_rep = np.repeat(Wk, H // G, axis=0)
Wv_rep = np.repeat(Wv, H // G, axis=0)
o_mha, cache_mha = attention(x, Wq, Wk_rep, Wv_rep)
print(f"  GQA (H={H}, G={G}) vs MHA with duplicated K/V heads: max diff = {np.abs(o_gqa-o_mha).max():.2e}")
print(f"  cached floats: GQA {cache_gqa}, MHA {cache_mha} -> {cache_mha/cache_gqa:.1f}x smaller (= H/G)")
# mean pooling for uptraining
Wk_mha = rng.normal(size=(H, d_model, dh))
Wk_pool = Wk_mha.reshape(G, H // G, d_model, dh).mean(1)
print(f"  mean-pooled K projections: {Wk_mha.shape} -> {Wk_pool.shape}; group 0 = mean of heads 0,1:",
      np.allclose(Wk_pool[0], (Wk_mha[0] + Wk_mha[1]) / 2))
ex = np.array([[1.0, 3.0], [3.0, 1.0]])
print("  hand example: heads [[1,3],[3,1]] -> pooled", ex.mean(0))


print("\n=== 4. Toy paged allocator (vLLM paper Fig. 6 and Fig. 8) ===")
class Pager:
    def __init__(self, free, B):
        self.free, self.B, self.ref, self.tables, self.filled = list(free), B, {}, {}, {}

    def alloc(self):
        p = self.free.pop(0); self.ref[p] = 1; return p

    def new_seq(self, sid, n_tokens):
        self.tables[sid] = []; self.filled[sid] = []
        for _ in range(-(-n_tokens // self.B)):
            self.tables[sid].append(self.alloc())
        left = n_tokens
        for _ in self.tables[sid]:
            self.filled[sid].append(min(self.B, left)); left -= self.B

    def fork(self, parent, child):
        self.tables[child] = list(self.tables[parent]); self.filled[child] = list(self.filled[parent])
        for p in self.tables[child]:
            self.ref[p] += 1

    def append_token(self, sid):
        t, f = self.tables[sid], self.filled[sid]
        if f[-1] == self.B:                       # last block full -> new logical block
            t.append(self.alloc()); f.append(0)
        elif self.ref[t[-1]] > 1:                 # shared last block -> copy on write
            old = t[-1]; new = self.alloc(); self.ref[old] -= 1; t[-1] = new
            print(f"    copy-on-write: seq {sid} copies physical block {old} -> {new}")
        f[-1] += 1

pg = Pager(free=[7, 1, 3, 5, 0, 2, 4, 6], B=4)
pg.new_seq("A1", 7)
print("  prompt of 7 tokens, block size 4: block table", pg.tables["A1"], "filled", pg.filled["A1"], "(paper: blocks 7 and 1)")
pg.append_token("A1"); print("  after 1st decode token: table", pg.tables["A1"], "filled", pg.filled["A1"])
pg.append_token("A1"); print("  after 2nd decode token: table", pg.tables["A1"], "filled", pg.filled["A1"], "(paper: new block 3)")

pg = Pager(free=[7, 1, 3, 5, 0, 2, 4, 6], B=4)
pg.new_seq("A1", 7); pg.fork("A1", "A2")
print("  parallel sampling: two samples share prompt blocks", pg.tables["A1"], "ref counts", {k: v for k, v in pg.ref.items()})
pg.append_token("A1"); pg.append_token("A2")
print("  after both write: A1", pg.tables["A1"], "A2", pg.tables["A2"], "ref", pg.ref)
phys_paged = len(pg.ref)
print(f"  physical blocks used {phys_paged} vs separate copies of everything {2*len(pg.tables['A1'])}")

print("\n  Contiguous max-length reservation vs paged allocation (random request lengths, my assumptions)")
MAXLEN, BLK, POOL = 2048, 16, 15728  # POOL = token slots in 12 GiB for OPT-13B
for lo, hi in [(64, 512), (64, 1024), (256, 2048)]:
    lens = rng.integers(lo, hi + 1, size=20000)
    mean_len = lens.mean()
    # contiguous: each request reserves MAXLEN slots; memory efficiency = used/reserved
    contig_eff = mean_len / MAXLEN
    paged_slots = np.ceil(lens / BLK) * BLK
    paged_eff = lens.sum() / paged_slots.sum()
    n_contig = POOL // MAXLEN
    n_paged = int(POOL // paged_slots.mean())
    print(f"  lengths U[{lo},{hi}]: contiguous uses {contig_eff:5.1%} of reserved slots, paged uses {paged_eff:5.1%} "
          f"-> batch fits {n_contig} vs {n_paged} requests (x{n_paged/n_contig:.1f})")
print(f"  paged waste bound: at most B-1 = {BLK-1} slots per request (inside the last block)")
