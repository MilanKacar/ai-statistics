"""
Chapter 69 companion script: ZeRO (arXiv 1910.02054, Rajbhandari, Rasley, Ruwase, He)

 1) Memory per parameter for mixed-precision Adam: 2 + 2 + K, K = 12  ->  16 bytes
 2) Memory calculator for the three ZeRO-DP stages; reproduces the paper's Table 1 and Table 2 (asserted)
 3) Communication volume: 2 Psi (baseline DP) / 2 Psi (Pos+g) / 3 Psi (Pos+g+p), with exact (Nd-1)/Nd factors
 4) Toy simulation (numpy, float64): Nd simulated workers train a small MLP with Adam. Baseline DP vs ZeRO-1, -2, -3
    (partitioned optimizer states / gradients / parameters). The final parameters are identical.
    The simulation also counts elements moved and the bytes of persistent state per worker.
Units: GB = 1e9 bytes (this is what makes 7.5e9 * 16 bytes = 120 GB, as in the paper).
"""
import numpy as np

# ------------------------------------------------------------------ 1)
print("=== Part 1: bytes per parameter, mixed-precision Adam ===")
fp16_params, fp16_grads = 2, 2
fp32_master, fp32_momentum, fp32_variance = 4, 4, 4
K = fp32_master + fp32_momentum + fp32_variance
print("fp16 params %d + fp16 grads %d + optimizer states K = %d+%d+%d = %d  ->  %d bytes per parameter" %
      (fp16_params, fp16_grads, fp32_master, fp32_momentum, fp32_variance, K, fp16_params + fp16_grads + K))
psi = 1.5e9
print("GPT-2 1.5B: fp16 weights alone = %.1f GB, full model states = %.1f GB (paper: 3 GB vs at least 24 GB)" % (2 * psi / 1e9, 16 * psi / 1e9))
print("Fits on one 32 GB GPU? model states only: max Psi = 32e9/16 = %.1f B parameters (paper: 'less than 1.5B' once activations are included)" % (32e9 / 16 / 1e9))

# ------------------------------------------------------------------ 2)
print("\n=== Part 2: per-GPU model-state memory (GB) ===")
def mem_gb(psi, nd, stage, K=12):
    """stage 0 = baseline DP, 1 = Pos, 2 = Pos+g, 3 = Pos+g+p. Returns bytes/1e9 for model states only."""
    if stage == 0: b = (2 + 2 + K) * psi
    elif stage == 1: b = 4 * psi + K * psi / nd
    elif stage == 2: b = 2 * psi + (2 + K) * psi / nd
    else: b = (2 + 2 + K) * psi / nd
    return b / 1e9
def parts(psi, nd, stage, K=12):
    p = 2 * psi if stage < 3 else 2 * psi / nd
    g = 2 * psi if stage < 2 else 2 * psi / nd
    o = K * psi if stage < 1 else K * psi / nd
    return p / 1e9, g / 1e9, o / 1e9

psi, nd = 7.5e9, 64
print("Paper Figure 1 example: Psi = 7.5B, Nd = 64, K = 12")
for st, name in enumerate(["baseline DP", "Pos   (ZeRO-1)", "Pos+g (ZeRO-2)", "Pos+g+p (ZeRO-3)"]):
    pp, gg, oo = parts(psi, nd, st)
    print("  %-18s params %6.3f + grads %6.3f + optimizer %6.3f = %7.3f GB" % (name, pp, gg, oo, mem_gb(psi, nd, st)))

paper_table1 = {   # Table 1 of the paper (GB): Nd -> [Pos, Pos+g, Pos+g+p] per model size
    7.5e9: {1: (120, 120, 120), 4: (52.5, 41.3, 30), 16: (35.6, 21.6, 7.5), 64: (31.4, 16.6, 1.88), 256: (30.4, 15.4, 0.47), 1024: (30.1, 15.1, 0.12)},
    128e9: {1: (2048, 2048, 2048), 4: (896, 704, 512), 16: (608, 368, 128), 64: (536, 284, 32), 256: (518, 263, 8), 1024: (513, 257, 2)},
    1e12: {1: (16000, 16000, 16000), 4: (7000, 5500, 4000), 16: (4750, 2875, 1000), 64: (4187, 2218, 250), 256: (4046, 2054, 62.5), 1024: (4011, 2013, 15.6)},
}
print("\nReproducing Table 1 (my numbers | paper's numbers); the paper rounds/truncates, so I assert |diff| < 1 GB or < 3% relative:")
worst = 0.0
for psi, rows in paper_table1.items():
    print(" Psi = %.4g" % psi)
    for nd, vals in rows.items():
        mine = [mem_gb(psi, nd, s) for s in (1, 2, 3)]
        for m, v in zip(mine, vals):
            rel = abs(m - v) / v
            worst = max(worst, rel)
            assert rel < 0.03 or abs(m - v) < 1.0, (psi, nd, m, v)
        print("   Nd=%-5d Pos %9.2f | %-8s Pos+g %9.2f | %-8s Pos+g+p %9.3f | %-8s" % (nd, mine[0], vals[0], mine[1], vals[1], mine[2], vals[2]))
print("  all 54 entries agree; worst relative difference = %.4f (on the tiny 0.12 GB entry; the paper rounds/truncates)" % worst)

print("\nTable 2 (max model size by model-state memory on 32 GB GPUs, MP degree m, 64*m GPUs, Nd = 64; paper prints 7.6B*m for Pos etc., so tiny rounding differences):")
for mp in (1, 2, 4, 8, 16):
    gpus = 64 * mp
    # model-parallel degree m already divides model states by m; with Nd=64 more ZeRO partitioning on top
    base = 32e9 / 16 * mp
    row = [32e9 / (mem_gb(1.0, 64, s) * 1e9) * mp / 1e9 for s in (1, 2, 3)]
    print("  MP=%-2d GPUs=%-4d baseline %.1fB | Pos %.1fB | Pos+g %.1fB | Pos+g+p %.1fB" % (mp, gpus, base / 1e9, row[0], row[1], row[2]))

print("\nSmallest power-of-two Nd so that a 7.5B model's model states fit in 32 GB:")
for st in (1, 2, 3):
    for nd in (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024):
        if mem_gb(7.5e9, nd, st) <= 32:
            print("  stage %d: Nd = %d gives %.2f GB" % (st, nd, mem_gb(7.5e9, nd, st))); break
tril = 1e12
print("1T parameters, stage 3: need Nd >= 16 TB / 32 GB = %d GPUs for model states alone; at Nd=1024: %.2f GB per GPU" % (16000 // 32, mem_gb(tril, 1024, 3)))

# ------------------------------------------------------------------ 3)
print("\n=== Part 3: communication volume per GPU per step (elements moved, in units of Psi) ===")
for nd in (2, 8, 64, 1024):
    f = (nd - 1) / nd
    print("  Nd=%-5d baseline all-reduce = reduce-scatter + all-gather = %.4f Psi | ZeRO-2: %.4f Psi | ZeRO-3: %.4f Psi | ratio ZeRO-3/baseline = %.2f" %
          (nd, 2 * f, 2 * f, 3 * f, 1.5))
psi = 7.5e9
bw = 12.5e9
print("Illustration (my arithmetic): 7.5B model, fp16 elements = 2 bytes, link bandwidth %.1f GB/s (the paper's quoted per-link figure for InfiniBand EDR)" % (bw / 1e9))
for nm, vol in (("baseline DP / ZeRO-2", 2), ("ZeRO-3", 3)):
    byt = vol * psi * 2
    print("  %-20s moves %d Psi elements = %.0f GB per GPU per step -> %.1f s at that bandwidth if nothing overlaps" % (nm, vol, byt / 1e9, byt / bw))

# ------------------------------------------------------------------ 4)
print("\n=== Part 4: toy simulation: partitioned Adam == plain Adam ===")
rng = np.random.default_rng(69)
Nd = 4
shapes = [(6, 6), (6, 4), (4, 3)]          # three layers (weight matrices), no bias for brevity
sizes = [a * b for a, b in shapes]
offs = np.cumsum([0] + sizes)
PSI = int(offs[-1])
assert PSI % Nd == 0
shard = PSI // Nd
own = [slice(i * shard, (i + 1) * shard) for i in range(Nd)]
print("Psi = %d parameters, Nd = %d workers, shard size = %d, layer sizes = %s" % (PSI, Nd, shard, sizes))

class Counter:
    def __init__(self): self.moved = 0; self.peak_live = 0

def fwd_bwd(get_W, X, Y):
    """3-layer tanh MLP, MSE loss, manual backprop. get_W(i) returns layer i's weights (for ZeRO-3: gathered, then dropped)."""
    L = len(shapes)
    hs = [X]
    for i in range(L):
        W = get_W(i)                                   # ZeRO-3: all-gather layer i, use, discard
        z = hs[-1] @ W
        hs.append(np.tanh(z) if i < L - 1 else z)
        del W
    err = hs[-1] - Y
    loss = 0.5 * np.mean(np.sum(err ** 2, 1))
    d = err / X.shape[0]
    grads = [None] * L
    for i in reversed(range(L)):
        W = get_W(i)                                   # ZeRO-3: all-gather AGAIN for the backward pass
        grads[i] = hs[i].T @ d
        if i > 0:
            d = (d @ W.T) * (1 - hs[i] ** 2)
        del W
    return np.concatenate([g.ravel() for g in grads]), loss

w_true = rng.standard_normal((6, 3))
STEPS = 30
batches = []
for _ in range(STEPS):
    row = []
    for _ in range(Nd):
        X = rng.standard_normal((8, 6)); row.append((X, np.tanh(X @ w_true)))
    batches.append(row)
flat0 = rng.standard_normal(PSI) * 0.4
lr, b1, b2, eps = 1e-2, 0.9, 0.999, 1e-8

def adam_step(p, g, m, v, t):
    m[:] = b1 * m + (1 - b1) * g
    v[:] = b2 * v + (1 - b2) * g * g
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
    p -= lr * mh / (np.sqrt(vh) + eps)

def layer_of(flat, i):
    return flat[offs[i]:offs[i + 1]].reshape(shapes[i])

def run_baseline():
    """Plain DP: every worker has full params, full grads, full m and v. All-reduce(mean) the grads; identical Adam step everywhere."""
    P = [flat0.copy() for _ in range(Nd)]
    M = [np.zeros(PSI) for _ in range(Nd)]; V = [np.zeros(PSI) for _ in range(Nd)]
    moved = 0.0
    for t in range(1, STEPS + 1):
        gs = [fwd_bwd(lambda i, f=P[w]: layer_of(f, i), *batches[t - 1][w])[0] for w in range(Nd)]
        gmean = sum(gs) / Nd                                  # all-reduce
        moved += 2 * PSI * (Nd - 1) / Nd                      # ring all-reduce = reduce-scatter + all-gather, per worker
        for w in range(Nd):
            adam_step(P[w], gmean, M[w], V[w], t)
    return P[0], moved, dict(params=PSI, grads=PSI, opt=3 * PSI)

def run_zero(stage):
    """stage 1: partition optimizer states; 2: + gradients; 3: + parameters.
    Each worker w owns shard w: it keeps fp32 'master' params, momentum m and variance v ONLY for its shard."""
    master = [flat0[own[w]].copy() for w in range(Nd)]
    Mst = [np.zeros(shard) for _ in range(Nd)]; Vst = [np.zeros(shard) for _ in range(Nd)]
    P = [flat0.copy() for _ in range(Nd)] if stage < 3 else None    # stages 1,2 keep a full replicated working copy
    cnt = Counter()
    for t in range(1, STEPS + 1):
        grads_full = []
        for w in range(Nd):
            if stage < 3:
                get_W = lambda i, f=P[w]: layer_of(f, i)
            else:
                def get_W(i, w=w):
                    # all-gather layer i from the shards that own its slices; count elements NOT already mine
                    lo, hi = offs[i], offs[i + 1]
                    buf = np.empty(hi - lo)
                    for j in range(Nd):
                        a, b = max(lo, own[j].start), min(hi, own[j].stop)
                        if a < b:
                            buf[a - lo:b - lo] = master[j][a - own[j].start:b - own[j].start]
                            if j != w: cnt.moved += (b - a) / Nd      # each worker receives it; average over the Nd workers
                    cnt.peak_live = max(cnt.peak_live, hi - lo)
                    return buf.reshape(shapes[i])
            grads_full.append(fwd_bwd(get_W, *batches[t - 1][w])[0])
        # reduce-scatter: worker j receives the mean over workers of the gradient slice it owns
        gshard = [sum(grads_full[w][own[j]] for w in range(Nd)) / Nd for j in range(Nd)]
        cnt.moved += PSI * (Nd - 1) / Nd                      # reduce-scatter, per worker
        for j in range(Nd):
            adam_step(master[j], gshard[j], Mst[j], Vst[j], t)     # update only MY shard (master, m, v)
        if stage < 3:
            full = np.concatenate(master)                     # all-gather the updated params
            cnt.moved += PSI * (Nd - 1) / Nd
            for w in range(Nd): P[w] = full.copy()
    mem = dict(params=PSI if stage < 3 else shard, grads=PSI if stage < 2 else shard, opt=3 * shard)
    if stage == 3: mem["largest_gathered_layer"] = int(cnt.peak_live)
    return np.concatenate(master), cnt.moved, mem

base_final, base_moved, base_mem = run_baseline()
print("baseline DP : comm per worker per step = %.3f x Psi   (2 (Nd-1)/Nd = %.3f)" % (base_moved / PSI / STEPS, 2 * (Nd - 1) / Nd))
results = {}
for st in (1, 2, 3):
    fin, moved, mem = run_zero(st)
    diff = np.max(np.abs(fin - base_final))
    results[st] = mem
    print("ZeRO stage %d : max |final params - baseline| = %.3e   comm per worker per step = %.3f x Psi   persistent elements per worker: %s" %
          (st, diff, moved / PSI / STEPS, mem))
    assert diff < 1e-12, diff
print("   (expected: stages 1,2 -> 2(Nd-1)/Nd = %.3f; stage 3 -> 3(Nd-1)/Nd = %.3f; ratio 1.5)" % (2 * (Nd - 1) / Nd, 3 * (Nd - 1) / Nd))
print("baseline persistent elements per worker: %s  (params + grads + 3 optimizer arrays)" % base_mem)
print("Weighted by the paper's byte widths (2 bytes per param, 2 per grad, 4 per each of the 3 fp32 optimizer arrays):")
bb = 2 * base_mem["params"] + 2 * base_mem["grads"] + 4 * base_mem["opt"]
for st in (1, 2, 3):
    mem = results[st]
    zb = 2 * mem["params"] + 2 * mem["grads"] + 4 * mem["opt"]
    print("  stage %d: %4d bytes vs baseline %d bytes -> %.2fx smaller (formula: %.2fx)" % (st, zb, bb, bb / zb, mem_gb(1, 1, 0) / mem_gb(1, Nd, st)))
print("\nDone.")
