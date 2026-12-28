"""
Chapter 64 companion script: Switch Transformer routing + Mixtral top-2 MoE

Switch Transformer (arXiv 2101.03961):
  p_i(x) = softmax(W_r x)_i                                  (eq 1)
  y = p_i(x) E_i(x)  for i = argmax p(x)  (top-1, "switch")  (eq 2 with k=1)
  expert capacity = (tokens per batch / number of experts) * capacity factor   (eq 3)
  loss_aux = alpha * N * sum_i f_i P_i                       (eq 4-6)
Mixtral (arXiv 2401.04088):
  y = sum_i Softmax(Top2(x W_g))_i * SwiGLU_i(x)             (Section 2.1)

Parts: 1) hand example   2) aux loss minimum   3) toy router, capacity and dropped tokens
       4) Mixtral top-2 layer + equivalence checks   5) Mixtral parameter counts
Headless; numpy only; runs in a couple of seconds.
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def aux_loss(P_tok, alpha=1.0):
    """Switch eq 4-6. P_tok: (T,N) router probabilities. Returns loss, f, P."""
    T, N = P_tok.shape
    f = np.bincount(P_tok.argmax(1), minlength=N) / T
    P = P_tok.mean(0)
    return alpha * N * float(f @ P), f, P


def dispatch(assign, N, capacity):
    """Keep the first `capacity` tokens (in arrival order) sent to each expert; return kept mask."""
    kept = np.zeros(len(assign), bool)
    count = np.zeros(N, int)
    for t, e in enumerate(assign):
        if count[e] < capacity:
            kept[t] = True
            count[e] += 1
    return kept


print("=" * 70)
print("1) Hand example: 8 tokens, 4 experts (Chapter 64 worked example)")
tokens = ["the", "cat", "sat", "on", "the", "mat", "and", "purred"]
logits = np.array([[2.0, 0.5, 0.0, 0.0],
                   [1.5, 1.0, 0.0, 0.0],
                   [2.5, 0.0, 0.5, 0.0],
                   [0.0, 2.0, 0.5, 0.0],
                   [1.8, 0.2, 0.0, 0.0],
                   [0.5, 0.0, 2.0, 0.5],
                   [2.2, 0.0, 0.0, 0.3],
                   [0.0, 0.0, 0.3, 2.4]])
p = softmax(logits)
assign = p.argmax(1)
T, N = p.shape
for t in range(T):
    print("  %-7s p=%s -> expert %d (gate %.3f)" % (tokens[t], p[t], assign[t], p[t, assign[t]]))
loss, f, P = aux_loss(p, alpha=0.01)
print("  f =", f, " (fraction of tokens dispatched)")
print("  P =", P, " (mean router probability)")
print("  sum f_i P_i = %.4f   N*sum = %.4f   aux loss (alpha=0.01) = %.5f" % (f @ P, N * (f @ P), loss))
print("  uniform routing would give f=P=1/4, N*sum f P = %.4f" % (N * N * (1 / N) * (1 / N)))
for cf in (1.0, 1.5, 2.0):
    cap = int(T / N * cf)
    kept = dispatch(assign, N, cap)
    print("  capacity factor %.1f -> capacity %d per expert, dropped %d of %d tokens: %s"
          % (cf, cap, (~kept).sum(), T, [tokens[i] for i in np.where(~kept)[0]]))
    slots = N * cap
    print("      total slots %d, used %d (padding/wasted slots %d)" % (slots, kept.sum(), slots - kept.sum()))

print("=" * 70)
print("2) Is the auxiliary loss minimal at uniform routing?")
# (a) the paper's idealised statement: if f = P then N*sum P_i^2 >= 1 with equality iff uniform
for N_ in (4, 8, 64):
    worst = min(N_ * np.sum(q ** 2) for q in rng.dirichlet(np.ones(N_) * 0.5, size=20000))
    print("  N=%d: min over 20000 random P of N*sum P^2 = %.4f ; at uniform = %.4f" %
          (N_, worst, N_ * np.sum((np.ones(N_) / N_) ** 2)))
# (b) f treated as a constant, the gradient wrt P_i is alpha*N*f_i: probability mass flows to the LEAST loaded expert
f_const = np.array([0.5, 0.3, 0.15, 0.05])
print("  f =", f_const, " gradient wrt P (alpha*N=1):", f_const, "-> lowest gradient on the emptiest expert")
# (c) honest caveat with hard argmax f: a hand-built case where the value goes below 1
a = 0.75
fa = np.array([a, 1 - a]); Pa = np.array([a / 2, 1 - a / 2])   # tokens sent to expert 1 are 50/50, others fully confident
print("  caveat N=2: f=%s P=%s -> N*sum f P = %.4f (< 1, loss at uniform), so 'minimum at uniform' is the idealised f=P statement"
      % (fa, Pa, 2 * (fa @ Pa)))

print("=" * 70)
print("3) Toy router on 4096 tokens, 16 experts: skewed router, capacity factor, aux-loss training")
T, N, d = 4096, 16, 32
X = rng.normal(size=(T, d))
W = rng.normal(size=(d, N)) * 0.35
skew = np.linspace(1.6, -1.6, N)       # some experts are systematically more attractive
b = skew.copy()                         # a trainable router bias in this toy


def report(b, tag):
    p = softmax(X @ W + b)
    loss, f, P = aux_loss(p, alpha=1.0)
    out = ["%s: N*sum fP = %.3f, max f = %.3f (uniform 1/N = %.3f)" % (tag, loss, f.max(), 1 / N)]
    for cf in (1.0, 1.25, 2.0):
        cap = int(T / N * cf)
        kept = dispatch(p.argmax(1), N, cap)
        out.append("   CF %.2f: capacity %d, dropped %d (%.1f%%)" % (cf, cap, (~kept).sum(), 100 * (~kept).mean()))
    print("\n".join(out))
    return loss


l0 = report(b, "before")
for step in range(400):
    p = softmax(X @ W + b)
    _, f, P = aux_loss(p)
    # d(loss)/d logit_j(x) = (N/T) p_j (f_j - sum_i f_i p_i)  [f is a constant: argmax is not differentiable]
    g_logit = (N / T) * p * (f[None, :] - (p * f[None, :]).sum(1, keepdims=True))
    b = b - 20.0 * g_logit.sum(0)
l1 = report(b, "after 400 gradient steps on the bias")
assert l1 < l0

print("=" * 70)
print("4) Mixtral top-2 layer (toy sizes) and equivalence checks")
d, dh, n, K = 8, 16, 8, 2
Wg = rng.normal(size=(d, n))
Wa, Wb, Wc = (rng.normal(size=(n, d, dh)) * 0.3, rng.normal(size=(n, d, dh)) * 0.3, rng.normal(size=(n, dh, d)) * 0.3)
silu = lambda z: z / (1 + np.exp(-z))


def swiglu(i, x):
    return (silu(x @ Wa[i]) * (x @ Wb[i])) @ Wc[i]


def moe_layer(x, K):
    out = np.zeros_like(x)
    for t in range(len(x)):
        l = x[t] @ Wg
        top = np.argsort(-l)[:K]
        g = softmax(l[top])                     # softmax over the K kept logits only
        out[t] = sum(g[j] * swiglu(top[j], x[t]) for j in range(K))
    return out


x = rng.normal(size=(5, d))
y2 = moe_layer(x, 2)
# check A: softmax over top-2 logits == renormalised full softmax restricted to the top 2
l = x[0] @ Wg
top = np.argsort(-l)[:2]
full = softmax(l)
print("  token 0: top-2 experts", top, "logits", l[top])
print("  softmax over top-2 logits      :", softmax(l[top]))
print("  full softmax restricted+renorm :", full[top] / full[top].sum())
assert np.allclose(softmax(l[top]), full[top] / full[top].sum())
# check B: K = n recovers the dense softmax-weighted mixture of all experts
yK = moe_layer(x, n)
dense = np.array([sum(softmax(xt @ Wg)[i] * swiglu(i, xt) for i in range(n)) for xt in x])
print("  K=n versus dense mixture: max difference %.2e" % np.abs(yK - dense).max())
assert np.allclose(yK, dense)
# check C: the number of expert evaluations
print("  expert evaluations for 5 tokens: top-2 = %d, dense = %d" % (5 * 2, 5 * n))
# gate example from the chapter
lg = np.array([2.1, -0.3, 0.4, 3.0, 0.0, -1.0, 1.2, 0.1])
t2 = np.argsort(-lg)[:2]
print("  chapter example logits", lg, "-> experts", t2, "gates", softmax(lg[t2]))

print("=" * 70)
print("5) Mixtral 8x7B parameter arithmetic (Table 1 of the paper; the arithmetic is mine)")
dim, L, hd, hid, nh, nkv, vocab, E, k = 4096, 32, 128, 14336, 32, 8, 32000, 8, 2
expert = 3 * dim * hid
attn = dim * nh * hd + 2 * dim * nkv * hd + nh * hd * dim
router = dim * E
emb = 2 * vocab * dim
total = L * (E * expert + attn + router) + emb
active = L * (k * expert + attn + router) + emb
print("  one SwiGLU expert: 3*%d*%d = %s params" % (dim, hid, format(expert, ",")))
print("  attention per layer (GQA 32 q heads, 8 kv heads): %s" % format(attn, ","))
print("  total  = %.2fB (paper: 47B)   active = %.2fB (paper: 13B)" % (total / 1e9, active / 1e9))
print("  active/total = %.1f%%;  Llama 2 70B / Mixtral active = %.1fx (paper says 5x fewer active)" % (100 * active / total, 70e9 / active))
print("  bf16 weights: total %.1f GB must sit in memory, but only active %.1f GB of weights are read per token at batch 1"
      % (total * 2 / 1e9, active * 2 / 1e9))

print("=" * 70)
print("6) Switch real-scale capacity arithmetic")
tokens_per_batch, experts = 65536, 128   # tokens_per_batch is my own illustrative number; 128 experts is Switch-Base (Table 9)
for cf in (1.0, 1.25, 2.0):
    cap = tokens_per_batch / experts * cf
    print("  CF %.2f: capacity = %d/%d*%.2f = %.0f tokens per expert, total slots %.0f (%.0f%% extra over perfect balance)"
          % (cf, tokens_per_batch, experts, cf, cap, cap * experts, 100 * (cf - 1)))
print("  top-2 needs 2*T slots at CF=1 versus T for top-1 (same CF): capacity halves for Switch")
print("  Switch-C (Table 9): 1571B parameters, 890B FLOPs/seq vs T5-XXL 11B and 6.3T: params x%.0f, FLOPs x%.2f"
      % (1571 / 11, 0.890 / 6.3))
