"""
Chapter 68 companion script: Test-time compute scaling
(arXiv 2408.03314 Snell et al.; arXiv 2501.19393 s1 / Muennighoff et al.)

All "models" here are TOYS with parameters chosen by me. They reproduce the logic of the papers
(best-of-N, majority vote, PRM beam search, difficulty bins, budget forcing), not their benchmark numbers.

 1) pass@k and the unbiased estimator (Chapter 41)
 2) Majority vote: when it works even if p < 1/2, and when it fails
 3) Best-of-N with a noisy verifier: diminishing returns; winner's curse closed form (Chapter 27)
 4) Heavy-tailed verifier errors: accuracy can go DOWN with N (reward hacking)
 5) PRM search toy: best-of-N vs beam search vs lookahead, per generation budget
 6) Compute-optimal allocation: difficulty bins from pass@1 (oracle) vs verifier score (predicted)
 7) FLOPs exchange rate: M + 3 (Dpre/Dinf)(M-1)
 8) Budget forcing loop (s1): max forcing, min forcing with "Wait", Control / Scaling metrics,
    and the rejection-sampling inverse-scaling effect
"""
import numpy as np
from math import comb, sqrt, log

rng = np.random.default_rng(68)

# ------------------------------------------------------------------ 1) pass@k
print("=== Part 1: pass@k ===")
def pass_at_k(n, c, k):
    return 1.0 - comb(n - c, k) / comb(n, k)
print("n=20, c=5:  pass@1=%.4f  pass@5=%.4f  pass@10=%.4f" % (pass_at_k(20, 5, 1), pass_at_k(20, 5, 5), pass_at_k(20, 5, 10)))
print("naive 1-(1-c/n)^k: pass@5=%.4f pass@10=%.4f" % (1 - 0.75 ** 5, 1 - 0.75 ** 10))
for p in (0.05, 0.2, 0.5):
    print("p=%.2f  pass@k for k=1,4,16,64,256: %s" % (p, [round(1 - (1 - p) ** k, 4) for k in (1, 4, 16, 64, 256)]))
print("samples needed for pass@k >= 0.9 when p=0.05: k >= ln(0.1)/ln(0.95) = %.1f" % (log(0.1) / log(0.95)))

# ------------------------------------------------------------------ 2) majority vote
print("\n=== Part 2: majority vote ===")
def maj_binary(p, k):          # odd k, exact binomial
    return sum(comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))
for p in (0.4, 0.55, 0.7):
    print("two answers (right/wrong), p=%.2f  k=1,5,15,51: %s" % (p, [round(maj_binary(p, k), 4) for k in (1, 5, 15, 51)]))

def vote_sim(p_correct, n_wrong_values, k, trials=20000):
    """correct answer w.p. p_correct; otherwise a uniformly random one of n_wrong_values wrong answers; plurality wins (ties broken at random)."""
    wins = 0
    probs = np.r_[p_correct, np.full(n_wrong_values, (1 - p_correct) / n_wrong_values)]
    draws = rng.choice(len(probs), size=(trials, k), p=probs)
    counts = np.stack([(draws == a).sum(1) for a in range(len(probs))], 1) + rng.random((trials, len(probs))) * 0.5
    return (counts.argmax(1) == 0).mean()
for pc, nw in ((0.3, 1), (0.3, 20), (0.1, 20), (0.1, 5)):
    print("p_correct=%.2f, wrong answers spread over %2d values: majority of k=1,5,16,64 -> %s" %
          (pc, nw, [round(float(vote_sim(pc, nw, k)), 3) for k in (1, 5, 16, 64)]))

# ------------------------------------------------------------------ 3) BoN with noisy verifier
print("\n=== Part 3: best-of-N with a noisy verifier (each sample correct w.p. p) ===")
def bon_acc(p, N, sigma, trials=20000, mu=1.0, tail=None):
    """verifier score = mu*[correct] + noise. tail=(frac, boost): that fraction of samples get +boost (blind spot)."""
    correct = rng.random((trials, N)) < p
    score = mu * correct + sigma * rng.standard_normal((trials, N))
    if tail is not None:
        frac, boost = tail
        score = score + boost * (rng.random((trials, N)) < frac) * (~correct)
    return float(correct[np.arange(trials), score.argmax(1)].mean())
p = 0.2
Ns = (1, 4, 16, 64, 256)
print("p=0.2, mu=1.  columns N=%s" % (Ns,))
print("  oracle (pass@N)        :", [round(1 - (1 - p) ** n, 3) for n in Ns])
for sig in (0.0, 0.5, 1.0, 2.0):
    print("  verifier sigma=%.1f     :" % sig, [round(bon_acc(p, n, sig), 3) for n in Ns])
print("  random pick (=p)       :", [p] * len(Ns))

print("\nWinner's curse, continuous quality: true q~N(0,1), score r=q+e, e~N(0,s^2), pick argmax r")
print("  closed form: E[q | r] = r/(1+s^2)  so  E[q of winner] = E[max r]/(1+s^2)")
for s in (0.5, 1.0, 2.0):
    row = []
    for N in (4, 16, 64, 256):
        q = rng.standard_normal((20000, N)); r = q + s * rng.standard_normal((20000, N))
        w = r.argmax(1); idx = np.arange(20000)
        row.append((round(float(r[idx, w].mean()), 2), round(float(q[idx, w].mean()), 2), round(float(r[idx, w].mean()) / (1 + s * s), 2)))
    print("  s=%.1f  (mean score of winner, mean TRUE quality of winner, formula r/(1+s^2)) for N=4,16,64,256: %s" % (s, row))
print("  asymptote sqrt(2 ln N)/sqrt(1+s^2) at N=64, s=1: %.2f   (no noise: sqrt(2 ln 64) = %.2f)" % (sqrt(2 * log(64)) / sqrt(2), sqrt(2 * log(64))))

# ------------------------------------------------------------------ 4) heavy tails
print("\n=== Part 4: verifier blind spot -> accuracy falls with N (reward hacking) ===")
print("p=0.2, mu=1, sigma=0.5; 1% of WRONG samples get a +4 score bonus (a blind spot)")
print("  N        :", Ns)
print("  no blind :", [round(bon_acc(0.2, n, 0.5), 3) for n in Ns])
print("  blind    :", [round(bon_acc(0.2, n, 0.5, tail=(0.01, 4.0)), 3) for n in Ns])

# ------------------------------------------------------------------ 5) PRM search toy
print("\n=== Part 5: PRM search toy: S=4 steps, each step valid w.p. pi; correct iff all valid ===")
S = 4
BLIND = [0.0, 0.0]          # [fraction of INVALID prefixes the PRM wrongly loves, bonus]
def prm_score(valid, sigma):
    sc = valid.astype(float) + sigma * rng.standard_normal(valid.shape)
    if BLIND[0] > 0:
        sc = sc + BLIND[1] * (rng.random(valid.shape) < BLIND[0]) * (~valid)
    return sc

def run_bon(pi, N, sigma, trials):
    ok = 0
    for _ in range(trials):
        steps = rng.random((N, S)) < pi
        full = steps.all(1)
        sc = prm_score(full, sigma)                 # PRM score of the last step ~ whole-solution validity
        ok += full[sc.argmax()]
    return float(ok / trials)

def run_beam(pi, N, M, sigma, trials, k=0):
    """N beams, beam width M: keep top N/M prefixes, expand each with M proposals.
    k>0: lookahead, score a prefix by the PRM at the end of a k-step rollout (rollout steps valid w.p. pi)."""
    ok = 0
    for _ in range(trials):
        valid = np.ones(N, bool)                    # N initial candidates for step 1
        for s in range(S):
            v = valid & (rng.random(N) < pi)        # sample the next step for each prefix
            if k > 0:
                roll = v.copy()
                for _ in range(min(k, S - s - 1)):
                    roll = roll & (rng.random(N) < pi)
                sc = prm_score(roll, sigma)
            else:
                sc = prm_score(v, sigma)
            if s == S - 1:
                valid = v
                break
            keep = np.argsort(-sc)[: max(1, N // M)]
            valid = np.repeat(v[keep], M)[:N]       # M proposals from each kept prefix
            if valid.size < N:
                valid = np.r_[valid, np.zeros(N - valid.size, bool)]
        sc = prm_score(valid, sigma)                # final selection
        ok += valid[sc.argmax()]
    return float(ok / trials)

pi, sigma, trials = 0.55, 0.6, 600
print("pi=%.2f (single-sample success pi^S=%.3f), PRM noise sigma=%.1f" % (pi, pi ** S, sigma))
print("  generation budget N:       ", (4, 16, 64, 256))
print("  best-of-N (final score)   :", [round(run_bon(pi, n, sigma, trials), 3) for n in (4, 16, 64, 256)])
print("  beam search, M=4          :", [round(run_beam(pi, n, 4, sigma, trials), 3) for n in (4, 16, 64, 256)])
print("  lookahead k=1 (cost N*2)  :", [round(run_beam(pi, n, 4, sigma, trials, k=1), 3) for n in (4, 16, 64, 256)])
print("  equal COST (lookahead cost = N*(k+1)): lookahead k=1 at N=8 (cost 16) vs beam at N=16 (cost 16):",
      round(run_beam(pi, 8, 4, sigma, trials, k=1), 3), "vs", round(run_beam(pi, 16, 4, sigma, trials), 3))
print("  now give the PRM a blind spot: 3% of INVALID prefixes get +2 score")
BLIND[:] = [0.03, 2.0]
print("  best-of-N (final score)   :", [round(run_bon(pi, n, sigma, trials), 3) for n in (4, 16, 64, 256)])
print("  beam search, M=4          :", [round(run_beam(pi, n, 4, sigma, trials), 3) for n in (4, 16, 64, 256)])
BLIND[:] = [0.0, 0.0]

# ------------------------------------------------------------------ 6) compute-optimal by difficulty
print("\n=== Part 6: difficulty bins -> compute-optimal choice per bin (toy question set) ===")
Q = 4000
pq = rng.beta(0.6, 1.0, Q)                 # true per-question pass@1
NS = 2048
p_hat = rng.binomial(NS, pq) / NS         # oracle difficulty: pass@1 from 2048 samples
# predicted difficulty: average verifier score over the same 2048 samples (mu=1, sigma=1 noise)
pred = pq * 1.0 + rng.standard_normal(Q) * (1.0 / sqrt(NS))
def bins(x):
    edges = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    return np.digitize(x, edges)
b_or, b_pr = bins(p_hat), bins(pred)
print("fraction of questions in the same bin under oracle vs predicted difficulty: %.3f" % (b_or == b_pr).mean())
Nb = 16
def strat_vote(p_, k, nw=15):
    probs = np.r_[p_, np.full(nw, (1 - p_) / nw)]
    d = rng.choice(len(probs), size=k, p=probs)
    c = np.bincount(d, minlength=len(probs)) + rng.random(len(probs)) * 0.5
    return c.argmax() == 0
def strat_bon(p_, k, sig=1.0):
    corr = rng.random(k) < p_
    sc = 1.0 * corr + sig * rng.standard_normal(k)
    return corr[sc.argmax()]
res = np.zeros((5, 3)); cnt = np.zeros(5)
for i in range(Q):
    b = b_or[i]; cnt[b] += 1
    res[b, 0] += rng.random() < pq[i]
    res[b, 1] += strat_vote(pq[i], Nb)
    res[b, 2] += strat_bon(pq[i], Nb)
res /= cnt[:, None]
print("accuracy per oracle-difficulty bin (0=easiest ... 4=hardest), budget N=%d" % Nb)
print("  bin  mean pass@1   single   majority   BoN(noisy verifier)   best strategy")
names = ["single", "majority", "BoN"]
for b in range(5):
    print("  %d     %.3f        %.3f    %.3f      %.3f                 %s" % (b, pq[b_or == b].mean(), res[b, 0], res[b, 1], res[b, 2], names[res[b].argmax()]))
best_fixed = max(((res[:, j] * cnt).sum() / Q, names[j]) for j in range(3))
comp_opt = (res.max(1) * cnt).sum() / Q
print("overall accuracy: best single fixed strategy = %.3f (%s); compute-optimal (best per bin) = %.3f" % (best_fixed[0], best_fixed[1], comp_opt))
print("(per-bin argmax is picked on the same sample here, so it is slightly optimistic; the paper uses 2-fold cross-validation)")

# ------------------------------------------------------------------ 7) FLOPs exchange
print("\n=== Part 7: FLOPs exchange rate (Snell et al. Section 7) ===")
print("X=6*N*Dpre, Y=2*N*Dinf. Scale params by M: both X and Y scale by M. Small model needs inference multiplier")
print("  k = M + 3 (Dpre/Dinf)(M-1) = M + 3 (M-1)/R,  R = Dinf/Dpre")
M = 14
for R in (0.16, 0.79, 22):
    k = M + 3 * (M - 1) / R
    print("  M=14, R=%-5s -> k = %.2f x the small model's greedy inference compute" % (R, k))
# direct check with arbitrary numbers
N_, Dpre, R = 1.0e9, 1.0e12, 0.79
X, Y = 6 * N_ * Dpre, 2 * N_ * R * Dpre
k = M + 3 * (M - 1) / R
print("  check: X + k*Y = %.4e  vs  M*(X+Y) = %.4e" % (X + k * Y, M * (X + Y)))

# ------------------------------------------------------------------ 8) budget forcing
print("\n=== Part 8: budget forcing (s1) ===")
END = "<end_think>"
def toy_thinker(state):
    """Toy 'model': thinks in chunks of ~tokens; each step emits some tokens and may want to stop (emit END)."""
    n_tok = int(rng.integers(150, 450))
    stop = rng.random() < state["stop_p"]
    return n_tok, stop

def budget_forced_decode(min_tokens, max_tokens, p_stop=0.25, wait_str="Wait"):
    """Algorithm of Section 3.1: enforce a max by appending the end-of-thinking delimiter,
    enforce a min by suppressing the delimiter and appending 'Wait'."""
    used, waits, trace = 0, 0, []
    state = {"stop_p": p_stop}
    while True:
        n_tok, wants_stop = toy_thinker(state)
        if used + n_tok >= max_tokens:                 # (I) max: cut and force the answer
            used = max_tokens
            trace.append("[forced %s + 'Final Answer:']" % END)
            return used, waits, trace, "forced_stop"
        used += n_tok
        if wants_stop:
            if used < min_tokens:                      # (II) min: suppress delimiter, append Wait
                waits += 1; trace.append(wait_str); state["stop_p"] = p_stop
                continue
            trace.append(END)
            return used, waits, trace, "natural_stop"
        trace.append("..")
for mn, mx in ((0, 1000), (0, 2000), (3000, 6000), (6000, 9000)):
    u, w, tr, why = budget_forced_decode(mn, mx)
    print("  min=%-5d max=%-5d -> thinking tokens used=%d, Waits=%d, ended by: %s  (min<=used<=max: %s)" % (mn, mx, u, w, why, mn <= u <= mx or why == "forced_stop"))

# Control metric: with forcing max, thinking length is always <= max. Without it (just asked in prompt) it is not.
maxes = [1000, 2000, 4000, 8000]
ctrl_bf = np.mean([budget_forced_decode(0, m)[0] <= m for m in maxes for _ in range(200)])
def prompt_only_length(m):         # model cannot count: length ~ lognormal, only loosely related to target
    return float(rng.lognormal(np.log(m), 0.7))
ctrl_prompt = np.mean([prompt_only_length(m) <= m for m in maxes for _ in range(200)])
print("  Control (fraction of runs with tokens <= a_max): budget forcing = %.2f, prompt-only toy = %.2f" % (ctrl_bf, ctrl_prompt))

# accuracy vs number of Waits: toy self-correction model
def acc_with_waits(nw, a0=0.50, fix0=0.12, decay=0.6, brk=0.01, trials=40000):
    ok = rng.random(trials) < a0
    f = fix0
    for _ in range(nw):
        fixed = (~ok) & (rng.random(trials) < f)
        broke = ok & (rng.random(trials) < brk)
        ok = (ok | fixed) & ~broke
        f *= decay
    return ok.mean()
tok_per_wait = 1500
pts = [(1000 + tok_per_wait * w, acc_with_waits(w)) for w in range(0, 7)]
print("  toy accuracy vs forced Waits (x = thinking tokens, each Wait ~%d extra tokens):" % tok_per_wait)
for x, y in pts:
    print("     tokens=%5d  accuracy=%.3f" % (x, y))
xs = np.array([x for x, _ in pts]); ys = np.array([y for _, y in pts])
slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(len(xs)) if j > i]
print("  Scaling metric (mean pairwise slope, paper Eq.2) = %.3e accuracy per token = %.2f percentage points per 1000 tokens" % (np.mean(slopes), 100 * 1000 * np.mean(slopes)))
print("  Performance metric (paper Eq.3) = max f = %.3f" % ys.max())

# Rejection sampling inverse scaling
print("\n  Rejection sampling toy: wrong answers tend to be LONGER (backtracking). Accept only if length <= L.")
Ls = rng.lognormal(0, 0, 1)  # warm-up
n = 400000
correct = rng.random(n) < 0.5
length = np.where(correct, rng.lognormal(np.log(3500), 0.5, n), rng.lognormal(np.log(7000), 0.5, n))
print("  unconditional accuracy: %.3f" % correct.mean())
for L in (3500, 5000, 8000, 16000):
    m = length <= L
    print("   L=%5d: accept rate=%.3f (avg tries=%.1f)  accuracy among accepted=%.3f" % (L, m.mean(), 1 / m.mean(), correct[m].mean()))
print("  -> a LOOSER cap gives LOWER accuracy: inverse scaling, as the paper reports for its rejection-sampling baseline")
print("\nDone.")
