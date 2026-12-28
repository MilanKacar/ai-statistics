"""
Chapter 48 companion script: Game Theory for Quant Interviews and AI

Verifies every worked number in the chapter: dominance and Nash equilibria,
mixed strategies by indifference, minimax via linear programming, the bluff/call
toy poker game and Kuhn poker (value -1/18), first/second price auctions,
winner's curse, Rubinstein bargaining, Glosten-Milgrom spreads, the repeated
prisoner's dilemma threshold, Hawk-Dove replicator dynamics, GAN-style
minimax dynamics and a Goodhart (best-of-n) experiment.
Headless (Agg), saves only to /tmp, finishes in a few seconds.
"""
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog

rng = np.random.default_rng(seed=48)

def header(s):
    print(f"\n--- {s} ---")

# 1) Dominance and pure Nash equilibria (prisoner's dilemma)
header("1. Prisoner's dilemma: dominance and pure Nash equilibria")
A = np.array([[3, 0], [5, 1]])      # row player payoffs (C, D)
B = A.T                              # symmetric game: column player payoffs
def pure_nash(A, B):
    out = []
    for i, j in itertools.product(range(A.shape[0]), range(A.shape[1])):
        if A[i, j] >= A[:, j].max() and B[i, j] >= B[i, :].max():
            out.append((i, j))
    return out
print("Pure Nash (0=C, 1=D):", pure_nash(A, B), "payoff", A[1, 1], "vs cooperative", A[0, 0])

# 2) Mixed Nash by indifference (battle of the sexes)
header("2. Battle of the sexes: mixed equilibrium by indifference")
A = np.array([[2, 0], [0, 1]]); B = np.array([[1, 0], [0, 2]])
print("pure Nash:", pure_nash(A, B))
p = 2 / 3   # row plays action 0 with prob p, makes column indifferent: 1*p = 2*(1-p)
q = 1 / 3   # column plays action 0 with prob q, makes row indifferent: 2*q = 1*(1-q)
print(f"p={p:.4f}, q={q:.4f}")
print("column payoffs  col0 / col1 :", B[:, 0] @ [p, 1 - p], B[:, 1] @ [p, 1 - p])
print("row payoffs     row0 / row1 :", A[0] @ [q, 1 - q], A[1] @ [q, 1 - q])

# 3) Zero-sum 2x2 closed form + LP
header("3. Zero-sum game: closed form and linear programming")
def solve_zero_sum(M):
    """Row player maximises the game value v. Returns (x, v)."""
    m, n = M.shape
    shift = M.min() - 1
    Mp = M - shift                         # strictly positive payoffs
    # min sum(u) s.t. Mp^T u >= 1, u>=0 ; v = 1/sum(u), x = u v
    res = linprog(np.ones(m), A_ub=-Mp.T, b_ub=-np.ones(n), bounds=[(0, None)] * m)
    v = 1 / res.fun
    return res.x * v, v + shift
M = np.array([[3, -1], [-2, 4]])
a, b, c, d = 3, -1, -2, 4
v_cf = (a * d - b * c) / (a + d - b - c); p_cf = (d - c) / (a + d - b - c)
x, v = solve_zero_sum(M)
print(f"closed form: value {v_cf:.4f}, p(row 0) {p_cf:.4f}")
print(f"LP         : value {v:.4f}, x {np.round(x, 4)}")
rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
x, v = solve_zero_sum(rps); print("rock-paper-scissors:", np.round(x, 4), round(v, 4))

# 4) Bluff / call toy river game
header("4. River bluffing game: pot P, bet B")
P_, B_ = 100, 100
bluff_share = B_ / (P_ + 2 * B_); call_freq = P_ / (P_ + B_)
print(f"bluffs are {bluff_share:.4f} of betting range; caller must call {call_freq:.4f} of the time")
print("caller EV of calling, per bet faced:", bluff_share * (P_ + B_) - (1 - bluff_share) * B_)
print("bluffer EV of a bluff:", (1 - call_freq) * P_ - call_freq * B_)
P_, B_ = 100, 50
print(f"half-pot bet: bluff share {B_/(P_+2*B_):.4f}, call freq {P_/(P_+B_):.4f}")

# 5) Kuhn poker via LP on the 64 x 64 normal form
header("5. Kuhn poker: value -1/18")
cards = [0, 1, 2]
p1_strats = list(itertools.product([0, 1], repeat=6))  # [bet J,Q,K ; call-after-check-bet J,Q,K]
p2_strats = list(itertools.product([0, 1], repeat=6))  # [call vs bet J,Q,K ; bet after check J,Q,K]
def kuhn_payoff(s1, s2, c1, c2):
    win = 1 if c1 > c2 else -1
    if s1[c1]:                                   # P1 bets
        return 2 * win if s2[c2] else 1          # call -> pot 2 each, else P1 wins ante
    if s2[3 + c2]:                               # P1 checks, P2 bets
        return 2 * win if s1[3 + c1] else -1
    return win                                   # check-check showdown
M = np.zeros((64, 64))
for i, s1 in enumerate(p1_strats):
    for j, s2 in enumerate(p2_strats):
        M[i, j] = np.mean([kuhn_payoff(s1, s2, a, b) for a, b in itertools.permutations(cards, 2)])
x, v = solve_zero_sum(M)
print(f"Kuhn value to player 1: {v:.5f}  (-1/18 = {-1/18:.5f})")
y, w = solve_zero_sum(-M.T)
print(f"player 2 guarantee: {-w:.5f}")

# 6) Auctions
header("6. Auctions: first price (bid shading) vs second price")
for n in (2, 3, 5):
    v = rng.random((400_000, n))
    first = ((n - 1) / n * v).max(axis=1).mean()
    second = np.sort(v, axis=1)[:, -2].mean()
    print(f"n={n}: first-price revenue {first:.4f}, second-price {second:.4f}, theory {(n-1)/(n+1):.4f}")
n = 3
v = rng.random((200_000, n)); vi = v[:, 0]
print("n=3, bidder with value 0.6, expected profit from bid b (others shade at 2/3):")
for b in (0.3, 0.4, 0.5, 0.6):
    others = (2 / 3 * rng.random((200_000, 2))).max(axis=1)
    print(f"  bid {b:.1f}: {np.mean((b > others) * (0.6 - b)):.4f}   (theory {(1.5*b)**2*(0.6-b):.4f})")
print("optimal bid 0.6 * 2/3 =", 0.4)
eps, nb = 1.0, 10
sig = rng.uniform(-eps, eps, size=(300_000, nb))
print(f"winner's curse: avg highest signal minus true value {sig.max(axis=1).mean():.4f} (theory {eps*(nb-1)/(nb+1):.4f})")

# 7) Backward induction: Rubinstein bargaining
header("7. Rubinstein alternating-offer bargaining")
for delta in (0.5, 0.9, 0.99):
    share = 1.0                     # last round: proposer takes everything
    for _ in range(5000):
        share = 1 - delta * share   # proposer offers responder the discounted continuation value
    print(f"delta={delta}: first proposer share {share:.4f}, theory {1/(1+delta):.4f}")

# 8) Glosten-Milgrom
header("8. Glosten-Milgrom market maker")
V_hi, V_lo, mu = 100.0, 0.0, 0.2
pb_hi, pb_lo = mu + (1 - mu) / 2, (1 - mu) / 2
ask = (0.5 * pb_hi * V_hi + 0.5 * pb_lo * V_lo) / (0.5 * pb_hi + 0.5 * pb_lo)
bid = (0.5 * (1 - pb_hi) * V_hi + 0.5 * (1 - pb_lo) * V_lo) / (0.5 * (1 - pb_hi) + 0.5 * (1 - pb_lo))
print(f"P(buy|high)={pb_hi:.2f}, P(buy|low)={pb_lo:.2f}; ask {ask:.2f}, bid {bid:.2f}, spread {ask-bid:.2f} (= mu*range = {mu*100:.0f})")
pi = 0.6
ask2 = 100 * pi * pb_hi / (pi * pb_hi + (1 - pi) * pb_lo)
print(f"after one buy, P(high)={pi}; next ask {ask2:.2f}")
ev_mm = 0
for V in (V_hi, V_lo):
    informed_buy = (V == V_hi)
    ev_mm += 0.5 * (mu * ((ask - V) if informed_buy else (V - bid)) + (1 - mu) * 0.5 * ((ask - V) + (V - bid)))
print(f"market maker expected profit per trade (should be 0): {ev_mm:.4f}")

# 9) Repeated prisoner's dilemma
header("9. Repeated PD: grim trigger threshold")
T, R, Pp, S = 5, 3, 1, 0
print("threshold delta* =", (T - R) / (T - Pp))
for delta in (0.4, 0.5, 0.6):
    coop = R / (1 - delta); dev = T + Pp * delta / (1 - delta)
    print(f"delta={delta}: cooperate {coop:.3f} vs deviate {dev:.3f} -> {'cooperate' if coop >= dev else 'defect'}")
def play(s1, s2, rounds=200):
    h1, h2, t1, t2 = [], [], 0, 0
    pay = {(0, 0): (R, R), (0, 1): (S, T), (1, 0): (T, S), (1, 1): (Pp, Pp)}
    for _ in range(rounds):
        a, b = s1(h2), s2(h1); h1.append(a); h2.append(b)
        u, w = pay[(a, b)]; t1 += u; t2 += w
    return t1, t2
tft = lambda opp: 0 if not opp else opp[-1]
alld = lambda opp: 1
print("TFT vs TFT:", play(tft, tft), " TFT vs ALLD:", play(tft, alld), " ALLD vs ALLD:", play(alld, alld))

# 10) Hawk-Dove ESS and replicator dynamics
header("10. Hawk-Dove ESS")
V, C = 2.0, 4.0
payoff = np.array([[(V - C) / 2, V], [0, V / 2]])   # rows: Hawk, Dove (own), columns opponent
p_star = V / C
fh = payoff[0] @ [p_star, 1 - p_star]; fd = payoff[1] @ [p_star, 1 - p_star]
print(f"ESS hawk share {p_star}; fitness hawk {fh:.3f} dove {fd:.3f}")
pH, traj = 0.05, []
for _ in range(400):
    fh = payoff[0] @ [pH, 1 - pH]; fd = payoff[1] @ [pH, 1 - pH]
    pH += 0.05 * pH * (1 - pH) * (fh - fd); traj.append(pH)
print(f"replicator dynamics from 0.05 converges to {pH:.4f}")

# 11) GAN-style minimax: simultaneous GDA diverges, optimistic GDA converges
header("11. Bilinear minimax min_x max_y xy")
def gda(optimistic, steps=500, lr=0.1):
    x, y = 1.0, 1.0; gx_prev, gy_prev = y, x; r = []
    for _ in range(steps):
        gx, gy = y, x
        if optimistic:
            x -= lr * (2 * gx - gx_prev); y += lr * (2 * gy - gy_prev)
        else:
            x -= lr * gx; y += lr * gy
        gx_prev, gy_prev = gx, gy; r.append(np.hypot(x, y))
    return r
r_plain, r_opt = gda(False), gda(True)
print(f"distance from equilibrium (0,0): start 1.414, GDA after 500 steps {r_plain[-1]:.2f}, optimistic GDA {r_opt[-1]:.2e}")
# GAN value at the optimal discriminator
xs = np.linspace(-12, 12, 20001); dx = xs[1] - xs[0]
def norm(x, m, s): return np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
for mq in (0.0, 1.0, 3.0):
    pd_, pg = norm(xs, 0, 1), norm(xs, mq, 1)
    mix = (pd_ + pg) / 2
    kl = lambda a, b: np.sum(a * np.log((a + 1e-300) / (b + 1e-300))) * dx
    js = 0.5 * kl(pd_, mix) + 0.5 * kl(pg, mix)
    val = np.sum(pd_ * np.log(pd_ / (pd_ + pg))) * dx + np.sum(pg * np.log(pg / (pd_ + pg))) * dx
    print(f"generator mean {mq}: JS {js:.4f}, V(D*,G)={val:.4f} = 2JS - log4 = {2*js-np.log(4):.4f}")
print("equilibrium value -log 4 =", round(-np.log(4), 4))

# 12) Goodhart: best-of-n against a proxy reward
header("12. Goodhart: best-of-n with a proxy reward")
print("proxy = true + noise; rows: noise type; columns: n = 1, 4, 16, 64, 256, 1024")
ns = [1, 4, 16, 64, 256, 1024]
res = {}
for name, noise in (("gaussian", lambda sz: rng.standard_normal(sz)),
                    ("heavy-tailed (t, df=1.5)", lambda sz: rng.standard_t(1.5, sz))):
    row = []
    for n in ns:
        reps = 4000
        true = rng.standard_normal((reps, n)); proxy = true + noise((reps, n))
        pick = proxy.argmax(axis=1)
        row.append(true[np.arange(reps), pick].mean())
    res[name] = row
    print(f"{name:26s}", " ".join(f"{u:6.3f}" for u in row))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(r_plain, label="simultaneous GDA"); ax[0].plot(r_opt, label="optimistic GDA")
ax[0].set_title("min-max xy: distance to equilibrium"); ax[0].legend()
ax[1].plot(traj); ax[1].axhline(0.5, ls="--", c="gray"); ax[1].set_title("Hawk-Dove replicator")
for k, vv in res.items(): ax[2].semilogx(ns, vv, "o-", label=k)
ax[2].set_title("Goodhart: true reward of best-of-n"); ax[2].legend()
plt.tight_layout(); plt.savefig("/tmp/ch48_game_theory.png", dpi=90)
print("\nsaved /tmp/ch48_game_theory.png")
