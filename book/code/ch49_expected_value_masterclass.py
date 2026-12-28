"""
Chapter 49 companion script: Expected Value Masterclass for Quant Interviews

One verified example per pattern (exact where possible, simulation otherwise)
and the answers to the 20 mini exercises. Headless (Agg), saves only to /tmp.
"""
import math
from fractions import Fraction as F
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=49)

def header(s):
    print(f"\n--- {s} ---")

# 1 Linearity
header("1. Linearity with indicators: runs in 20 flips")
n = 20
flips = rng.integers(0, 2, (200_000, n))
runs = 1 + (flips[:, 1:] != flips[:, :-1]).sum(axis=1)
print(f"E[runs] theory {1 + (n-1)/2}, sim {runs.mean():.3f}")

# 2 First-step
header("2. First-step: two sixes in a row")
E = 42
print("E = 6 + 6^2 =", 6 + 36, "; solve E = 1 + (1/6)E6 + (5/6)E, E6 = 1 + (5/6)E ->", 42)
def two_sixes():
    k, prev = 0, False
    while True:
        k += 1; s = rng.integers(1, 7) == 6
        if s and prev: return k
        prev = s
print("sim:", np.mean([two_sixes() for _ in range(40_000)]))

# 3 Optimal stopping
header("3. Optimal stopping: roll a die up to k times")
v = F(7, 2); vals = [v]
for k in range(2, 6):
    v = sum(max(F(x), v) for x in range(1, 7)) / 6; vals.append(v)
print([f"{float(x):.4f}" for x in vals], [str(x) for x in vals[:3]])
print("thresholds (stop if roll > value of continuing):", [f"{float(x):.4f}" for x in vals[:3]])

# 4 Market making
header("4. Indifference pricing: informed flow knows the first die")
def g(s): return np.mean([max(abs(d - 3.5) - s, 0) for d in range(1, 7)])
for s in (0, 0.8, 1, 2, 2.5):
    print(f"half-spread {s}: informed customer EV {g(s):.4f}")
for mu in (0.25, 0.5):
    s = np.linspace(0, 2.5, 2501); mm = (1 - mu) * s - mu * np.array([g(x) for x in s])
    print(f"informed share {mu}: breakeven half-spread ~ {s[np.argmax(mm >= 0)]:.3f}")

# 5 Value of information
header("5. EV of information")
print("without peek:", max(3.5 - 3, 0), " with peek:", np.mean([max(x - 3, 0) for x in range(1, 7)]))

# 6 Edge and fees
header("6. Edge, fees, and how many trades to see it")
p, fee = 0.52, 0.03
edge = 2 * p - 1 - fee
print(f"net edge per trade {edge:.3f}; break-even p = {(1+fee)/2:.3f}")
for nt in (100, 10_000, 100_000):
    z = edge * math.sqrt(nt)   # sd per trade is ~1 for a +-1 bet
    print(f"n={nt}: mean {edge*nt:.0f}, sd ~{math.sqrt(nt):.0f}, P(profit>0) ~ {stats.norm.cdf(z):.4f}")

# 7 Kelly
header("7. Kelly vs EV maximisation: p=0.6, even odds")
p = 0.6
for f in (0.1, 0.2, 0.3, 0.5, 1.0):
    gr = p * math.log(1 + f) + (1 - p) * math.log(1 - f) if f < 1 else float("-inf")
    print(f"f={f}: log growth {gr:.4f}, EV multiplier per bet {1 + f*(2*p-1):.3f}")
print("100 bets: median wealth at f=0.2:", round(math.exp(100 * 0.02013), 2), " EV of all-in:", f"{1.2**100:.3e}", " P(survive all-in):", f"{0.6**100:.2e}")
w = np.ones(100_000)
for _ in range(100):
    win = rng.random(100_000) < 0.6; w *= np.where(win, 1.2, 0.8)
print(f"sim f=0.2: median {np.median(w):.2f}, mean {w.mean():.2f}, theory mean {1.04**100:.1f}")

# 8 St Petersburg
header("8. St Petersburg")
for k in (10, 20, 30):
    print(f"payoff capped at 2^{k}: EV = {k + 1}")
print("log utility EV:", sum(2.0 ** -n * math.log(2 ** n) for n in range(1, 200)), " = 2 ln 2 =", 2 * math.log(2), " certainty equivalent", math.exp(2 * math.log(2)))

# 9 Expected max/min
header("9. Expected max / min of dice")
print("E[max of 3 dice] =", 6 - sum((k / 6) ** 3 for k in range(1, 6)), " exact", F(6) - sum(F(k, 6) ** 3 for k in range(1, 6)))
print("E[min of 3 dice] =", sum(((7 - k) / 6) ** 3 for k in range(1, 7)), " exact", sum(F(7 - k, 6) ** 3 for k in range(1, 7)))
print("E[max of 2 dice] =", sum(k * (2 * k - 1) for k in range(1, 7)) / 36)
print("E[max of 5 U(0,1)] =", 5 / 6)

# 10 Queue EV
header("10. Order-book queue EV")
lam = 5; edge_fill = 0.5 + (0.4 - 0.6) * 1
print("EV per fill:", edge_fill)
for k in (0, 3, 9):
    pf = 1 - stats.poisson.cdf(k, lam)
    print(f"{k} orders ahead: P(fill) {pf:.4f}, EV per posted order {pf*edge_fill:.4f}")

# 11 Options
header("11. Option payoffs as expectations")
S = np.array([80, 100, 100, 120.0])
print("call EV", np.maximum(S - 100, 0).mean(), "put EV", np.maximum(100 - S, 0).mean(), "straddle EV", abs(S - 100).mean())
print("uniform S~U(80,120), call K=100 EV:", np.mean(np.maximum(rng.uniform(80, 120, 2_000_000) - 100, 0)))
print("E[max(Z,0)] =", 1 / math.sqrt(2 * math.pi))

# 12 Without replacement
header("12. Sampling without replacement")
print("E[hearts in 5 cards]", 5 / 4, " Var", 5 * .25 * .75 * 47 / 51)
print("expected draw position of first red, 5R 5B:", 11 / 6)
sim = []
for _ in range(100_000):
    u = np.array([1]*5 + [0]*5); rng.shuffle(u); sim.append(u.argmax() + 1)
print("sim:", np.mean(sim))

# 13 Tower
header("13. Tower property / total variance")
N = rng.integers(1, 7, 400_000)
H = rng.binomial(N, 0.5)
print(f"E[heads] sim {H.mean():.4f} theory 1.75;  Var sim {H.var():.4f} theory {3.5/4 + (35/12)/4:.4f}")
print("E[Y], Y~U(0,X), X~U(0,1):", 1 / 4)

# 14 Pig-like game: state value
header("14. EV of a strategy: 'hold at T' in a push-your-luck game")
def turn_ev(T):
    # states = turn total t < T; roll: 1 -> 0, else t+k. Exact DP.
    V = {t: float(t) for t in range(T, T + 7)}
    for t in range(T - 1, -1, -1):
        V[t] = (0 + sum(V[t + k] for k in range(2, 7))) / 6
    return V[0]
best = max(range(1, 40), key=turn_ev)
print({T: round(turn_ev(T), 4) for T in (10, 15, 19, 20, 21, 25)}, "best T:", best)

# 15 Risk-neutral vs real world
header("15. Risk-neutral vs real-world EV")
S0, u, d, r = 100, 1.2, 0.9, 0.05
q = ((1 + r) - d) / (u - d)
payoff = (20, 0)
print(f"q = {q:.4f}; price = {(q*payoff[0]+(1-q)*payoff[1])/(1+r):.4f}")
for p_real in (0.5, 0.7):
    print(f"real-world p={p_real}: E[payoff] {p_real*20:.1f}, discounted {p_real*20/(1+r):.3f}  (not the price)")
print("replicating portfolio: delta =", 20 / (S0 * (u - d)), ", cash =", (0 - 0.6667 * S0 * d) / (1 + r))

# Exercises
header("Exercises")
print("1 E[X^2] die:", sum(k*k for k in range(1,7)) / 6)
print("2 geom p=1/3:", 3)
print("4 E[product of two dice]:", 3.5**2)
print("5 expected sum of non-6 rolls before first 6:", 5 * 3)
print("8 break-even p for win 2 lose 1:", 1/3)
print("10 Kelly p=.55 even:", 2*0.55-1)
print("12 flips to 3 heads:", 3 * 2)
print("13 empty bins:", 10 * 0.9**10)
print("14 E[max(U,1/2)]:", 0.5*0.5 + 0.5*0.75)
print("15 StP cap 2^10:", 11)
print("17 call on U(80,120) K=100:", 0.5 * 20 * 0.5)
print("18 aces in 2 cards:", 2 * 4 / 52)
print("19 roulette red:", 18/38 - 20/38, "=", -2/38)
print("20 E|X-Y| two dice:", sum(abs(a-b) for a in range(1,7) for b in range(1,7)) / 36, "=35/18 =", 35/18)
print("3 expected heads before first tail:", 1)
print("6 E[max of 4 U(0,1)]:", 4/5)
print("7 expected flips to see both faces:", 1 + 2)
print("9 buy at ask 101 with fair 100.4:", 100.4 - 101)
print("11 E[min of two dice]:", 7 - 161/36, "=91/36 =", 91/36)
print("16 E[max(Z,0)] =", stats.norm.pdf(0))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(range(1, 6), [float(x) for x in vals], "o-"); ax[0].set_title("Value of up to k rolls")
Ts = range(5, 40); ax[1].plot(Ts, [turn_ev(T) for T in Ts]); ax[1].set_title("Push-your-luck: EV vs hold threshold")
plt.tight_layout(); plt.savefig("/tmp/ch49_ev.png", dpi=90)
print("\nsaved /tmp/ch49_ev.png")
