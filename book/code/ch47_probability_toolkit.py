"""
Chapter 47 companion script: The Probability Problem-Solving Toolkit

One short verified example per technique (exact computation and/or simulation),
plus the self-test answers. Headless, no figures, runs in a few seconds.
"""
import math
import itertools
from fractions import Fraction
import numpy as np

rng = np.random.default_rng(seed=47)
N = 200_000

def header(s):
    print(f"\n--- {s} ---")

# 1) Symmetry
header("1. Symmetry")
x = rng.random((N, 5))
print(f"P(X1 is the largest of 5 iid) sim {(x.argmax(axis=1) == 0).mean():.4f} (theory 0.2000)")
print(f"P(X1<X2<X3) sim {((x[:,0]<x[:,1])&(x[:,1]<x[:,2])).mean():.4f} (theory {1/6:.4f})")
deck = np.array([1] * 4 + [0] * 48)
second_ace = np.mean([rng.permutation(deck)[1] for _ in range(50_000)])
print(f"P(2nd card is an ace) sim {second_ace:.4f} (theory {1/13:.4f})")

# 2) Linearity
header("2. Linearity of expectation + indicators")
fixed = np.mean([(rng.permutation(10) == np.arange(10)).sum() for _ in range(50_000)])
print(f"E[fixed points of a random permutation of 10] sim {fixed:.3f} (theory 1)")
coupon = 6 * sum(1 / k for k in range(1, 7))
def coupons():
    seen, n = set(), 0
    while len(seen) < 6:
        seen.add(rng.integers(6)); n += 1
    return n
print(f"Coupon collector n=6: theory {coupon:.3f}, sim {np.mean([coupons() for _ in range(50_000)]):.3f}")
print(f"E[distinct faces in 6 rolls] = {6 * (1 - (5/6)**6):.4f}")

# 3) Conditioning / first-step analysis
header("3. First-step analysis")
def flips_until(pattern):
    s, n = "", 0
    while not s.endswith(pattern):
        s += "H" if rng.random() < 0.5 else "T"; n += 1
        s = s[-3:]
    return n
for pat in ("HH", "HT", "HHH"):
    print(f"E[flips until {pat}] sim {np.mean([flips_until(pat) for _ in range(30_000)]):.3f}")
print("theory: HH=6, HT=4, HHH=14")
print(f"E[rolls to first 6] = 6; E[cards to first ace] = {53/5:.2f}")

# 4) Complementary counting
header("4. Complementary counting")
print(f"P(at least one 6 in 4 rolls) = 1-(5/6)^4 = {1-(5/6)**4:.4f}")
p = 1.0
for k in range(23): p *= (365 - k) / 365
print(f"Birthday n=23: P(match) = {1-p:.4f}")
print(f"P(at least one shared birthday among 3) = {1 - (364/365)*(363/365):.5f}")

# 5) Recursion / states: TH before HH (Penney-style race)
header("5. States and recursion")
def race():
    prev = None
    while True:
        c = rng.random() < 0.5
        if prev is not None and c:
            return "HH" if prev else "TH"
        prev = c
res = [race() for _ in range(50_000)]
print(f"P(TH before HH) sim {np.mean([r == 'TH' for r in res]):.4f} (theory 0.75)")

# 6) Martingales: casino argument for waiting times (checked in part 3)
header("6. Martingale (casino) argument")
print("E[flips to HH] = 2 + 4 = 6 ; E[flips to HHH] = 2 + 4 + 8 = 14 ; E[flips to HT] = 4")

# 7) Generating functions
header("7. Generating functions")
poly = np.array([1.0])
die = np.array([0, 1, 1, 1, 1, 1, 1.0])
for _ in range(3): poly = np.convolve(poly, die)
print(f"3 dice: ways for sum 10 = {int(poly[10])} of 216 ({poly[10]/216:.4f}); sum 7 = {int(poly[7])}")
two = np.convolve(die, die)
print(f"2 dice: ways for sum 7 = {int(two[7])} of 36")

# 8) Reflection / ballot
header("8. Reflection and the ballot problem")
def ballot(a, b, n=100_000):
    votes = np.array([1] * a + [-1] * b); ok = 0
    for _ in range(n):
        ok += (np.cumsum(rng.permutation(votes)) > 0).all()
    return ok / n
print(f"Ballot A=6,B=4: sim {ballot(6, 4):.4f} (theory (a-b)/(a+b) = {2/10:.4f})")
print(f"Ballot A=7,B=3: sim {ballot(7, 3):.4f} (theory {4/10:.4f})")
print(f"Reflection check: P(walk hits +3 within 10 steps) = P(S10>=3)+P(S10>3) = 2*176/1024 -> "
      f"{sum(math.comb(10, k) for k in range(7, 11))/1024 + sum(math.comb(10, k) for k in range(7, 11))/1024:.4f}")
steps = rng.choice([-1, 1], size=(N, 10)).cumsum(axis=1)
print(f"   simulated {(steps.max(axis=1) >= 3).mean():.4f}")

# 9) Order statistics
header("9. Order statistics via symmetry")
u = rng.random((N, 4))
print(f"n=4 uniforms: E[max] sim {u.max(axis=1).mean():.4f} (theory 0.8), E[2nd smallest] sim {np.sort(u, axis=1)[:,1].mean():.4f} (theory 0.4)")
cuts = np.sort(rng.random((N, 2)), axis=1)
pieces = np.column_stack([cuts[:, 0], cuts[:, 1] - cuts[:, 0], 1 - cuts[:, 1]])
print(f"Broken stick: E[longest piece] sim {pieces.max(axis=1).mean():.4f} (theory 11/18 = {11/18:.4f})")
print(f"Broken stick: P(triangle) sim {(pieces.max(axis=1) < 0.5).mean():.4f} (theory 0.25)")

# 10) Change of variables
header("10. Change of variables")
a, b = rng.random(N), rng.random(N)
c = 0.25
print(f"P(XY<1/4) sim {(a*b < c).mean():.4f} (theory c - c ln c = {c - c*math.log(c):.4f}; Gamma(2) route {(1+math.log(4))/4:.4f})")
e1, e2 = rng.exponential(size=N), rng.exponential(size=N)
print(f"X/(X+Y) for iid Exp: mean {(e1/(e1+e2)).mean():.4f}, var {(e1/(e1+e2)).var():.4f} (Uniform: 0.5, {1/12:.4f})")

# 11) Bayes odds
header("11. Bayes in odds form")
print(f"Disease 1%, LR 99: posterior odds {1/99*99:.3f} -> P = {0.5:.3f}")
odds = (1 / 99) * 2 ** 5
print(f"Double-headed coin in bag of 100, 5 heads: odds {odds:.4f} -> P = {odds/(1+odds):.4f}")
odds = (0.9 / 0.5) ** 3
print(f"Biased(0.9) vs fair, HHH: odds {odds:.3f} -> P(biased) = {odds/(1+odds):.4f}")

# 12) Simulate to check: Monty Hall + traps
header("12. Simulate to check, and traps")
def monty(switch):
    car, pick = rng.integers(3), rng.integers(3)
    opts = [d for d in range(3) if d != pick and d != car]
    host = rng.choice(opts)
    if switch: pick = [d for d in range(3) if d not in (pick, host)][0]
    return pick == car
print(f"Monty Hall switch: {np.mean([monty(True) for _ in range(100_000)]):.4f}, stay: {np.mean([monty(False) for _ in range(100_000)]):.4f}")
fam = [(a_, b_) for a_ in "BG" for b_ in "BG"]
print(f"Two children: P(both boys | at least one boy) = {1/3:.4f}; P(both boys | elder is a boy) = {1/2:.4f}")
kids = list(itertools.product([("B", d) for d in range(7)] + [("G", d) for d in range(7)], repeat=2))
cond = [k for k in kids if any(c == ("B", 1) for c in k)]
both = [k for k in cond if k[0][0] == "B" and k[1][0] == "B"]
print(f"Boy born on Tuesday: P(both boys) = {len(both)}/{len(cond)} = {len(both)/len(cond):.4f} (13/27 = {13/27:.4f})")
print(f"Two aces without replacement: {Fraction(4,52)*Fraction(3,51)} = {4/52*3/51:.5f}")

# Self-test extras
header("Self-test answers")
print(f"E[max of two dice] = {Fraction(161, 36)} = {161/36:.4f}")
print(f"Derangements n=5: {44}/120 = {44/120:.4f}")
print(f"P(exactly 5 heads in 10) = {math.comb(10,5)}/1024 = {math.comb(10,5)/1024:.4f}")
print(f"Gambler's ruin start 2 target 5 fair: {2/5}")
print(f"Var(sum of 10 dice) = {10*35/12:.3f}")
print(f"P(sum of two dice = 9) = {4/36:.4f}")
