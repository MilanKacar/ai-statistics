"""
Chapter 55 companion script: state space models (S4) and selective SSMs (Mamba), toy versions.

1) Zero-order-hold discretisation A_bar = exp(dA), B_bar = (dA)^-1 (exp(dA) - I) dB,
   checked against numerically integrating x' = Ax + Bu with a piecewise-constant input.
2) Tiny hand example (N=2, diagonal A, 3 inputs): recurrence vs convolution kernel
   K = (C B_bar, C A_bar B_bar, C A_bar^2 B_bar, ...) -> identical outputs (time-invariant case).
   Also recurrence vs FFT convolution on a long random sequence.
3) Selective SSM, N=1, A=-1, B=1: delta_t = softplus(w*flag_t + b). Shows Theorem 1 of the Mamba
   paper (h_t = (1-g_t) h_{t-1} + g_t x_t with g_t = sigmoid(.)) and content-dependent forgetting
   versus a fixed (LTI) delta.
4) Why the convolution trick breaks: the weight of x_s in y_t depends on the inputs in between.
5) Parallel scan: h_t = a_t h_{t-1} + b_t as an associative operator on pairs (a, b),
   evaluated in log2(L) parallel rounds, equals the sequential recurrence.
6) Operation counting: attention ~ L^2 vs recurrence ~ L*N.
"""
import numpy as np
from scipy.integrate import solve_ivp

np.set_printoptions(precision=6, suppress=True, linewidth=120)
rng = np.random.default_rng(55)
softplus = lambda z: np.log1p(np.exp(z))
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# ------------------------------------------------------------------ 1) ZOH check
print("=== Part 1: zero-order hold ===")
A = np.array([[-1.0, 0.0], [0.0, -2.0]]); B = np.array([[1.0], [1.0]])
delta = 0.5
Abar = np.diag(np.exp(delta * np.diag(A)))
Bbar = np.linalg.inv(delta * A) @ (Abar - np.eye(2)) @ (delta * B)
print("A_bar diag =", np.diag(Abar), " (e^-0.5, e^-1)")
print("B_bar      =", Bbar.ravel())
h0 = np.array([0.7, -0.2]); u = 1.3                     # input held constant over one step
sol = solve_ivp(lambda t, h: A @ h + (B * u).ravel(), [0, delta], h0, rtol=1e-12, atol=1e-14)
print("ODE solution at t=delta       :", sol.y[:, -1])
print("Abar h0 + Bbar u (ZOH formula):", (Abar @ h0 + Bbar.ravel() * u))

# ------------------------------------------------------------------ 2) LTI: recurrence == convolution
print("\n=== Part 2: time-invariant SSM, recurrence vs convolution ===")
C = np.array([[1.0, 1.0]])
x = np.array([1.0, 0.0, 2.0])
h = np.zeros((2, 1)); y_rec = []
for t, xt in enumerate(x):
    h = Abar @ h + Bbar * xt
    y_rec.append((C @ h).item())
    print(f"  t={t+1}: x={xt}, h={h.ravel()}, y={y_rec[-1]:.6f}")
Kern = np.array([(C @ np.linalg.matrix_power(Abar, k) @ Bbar).item() for k in range(len(x))])
y_conv = np.array([sum(Kern[k] * x[t - k] for k in range(t + 1)) for t in range(len(x))])
print("  kernel K =", Kern)
print("  recurrence y =", np.array(y_rec))
print("  convolution y =", y_conv, " max diff =", np.abs(np.array(y_rec) - y_conv).max())

Nst, L = 4, 2000
Ad = np.exp(-rng.uniform(0.05, 0.6, Nst)); Bd = rng.normal(size=Nst); Cd = rng.normal(size=Nst)
xs = rng.normal(size=L)
h = np.zeros(Nst); yr = np.empty(L)
for t in range(L):
    h = Ad * h + Bd * xs[t]; yr[t] = Cd @ h
Kl = np.array([(Cd * Ad ** k) @ Bd for k in range(L)])
nfft = 1 << (2 * L - 1).bit_length()
yc = np.fft.irfft(np.fft.rfft(xs, nfft) * np.fft.rfft(Kl, nfft), nfft)[:L]
print(f"  random N={Nst}, L={L}: max |recurrence - FFT convolution| = {np.abs(yr - yc).max():.2e}")

# ------------------------------------------------------------------ 3) selective toy
print("\n=== Part 3: selective SSM toy (N=1, A=-1, B=1) ===")
# Theorem 1 check: A_bar = exp(-delta), B_bar = 1 - exp(-delta); delta = softplus(z)  =>  A_bar = 1 - sigmoid(z)
z = np.linspace(-6, 6, 7)
d_ = softplus(z)
print("  max |exp(-softplus(z)) - (1 - sigmoid(z))| =", np.abs(np.exp(-d_) - (1 - sigmoid(z))).max())
print("  max |(1-exp(-softplus(z))) - sigmoid(z)|   =", np.abs((1 - np.exp(-d_)) - sigmoid(z)).max())

def run(xv, delta_t):
    h = 0.0; hs = []
    for xt, dt in zip(xv, delta_t):
        h = np.exp(-dt) * h + (1 - np.exp(-dt)) * xt
        hs.append(h)
    return np.array(hs)

w, b = 12.0, -6.0                                     # delta = softplus(w*flag + b)
def seq(gap):                                          # value 5 flagged, then `gap` noise tokens (value 1, unflagged)
    xv = np.array([5.0] + [1.0] * gap); flag = np.array([1.0] + [0.0] * gap)
    return xv, flag
print("  flagged token has delta =", round(float(softplus(w + b)), 4), "-> g =", round(float(1 - np.exp(-softplus(w + b))), 4),
      "; noise tokens have delta =", round(float(softplus(b)), 5), "-> g =", round(float(1 - np.exp(-softplus(b))), 5))
d_fixed = softplus(0.0)                                # an LTI model must use ONE delta for everything
print("  LTI delta =", round(float(d_fixed), 4), "-> g =", round(float(1 - np.exp(-d_fixed)), 4))
print("  gap | selective h_final | LTI h_final   (the flagged value was 5, noise value 1)")
for gap in [2, 10, 40, 100]:
    xv, flag = seq(gap)
    hs_sel = run(xv, softplus(w * flag + b))
    hs_lti = run(xv, np.full(len(xv), d_fixed))
    print(f"  {gap:3d} | {hs_sel[-1]:.4f}           | {hs_lti[-1]:.4f}")
print("  -> selective state stays near 5 whatever the spacing; LTI state forgets the 5 and drifts to the noise value 1.")

# ------------------------------------------------------------------ 4) why convolution breaks
print("\n=== Part 4: influence of x_s on h_t depends on the inputs in between ===")
def influence(flags_between):
    # weight of an early token x_0 in the final state = B_bar_0 * prod_{k} A_bar_k
    flags = np.array([1.0] + list(flags_between) + [0.0])
    dts = softplus(w * flags + b)
    Ab = np.exp(-dts); Bb = 1 - np.exp(-dts)
    return Bb[0] * np.prod(Ab[1:])
print("  3 noise tokens in between   :", round(influence([0, 0, 0]), 6))
print("  3 tokens, one is 'reset'    :", round(influence([0, 1, 0]), 6))
print("  -> same distance, different weight: no single fixed kernel K exists, so no convolution.")

# ------------------------------------------------------------------ 5) parallel scan
print("\n=== Part 5: parallel scan for h_t = a_t h_{t-1} + b_t ===")
L = 37
a = rng.uniform(0.3, 1.0, L); bb = rng.normal(size=L)
h = 0.0; hseq = np.empty(L)
for t in range(L):
    h = a[t] * h + bb[t]; hseq[t] = h
# pair (a, b) means the map h -> a*h + b; composing (a2,b2) after (a1,b1) gives (a2*a1, a2*b1 + b2) - associative
A_, B_ = a.copy(), bb.copy(); step = 1; rounds = 0
while step < L:                                        # Hillis-Steele inclusive scan: log2(L) rounds
    A_new, B_new = A_.copy(), B_.copy()
    A_new[step:] = A_[step:] * A_[:-step]
    B_new[step:] = A_[step:] * B_[:-step] + B_[step:]
    A_, B_ = A_new, B_new; step *= 2; rounds += 1
print(f"  L={L}: parallel rounds = {rounds} (ceil(log2 L) = {int(np.ceil(np.log2(L)))}), max |scan - sequential| = {np.abs(B_ - hseq).max():.2e}")

# ------------------------------------------------------------------ 6) cost counting
print("\n=== Part 6: rough operation counts (multiply-adds, one channel) ===")
N = 16
for L in [1_000, 10_000, 100_000, 1_000_000]:
    print(f"  L={L:>9,}: attention scores L^2 = {L*L:.2e}, SSM recurrence L*N = {L*N:.2e}, ratio = {L/N:,.0f}x")

# ------------------------------------------------------------------ 7) "in numbers": real-scale arithmetic
print("\n=== Part 7: numbers behind the formulas ===")
print("Forgetting factor exp(-Delta) and half-life ln2/Delta (steps until half of a note is left), A=-1:")
for dl in (0.01, 0.1, 0.5, 1.0, 6.0):
    print(f"  Delta={dl:5.2f}: A_bar={np.exp(-dl):.5f}, B_bar={1-np.exp(-dl):.5f}, half-life={np.log(2)/dl:8.2f} steps")
print("Gate g = sigmoid(z):", {z_: round(float(sigmoid(z_)), 4) for z_ in (-3, 0, 3)})
print("Stability: a_t shrinks old state; after 5 steps with g=0.2 old note keeps", round(0.8**5, 5))
# Illustrative sizes (OUR choice; the paper gives E=2, 3*E*D^2 params per block, N effectively ~10-100)
D, E, N_, L_ = 2048, 2, 16, 100_000
print(f"Block parameters (paper: 3*E*D^2) for illustrative D={D}, E={E}: {3*E*D*D/1e6:.1f} M; two blocks = {2*3*E*D*D/1e6:.1f} M vs 12*D^2 = {12*D*D/1e6:.1f} M")
Dc = E * D
exp_state = L_ * Dc * N_
print(f"Expanded state if materialised (B=1, L={L_}, channels E*D={Dc}, N={N_}): {exp_state/1e9:.2f} G numbers = {exp_state*2/2**30:.1f} GiB in 16-bit, vs input L*E*D = {L_*Dc*2/2**20:.0f} MiB (factor N={N_})")
kv = L_ * 2 * D * 2
ssm = Dc * N_ * 2
print(f"Per layer, one sequence at L={L_}: attention KV cache (K and V, D={D}, fp16) = {kv/2**20:.0f} MiB; SSM state (E*D*N, fp16) = {ssm/2**10:.0f} KiB; ratio {kv/ssm:,.0f}x (toy sizes)")
print(f"Recurrence FLOPs ~ L*N = {1_000_000*16:.1e} vs FFT convolution ~ L*log2(L) = {1_000_000*np.log2(1_000_000):.1e} at L=1e6, N=16 (paper: recurrence has lower constants)")
