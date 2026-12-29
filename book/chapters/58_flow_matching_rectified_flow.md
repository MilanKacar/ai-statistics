# Chapter 58: Flow Matching and Rectified Flow Explained - Straight Lines From Noise to Data

## ELI5 (the one-minute version)

Imagine a huge sandbox with a pile of loose sand at one end (that is pure noise) and a finished sandcastle at the other end (that is a real image). You want a machine that moves every grain of sand from the pile to its place in the castle. Old diffusion machines work like a wobbly drunk delivery crew: each grain stumbles along a curvy, zig-zag route, so you need hundreds of tiny steps to get it right. Flow matching hires a much simpler crew with a much simpler rule: **pick a grain from the pile, pick a spot in the castle, and just walk in a straight line at constant speed**. To train a robot to give directions, you show it thousands of random "start here, end there" pairs, stand it somewhere along the line at some random moment, and ask: "which way and how fast should I be moving right now?" The correct answer is simply "end minus start". Because the robot is shown many different pairs and can only answer from where it is standing, it learns the *average* direction of all the lines that cross its spot - and following those average directions carries the whole pile into the whole castle. Then **rectified flow** adds a polish trick: re-train the robot on the pairs it actually produced, so the routes get straighter still, until one big step is almost enough.

**What problem did the authors have?** Training continuous normalizing flows (neural ODEs) required simulating the ODE during training (slow, 2018-era), while diffusion models trained cheaply but sampled slowly along curved paths; they wanted a **simulation-free** regression loss with **unbiased gradients** and **short, straight** sampling paths [1].

### Where the analogy breaks

The sandbox picture gets the core right: every grain follows a straight line from its start to its place, and the robot learns an average. What it hides is that nothing is "moved" - the model never carries sand, it learns a *velocity field* (an arrow at every place and moment), and the sample is the end of a numerical walk along those arrows. It also hides that the straight lines are only the *teaching signal*: lines from different grains cross, the robot averages them, and the walk it finally follows is slightly curved. Finally, real data lives in thousands of dimensions, not a 2-D sandbox, so "which spot in the castle" is really "which whole image".

### What you need first

- **Chapter 6 (continuous distributions):** noise is a Gaussian $\mathcal N(0,I)$; you need to know what a density is.
- **Chapter 7 (expectation):** the loss is an average (an expectation) of squared errors, and the key theorem is about swapping the order of two averages.
- **Chapter 14 (regression):** the loss is plain least squares, and the minimizer of squared error is the conditional mean.
- **Chapter 28 (diffusion and score matching):** the main competitor; its curved paths and noise-prediction targets are what this chapter replaces.
- **Chapter 35 (optimization):** training is stochastic gradient descent on that loss.

## The backstory

- **Continuous normalizing flows (CNFs).** Chen et al. (2018) [2] proposed describing a generative model as an ODE $\tfrac{d}{dt}\phi_t(x)=v_t(\phi_t(x))$ driven by a learned velocity field $v_t$, which reshapes simple noise $p_0$ into complicated data $p_1$. The Flow Matching paper [1] states that maximum-likelihood training of CNFs needs expensive ODE simulations for the forward and backward pass, which makes it slow and hard to scale to high-dimensional images.
- **Diffusion models (Chapter 28)** are trained by denoising score matching, which is cheap and scalable, so they won - but they are tied to a specific noising process, and the sampling ODE follows curved paths. The Flow Matching paper notes that diffusion-path sampling trajectories can "overshoot" the final sample and backtrack, while its straight (optimal-transport) paths do not [1].
- **Simulation-free CNF training** had been tried; the paper says one earlier approach involved integrals that were hard to estimate in high dimension and another suffered from biased gradients with stochastic minibatches. Flow Matching claims simulation-free training with **unbiased** gradients [1].
- **Rectified flow** (Liu, Gong, Liu [3]) arrived on arXiv a month earlier than Flow Matching and reaches the same straight-line regression loss from a different direction: transport between two *arbitrary* distributions, with a "reflow" procedure to straighten paths for fast one-step simulation. Flow Matching's paper itself mentions Liu et al. (2022) as arriving concurrently at a similar conditional objective [1].

## The core idea in plain words

We want a velocity field $v_t(x)$ such that dragging noise samples along it for time 1 produces data samples. We do not know the "ideal" marginal field. But we do know a perfect field **for one single data point**: from a noise sample $x_0$ to that data point $x_1$ the straight line has velocity $x_1-x_0$. Train on *those* instead, and the network, which cannot see $x_0$ or $x_1$ (only the current position and time), automatically learns the average of the lines that pass through each spot.

```
t=0 (noise)                          t=1 (data)
   x0a o----------\                 /-----------o x1a
                    \_____ X ______/             <- many straight lines cross at X
   x0b o-----------/              \-----------o x1b
At the crossing X the network can only output ONE arrow:
the average of (x1a - x0a) and (x1b - x0b), weighted by how likely each line is.
The ODE then bends the lines slightly so that particles no longer cross.
```

That "averaging at crossings" is exactly why the regression target is noisy but the learned field is correct, and it is also the reason one-step sampling from the first model is blurry: averages at crossings point to the *middle* of the data. Reflow removes crossings.

## The architecture, as a diagram

Click any box to see what it does, its shape, its formula, and why it exists.

{{diagram:58_fm_training|Flow matching: how one training step is built (top) and how a sample is generated with Euler steps (bottom).}}

### Walking through the diagram, layer by layer

1. **Time $t$.** A random number in $[0,1]$ is drawn for each training example. It goes to two places: the blend (so we know where on the road the point sits) and the network (so it knows the moment).
2. **Data $x_1$.** A real example (for CIFAR-10, an image with $32\times32\times3=3072$ numbers). It is the end of this example's straight line.
3. **Noise $x_0$.** Fresh Gaussian noise of the same size, independent of the data. It is the start of the line.
4. **Interpolate.** The point $x_t=(1-t)x_0+t\,x_1$ lies on the line at time $t$. This is the input to the network; the same pair also fixes the target.
5. **Velocity network.** It receives $(x_t,t)$ and nothing else - it has not been told $x_0$ or $x_1$ - and outputs an arrow of the same size as the image.
6. **Target.** For the straight line the right arrow is $x_1-x_0$, the same at every $t$.
7. **Loss.** The squared distance between the two arrows, averaged. Gradients flow only into the network.
8. **Gradient step.** The weights change a little; a new batch begins.
9. **Start from noise.** At generation time we draw new noise $z_0$, exactly like $x_0$.
10. **Euler step.** Ask the network for the arrow at the current point and time and walk $h=1/N$ along it, $N$ times. This is the only place the network is called at generation time, so cost equals the number of steps.
11. **Sample.** The point at $t=1$ is the output.

**How the pieces fit together.** In training one example is a random point on a random straight line, labelled with the line's own velocity; the network, blind to which line it came from, can only learn the *average* arrow at each spot. In sampling we follow those average arrows from fresh noise. Because training never simulated the ODE, each step is as cheap as an ordinary regression step.

{{diagram:58_fm_vs_diffusion|Diffusion (left) follows a curved, schedule-defined path; flow matching (right) regresses a straight-line velocity, and reflow retrains on its own pairs to straighten further.}}

### Walking through the comparison diagram

1. **Noise.** Both methods start from the same Gaussian noise.
2. **Diffusion path (curved).** The path is dictated by a noising schedule; the paper notes such paths only reach noise in the limit and sampling trajectories can overshoot the final point.
3. **Diffusion target.** The network predicts noise or the score, a quantity whose size and direction vary with time.
4. **Diffusion sampling.** Many small steps are needed to follow the curve.
5. **Flow matching path (straight).** You pick the path; the OT choice is a straight line at constant speed.
6. **Velocity target.** The same constant arrow $x_1-x_0$ at every time.
7. **Crossing lines are averaged.** Lines from different pairs cross; the network outputs the weighted average, which makes the marginal paths non-crossing but slightly curved.
8. **ODE sampling.** Euler steps along the learned field; deterministic.
9. **Data sample.** Both end at data; flow matching's (start, end) pairs are recorded.
10. **Reflow.** The dashed arrow loops these pairs back into a new round of the same regression; pairs from an ODE do not cross, so the new target is straighter.
11. **Few-step sampling.** When straightness $S\to0$, one Euler step is exact.

## The math, simplified

Notation (paper's): $t=0$ is noise $p_0=\mathcal N(0,I)$, $t=1$ is data $q$ (Flow Matching writes the data variable $x_1$ and noise $x_0$; Rectified Flow writes $\pi_0$ for noise and $\pi_1$ for data, same convention). A vector field $v_t$ defines a flow by an ODE.

**The ODE and the flow (Flow Matching, eq. 1-2).**

$$\begin{aligned}
\frac{d}{dt}\phi_t(x) &= v_t\big(\phi_t(x)\big),\\
\phi_0(x) &= x.
\end{aligned}$$

**Reading it like a sentence**
- $\phi_t(x)$ is where a particle that started at $x$ is at time $t$.
- $v_t(\cdot)$ is the velocity field: "at this place and time, move this way at this speed".
- The second line says the particle starts where we put it. Remove the velocity and nothing moves; make it constant and you get straight lines.

**In numbers.** A particle that starts at $x=-1$ and moves with the constant velocity $v=4$ has $\phi_t(-1)=-1+4t$: it is at $-1$ at $t=0$, at $0$ at $t=0.25$, and at $3$ at $t=1$. Shape check: $\phi_t(x)$ and $v_t(x)$ both have the shape of $x$ - for CIFAR-10 images $d=32\cdot32\cdot3=3072$ numbers (arithmetic ours; CIFAR-10 is one of the paper's datasets).

**The (intractable) Flow Matching objective (eq. 5).**

$$\mathcal L_{\text{FM}}(\theta)=\mathbb E_{t,\;p_t(x)}\,\big\|v_t(x;\theta)-u_t(x)\big\|^2 .$$

**Reading it like a sentence**
- $u_t(x)$ is the "true" field that generates the target probability path $p_t$; $v_t$ is our network.
- $t\sim\mathcal U[0,1]$ and $x\sim p_t$: we ask the network about random times and places, weighted by where the probability mass actually is.
- It is intractable because we have neither $p_t(x)$ nor $u_t(x)$ in closed form. If you could drive it to zero, the CNF would generate $p_t$.

**In numbers.** Suppose the network is evaluated at three random places and its errors against the true field are $0.5,\,-1,\,2$. The FM loss is the mean squared error $(0.25+1+4)/3=1.75$. For an image the squared error is also averaged over all 3072 coordinates. The catch is that we cannot compute $u_t$ at all, which the next formulas fix.

**Building the path from per-sample pieces (eq. 6 and 8).**

$$\begin{aligned}
p_t(x) &= \int p_t(x\mid x_1)\,q(x_1)\,dx_1,\\
u_t(x) &= \int u_t(x\mid x_1)\,\frac{p_t(x\mid x_1)\,q(x_1)}{p_t(x)}\,dx_1 .
\end{aligned}$$

**Reading it like a sentence**
- Line 1: the marginal path is a mixture over data points of simple conditional paths (for each $x_1$, a blob that starts as noise and ends near $x_1$).
- Line 2: the marginal velocity is the conditional velocities averaged with weights $p_t(x\mid x_1)q(x_1)/p_t(x)$ - Bayes' rule: "given I am standing at $x$ at time $t$, how likely did I come from the line towards $x_1$?"
- Theorem 1 of the paper [1]: this averaged field really does generate the mixture path. Without the weights (a plain average) it would not.

**In numbers.** Data are the two points $\pm2$ (probability $\tfrac12$ each) and noise is $\mathcal N(0,1)$. At $t=0.5$ a path to $+2$ has density $\mathcal N(x;\,1,\,0.5^2)$ and a path to $-2$ has $\mathcal N(x;\,-1,\,0.5^2)$. At $x=0.5$ they are $0.4839$ and $0.0089$, so the mixture density is $p_{0.5}(0.5)=\tfrac12(0.4839+0.0089)=0.2464$. The Bayes weights in eq. 8 are $0.4839/(0.4839+0.0089)=0.982$ and $0.018$; they are reused in the worked example below.

**The Conditional Flow Matching loss (eq. 9) and Theorem 2.**

$$\mathcal L_{\text{CFM}}(\theta)=\mathbb E_{t,\;q(x_1),\;p_t(x\mid x_1)}\,\big\|v_t(x;\theta)-u_t(x\mid x_1)\big\|^2,
\qquad \nabla_\theta\mathcal L_{\text{FM}}=\nabla_\theta\mathcal L_{\text{CFM}} .$$

**Reading it like a sentence**
- The network is regressed on the per-sample field $u_t(x\mid x_1)$, which we can compute and sample.
- Theorem 2 [1]: the two losses are equal up to a constant independent of $\theta$, so their gradients are identical. Training on the cheap conditional target optimizes the intractable marginal one.
- The one-line reason (the paper's proof): expand the square. The $\|v\|^2$ terms agree because $p_t(x)=\int p_t(x|x_1)q(x_1)dx_1$. The cross term $\langle v, u\rangle$ agrees because $u_t(x)$ is exactly the conditional field averaged with the Bayes weights above. The $\|u\|^2$ terms do not depend on $\theta$, so they do not matter for gradients. If you used a different weighting in eq. 8, the cross terms would disagree and the shortcut would break.

**In numbers.** The CFM loss does not reach zero. At $x=0.5,\ t=0.5$ in the two-point data the two lines have velocities $3$ and $-5$. A network that outputs $0$ there has CFM loss $0.982\cdot9+0.018\cdot25=9.288$. The FM loss (distance to the marginal field $2.856$) is $2.856^2=8.157$. The difference $9.288-8.157=1.131$ is the spread of the line velocities around their average and does not depend on the network. At scale, the script's linear model at $t=0.5$ has CFM loss $7.98$ and FM loss $6.52$ (difference $1.46\approx$ the constant $1.44$), with matching gradients $(0.611,-4.873)$ versus $(0.603,-4.868)$.

**Gaussian paths and the general field (eq. 10 and Theorem 3, eq. 15).**

$$\begin{aligned}
p_t(x\mid x_1)&=\mathcal N\big(x\mid \mu_t(x_1),\,\sigma_t(x_1)^2 I\big),\\
u_t(x\mid x_1)&=\frac{\sigma_t'(x_1)}{\sigma_t(x_1)}\big(x-\mu_t(x_1)\big)+\mu_t'(x_1).
\end{aligned}$$

**Reading it like a sentence**
- You choose how the mean $\mu_t$ and spread $\sigma_t$ of the blob move in time; the paper sets $\mu_0=0,\sigma_0=1$ (noise) and $\mu_1=x_1,\ \sigma_1=\sigma_{\min}$ (a tight blob at the data point).
- The velocity then has two parts: a stretch/shrink term (how fast $\sigma$ changes, acting on the offset from the centre) plus the speed of the centre itself.
- Diffusion's variance-exploding and variance-preserving paths (eq. 16-19) are special choices of $\mu_t,\sigma_t$; flow matching with those choices gives the field of the diffusion probability-flow ODE, per Appendix D of [1].

**In numbers.** Take $\mu_t=t\,x_1$ and $\sigma_t=1-t$, $x_1=3$, $t=0.25$, at the point $x=0$ (this is $\psi_t(x_0)$ for $x_0=-1$). Then $\mu_t=0.75$, $\mu_t'=3$, $\sigma_t=0.75$, $\sigma_t'=-1$ and
$u=\frac{-1}{0.75}(0-0.75)+3=1+3=4$, the same velocity as the straight-line target. Shape check: $\mu_t$, $x$ and $u$ have the shape of $x_1$; $\sigma_t$ is a scalar.

**The optimal-transport path (eq. 20-23).** Choose $\mu_t=t\,x_1$ and $\sigma_t=1-(1-\sigma_{\min})t$:

$$\begin{aligned}
\psi_t(x_0)&=\big(1-(1-\sigma_{\min})t\big)x_0+t\,x_1,\\
\mathcal L_{\text{CFM}}(\theta)&=\mathbb E_{t,q(x_1),p(x_0)}\Big\|v_t\big(\psi_t(x_0)\big)-\big(x_1-(1-\sigma_{\min})x_0\big)\Big\|^2 .
\end{aligned}$$

**Reading it like a sentence**
- $\psi_t$ is the straight-line blend of a noise sample and a data sample; at $t=1$ the noise weight is only $\sigma_{\min}$.
- The target is $x_1-(1-\sigma_{\min})x_0$: the constant velocity of that line.
- Setting $\sigma_{\min}\to0$ gives the **simple version used in this chapter**: $x_t=(1-t)x_0+t x_1$ and target $x_1-x_0$. This is also exactly the Rectified Flow objective (Rectified Flow eq. 1, below). The paper notes this conditional flow is the optimal-transport displacement map between the two conditional Gaussians, but warns it does **not** make the marginal field optimal transport [1].
- If you remove the straight-line structure (e.g. a diffusion path), the target direction changes with time and the regression is harder; the paper's Figure 2 shows the OT target keeps a constant direction.

**In numbers.** With $\sigma_{\min}=0.01$ (an illustrative value, not taken from the paper), $t=0.5$: $\sigma_t=1-0.99\cdot0.5=0.505$, and with $x_0=-1$, $x_1=3$ the target is $x_1-(1-\sigma_{\min})x_0=3+0.99=3.99$, almost the pure $x_1-x_0=4$. Setting $\sigma_{\min}=0$ gives $4$ exactly.

**Rectified Flow (Liu, Gong, Liu, eq. 1, 2, 3).**

$$\begin{aligned}
\min_v &\int_0^1 \mathbb E\Big[\big\|(X_1-X_0)-v(X_t,t)\big\|^2\Big]dt,\qquad X_t=tX_1+(1-t)X_0,\\
v^X(x,t)&=\mathbb E\big[X_1-X_0\mid X_t=x\big],\\
S(Z)&=\int_0^1\mathbb E\Big[\big\|(Z_1-Z_0)-\dot Z_t\big\|^2\Big]dt .
\end{aligned}$$

**Reading it like a sentence**
- Line 1: the same regression as above, with $(X_0,X_1)$ any coupling of the two distributions (usually independent). The paper says the objective can be solved with any stochastic optimizer [3].
- Line 2: the exact minimizer is "the average direction of all straight lines through this point at this time".
- Line 3: straightness $S$ measures how much a path's instantaneous velocity differs from its overall displacement. $S=0$ means exactly straight at constant speed, so **one Euler step** $Z_1=Z_0+v(Z_0,0)$ is exact.
- Theorem 3.3: the rectified flow keeps the marginal law at every time, $\mathrm{Law}(Z_t)=\mathrm{Law}(X_t)$. Theorem 3.5: its coupling $(Z_0,Z_1)$ has lower-or-equal transport cost for every convex cost. Theorem 3.7: $\min_{k\le K}S(Z^k)\le \mathbb E\|X_1-X_0\|^2/K$, i.e. repeated reflow provably drives straightness toward zero.

**In numbers.** Eq. 2 at $x=0.5,\ t=0.5$ in the two-point example gives $v^X=0.982\cdot3+0.018\cdot(-5)=2.856$. Straightness (eq. 3) in the chapter's 1-D mixture toy: $S=1.059$ for the first flow. Shape check: $v(x,t)$ maps $\mathbb R^d\times[0,1]\to\mathbb R^d$.

**Reflow (Rectified Flow Algorithm 1).** Train $v$ on pairs $(X_0,X_1)$; simulate the ODE from noise to get new pairs $(Z_0^1,Z_1^1)$; train a new $v$ on *those* pairs, and repeat: $Z^{k+1}=\texttt{RectFlow}((Z_0^k,Z_1^k))$.

**Reading it like a sentence**
- Each round replaces random pairings by the pairings the previous flow actually produced. Those pairings never cross (an ODE cannot make two paths cross), so the next regression target has less averaging at crossings and the field is straighter.
- The paper warns that too many reflows accumulate estimation error and recommends distillation only as a last stage [3].

**In numbers.** In the toy mixture (modes at $\pm2$) reflow lowers the transport cost $\mathbb E|Z_1-Z_0|^2$ from $5.09$ (independent pairing) to $1.54$ and straightness from $1.059$ to about $0$. With one Euler step the sampling error ($W_1$) goes from $2.00$ to $0.03$, which is the sampling-noise floor of the experiment.

**Sampling.** Draw $z_0\sim\mathcal N(0,I)$ and integrate. With $N$ Euler steps and $h=1/N$:

$$z_{k+1}=z_k+h\,v_{kh}(z_k),\qquad k=0,\dots,N-1 .$$

- Fewer steps means bigger discretization error, which is large for curved fields and zero for exactly straight ones.

**In numbers.** Toy mixture, exact field: $N=1$ step gives $W_1=2.00$ (all samples collapse to the data mean 0), $N=2$: $0.61$, $N=4$: $0.22$, $N=8$: $0.12$, $N=16$: $0.07$, $N=64$: $0.04$. Real-world cost: the paper's tables list, for CIFAR-10, NFE (network evaluations of the adaptive solver) of $142$ for FM with OT path versus $274$ for the DDPM row; for ImageNet-32, $122$ versus $262$; for ImageNet-64, $138$ versus $264$. Ratios (our arithmetic): $1.93\times$, $2.15\times$, $1.91\times$. If you generated 10,000 CIFAR-10 images, that is $10{,}000\cdot142=1.42$ million network calls versus $2.74$ million. These are reported values with different solvers, not a controlled speed benchmark [1].

## Derive it step by step: why the conditional loss has the same gradient

Fix a time $t$ and write $p=p_t$. We want to show $\nabla_\theta\mathcal L_{\text{CFM}}=\nabla_\theta\mathcal L_{\text{FM}}$. Every line below is one step; the numbers refer to the two-point example at $x=0.5$, $t=0.5$ (lines with velocities $3$ and $-5$, weights $0.982$, $0.018$, marginal $u=2.856$).

1. **Expand both squares.** $\|v-u\|^2=\|v\|^2-2\langle v,u\rangle+\|u\|^2$ and $\|v-u(\cdot|x_1)\|^2=\|v\|^2-2\langle v,u(\cdot|x_1)\rangle+\|u(\cdot|x_1)\|^2$. (Just algebra.)
2. **The last terms do not depend on $\theta$.** $u$ is not a network, so $\|u\|^2$ and $\|u(\cdot|x_1)\|^2$ vanish under $\nabla_\theta$. Check: they are $2.856^2=8.157$ and $0.982\cdot9+0.018\cdot25=9.288$, constants.
3. **The first terms agree.** $\mathbb E_{p_t(x)}\|v(x)\|^2=\int\|v(x)\|^2p_t(x)dx$ and $p_t(x)=\int p_t(x|x_1)q(x_1)dx_1$ (eq. 6), so swapping the order of integration (Fubini) gives $\mathbb E_{q(x_1)p_t(x|x_1)}\|v(x)\|^2$. Both are the same average.
4. **The cross terms agree.** Start from $\mathbb E_{p_t(x)}\langle v,u_t(x)\rangle=\int\big\langle v(x),\,u_t(x)\big\rangle p_t(x)dx$.
5. Insert eq. 8: $u_t(x)p_t(x)=\int u_t(x|x_1)p_t(x|x_1)q(x_1)dx_1$ - the factor $p_t(x)$ cancels the denominator. So the integral equals $\int\big\langle v(x),\int u_t(x|x_1)p_t(x|x_1)q(x_1)dx_1\big\rangle dx$.
6. Move $v(x)$ inside the inner integral and swap the order of integration: $\iint\langle v(x),u_t(x|x_1)\rangle p_t(x|x_1)q(x_1)dx_1dx=\mathbb E_{q(x_1)p_t(x|x_1)}\langle v,u_t(x|x_1)\rangle$. This is exactly the CFM cross term. Check in numbers: for a network value $v=0$ both cross terms are $0$; for $v=1$ the FM cross term is $1\cdot2.856$ and the CFM one is $0.982\cdot3+0.018\cdot(-5)=2.856$.
7. **Conclude.** $\mathcal L_{\text{CFM}}=\mathcal L_{\text{FM}}+C$ with $C=\mathbb E\|u(x|x_1)\|^2-\mathbb E\|u(x)\|^2$ independent of $\theta$. Check: $9.288-8.157=1.131$. Hence the gradients are equal (Theorem 2).

**Try to reconstruct it yourself.** (a) Which two facts about the mixture (eq. 6 and eq. 8) make steps 3 and 5 work? (b) Where would the proof fail if the marginal field were a plain average of the conditional fields (weights $\tfrac12,\tfrac12$)? (c) With $v=0$ at $x=0.5,\ t=0.5$, what is the constant $C$?

<details><summary>Show solution</summary>

(a) Eq. 6 gives the equality of the $\|v\|^2$ terms; eq. 8 (the Bayes weights) gives the equality of the cross terms. (b) Step 5 would fail: with equal weights the identity $u\,p=\int u(\cdot|x_1)p(\cdot|x_1)q$ is false, so the cross terms differ; here the plain average would be $(3-5)/2=-1$ instead of $2.856$. (c) $C=9.288-8.157=1.131$ (because $\mathbb E\|u(x|x_1)\|^2=0.982\cdot9+0.018\cdot25$ and $u^2=2.856^2$).
</details>

## A tiny worked example by hand

**(a) One training triple.** Noise $x_0=-1$, data $x_1=3$, time $t=0.25$. Then $x_t=(1-0.25)(-1)+0.25\cdot3=-0.75+0.75=0$ and the target is $x_1-x_0=4$. If the network says $v=2.5$, the squared error is $(2.5-4)^2=2.25$.

**(b) The averaging at a crossing.** Let data be two points $x_1\in\{-2,+2\}$ with probability $1/2$ each and $x_0\sim\mathcal N(0,1)$. Stand at $x=0.5$ at time $t=0.5$. Two straight lines can pass through here:

| comes from | the noise start $x_0=(x-t x_1)/(1-t)$ | its velocity $x_1-x_0$ | density of that $x_0$ |
|---|---|---|---|
| $x_1=+2$ | $(0.5-1)/0.5=-1$ | $2-(-1)=3$ | $\varphi(-1)=0.24197$ |
| $x_1=-2$ | $(0.5+1)/0.5=3$ | $-2-3=-5$ | $\varphi(3)=0.00443$ |

(The Jacobian factor $1/(1-t)$ is the same for both, so it cancels in the weights.) Weights: $0.24197/(0.24197+0.00443)=0.9820$ and $0.0180$. Marginal velocity:

$$u_{0.5}(0.5)=0.9820\cdot3+0.0180\cdot(-5)=2.856 .$$

The network cannot output 3 *and* -5 at the same place, so the best constant is 2.856. Check with the loss: $0.9820(2.856-3)^2+0.0180(2.856+5)^2=1.130$, versus $1.151$ if it outputs 3 and $9.288$ if it outputs 0. The minimum of the CFM regression is the marginal velocity, which is Theorem 2 in miniature.

**(c) Euler steps on a straight line.** With a single data point $x_1=2$ and $\sigma_{\min}=0$, the conditional field is $u_t(x\mid x_1)=(x_1-x)/(1-t)$ (eq. 21). Starting at $x=-1$ with two Euler steps ($h=0.5$): first $x=-1+0.5\cdot\frac{2-(-1)}{1}=0.5$; then $x=0.5+0.5\cdot\frac{2-0.5}{0.5}=2.0$. Exactly the target, because the path is straight at constant speed.

## What actually changed vs. before

| | Max-likelihood CNF | Diffusion (score matching) | Flow Matching / Rectified Flow |
|---|---|---|---|
| Training needs ODE simulation? | Yes (paper) | No | No ("simulation-free") |
| Regression target | - | noise / score, time-varying | velocity; for the OT path constant direction $x_1-x_0$ |
| Path shape | learned | curved (can overshoot, per FM paper) | straight conditional paths; marginal field is not guaranteed straight |
| Reaches exact noise in finite time? | - | No, only approximately (FM paper) | Yes, you set $\mu_t,\sigma_t$ directly |
| Fewer steps via straightening | - | - | reflow (Rectified Flow) |

Reported results from the Flow Matching paper (CIFAR-10, ODE solver dopri5 at tolerance 1e-5, so "NFE" means function evaluations needed by the adaptive solver): FM with the OT path - NLL 2.99, FID 6.35, NFE 142; FM with the diffusion path - NLL 3.10, FID 8.06, NFE 183; the paper's DDPM row lists NLL 3.12, FID 7.48, NFE 274. We quote these as reported and have not re-run them [1]. The paper also reports (Figure 4) that FM with OT sampled with the midpoint scheme is more efficient at small NFE than the diffusion-path version on a 2-D checkerboard.

## Run it yourself

`book/code/ch58_flow_matching.py` (numpy/scipy; about 20 seconds; saves a figure to `/tmp`). It uses 1-D data, a mixture of two Gaussians at $\pm2$ with standard deviation 0.3, and noise $\mathcal N(0,1)$.

1. **Closed-form velocity.** For a Gaussian mixture the marginal velocity $\mathbb E[x_1-x_0\mid x_t]$ is available exactly (Gaussian conditioning plus Bayes weights). The script compares it with a binned regression of the CFM target: at $t=0.5$, $x=1.5$ it prints binned $+1.171$ vs closed form $+1.165$; at $x=0.5$ it prints $+2.653$ vs $+2.652$.
2. **Theorem 2 numerically.** For a linear model $v=a+bx$ at $t=0.5$ the CFM gradient is $(0.611,-4.873)$ and the FM gradient is $(0.603,-4.868)$ - equal up to Monte Carlo noise - while the two *losses* differ by about $1.46$, matching the constant $\mathbb E\|u(x\mid x_1)-u(x)\|^2\approx1.44$.
3. **Euler steps.** Sampling with the exact field, the 1-Wasserstein distance to the data falls with more steps (2.001 at 1 step, 0.613 at 2, 0.216 at 4, 0.122 at 8, 0.074 at 16, 0.040 at 64). One step collapses all samples to a single point (std 0.000): at $t=0$ the field is $\mathbb E[x_1]-x_0$, so one step lands on the data mean, the "average of all lines" problem from the diagram. The floor near 0.03 at many steps is sampling noise from the finite sample sizes.
4. **Reflow.** In one dimension the rectified coupling is the monotone quantile map, so the second round can be computed exactly without learning noise. Straightness drops from $S=1.059$ for the first flow to $S\approx0$ for the second; with one Euler step the first flow has $W_1=2.001$ but the second has $0.033$ (the same noise floor); the transport cost $\mathbb E|Z_1-Z_0|^2$ falls from 5.09 (independent pairing) to 1.54. Caveat: this is the idealized, learning-error-free case of the paper's Theorem 3.7 intuition; real networks accumulate error, as the paper says.

## Why it matters / what to remember

- Flow matching turns generative modeling into **plain regression**: sample a time, interpolate a noise and a data point, regress the velocity $x_1-x_0$.
- The conditional loss works because its gradient equals the intractable marginal loss's gradient (Theorem 2); the network learns the *Bayes-weighted average* of the lines through each point.
- You choose the path. Diffusion paths are one choice; the straight OT-style path is simpler and, in the paper's CIFAR-10 ablation, cheaper to sample.
- Reflow makes the learned coupling deterministic and cheaper (lower convex transport cost) and straighter, enabling very few sampling steps; distillation can finish the job.
- The ODE view means sampling is deterministic: the same noise always gives the same sample, and likelihoods can be computed with the CNF formula (the paper's Appendix C).

## Common misunderstandings

- "Straight paths mean one step is enough." Only the *conditional* paths are straight. The marginal field averages many lines and is generally curved, so the first flow still needs many steps (Part 3 of the script: one step lands on the data mean).
- "The target $x_1-x_0$ is noisy, so the loss can never reach zero." Correct, and harmless: the loss has an irreducible floor (the constant in Theorem 2) but the minimizer is still the right marginal field.
- "Flow matching is a different thing from diffusion." With a diffusion conditional path it recovers the probability-flow ODE field (FM paper, Appendix D); what changes is the freedom to pick the path and the simulation-free regression loss.
- "Rectified flow and flow matching are the same paper." The linear-path loss coincides, but Rectified Flow's contributions are the arbitrary-distribution transport view, the transport-cost and straightness theorems, and reflow/distillation.
- "More reflow is always better." The paper itself warns that too many reflow steps accumulate error in the estimated field.

## Check your understanding

**1.** With $\sigma_{\min}=0$, $x_0=2$, $x_1=-1$, $t=0.4$, compute $x_t$ and the regression target.

<details><summary>Show solution</summary>

$x_t=(1-0.4)\cdot2+0.4\cdot(-1)=1.2-0.4=0.8$. The target is $x_1-x_0=-1-2=-3$, independent of $t$.
</details>

**2.** The data is a single point $x_1=2$ and noise is $x_0\sim\mathcal N(0,1)$. What does the optimal marginal field $v_t(x)$ equal, and how many Euler steps does sampling need?

<details><summary>Show solution</summary>

Given only one data point, every line ends at 2, so $x_0=(x-2t)/(1-t)$ and $v=x_1-x_0=2-(x-2t)/(1-t)=(2-x)/(1-t)$ (eq. 21 with $\sigma_{\min}=0$). Each path is exactly straight at constant speed, so one Euler step from $x_0$ gives $x_0+(2-x_0)=2$. The distribution is a point, so no averaging happens at all.
</details>

**3.** At $t=0.5$, $x=0.5$ in the two-point example, suppose the data point probabilities were $0.9$ for $+2$ and $0.1$ for $-2$. What is the marginal velocity?

<details><summary>Show solution</summary>

Weights are prior times density: $0.9\cdot0.24197=0.21777$ and $0.1\cdot0.004432=0.000443$. Normalized: $0.99797$ and $0.00203$. Velocity $=0.99797\cdot3+0.00203\cdot(-5)=2.984$ (to three decimals). The prior of the far-away mode barely matters because its line passes through $x$ only when $x_0=3$, which is rare.
</details>

**4.** Explain in two sentences why the cross term in the proof of Theorem 2 forces the Bayes weights $p_t(x\mid x_1)q(x_1)/p_t(x)$ in the marginal field.

<details><summary>Show solution</summary>

The cross term of the FM loss is $\mathbb E_{p_t(x)}\langle v,u_t(x)\rangle$ and that of the CFM loss is $\mathbb E_{q(x_1)p_t(x\mid x_1)}\langle v,u_t(x\mid x_1)\rangle$. These are equal for all $v$ only if $u_t(x)p_t(x)=\int u_t(x\mid x_1)p_t(x\mid x_1)q(x_1)dx_1$, which is eq. 8 after dividing by $p_t(x)$.
</details>

**5.** A flow has $S(Z)=0$. How many Euler steps are needed for an exact sample, and why can reflow not usually reach $S=0$ in practice?

<details><summary>Show solution</summary>

One step: $Z_1=Z_0+v(Z_0,0)$ is exact when $v=Z_1-Z_0$ along each path. In practice $v$ is a learned network, so each reflow round carries approximation error (the paper cautions about accumulating estimation error), and the theory only gives $\min_k S(Z^k)\le \mathbb E\|X_1-X_0\|^2/K$.
</details>

## Source papers

- arXiv 2210.02747, *Flow Matching for Generative Modeling*, Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le. Seen: abs page and HTML full text; v1 submitted 6 Oct 2022, a v2 also exists (we read the current HTML text).
- arXiv 2209.03003, *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, Xingchao Liu, Chengyue Gong, Qiang Liu. Seen: abs page and HTML full text; v1 submitted 7 Sep 2022, no later version listed.
- Equation numbers above are from the HTML text we read; venue and affiliation details were not checked and are omitted.
- Reading order: Flow Matching Sections 2-4 and Figure 2-3 (about 8 pages), then Rectified Flow Section 2.1-2.2 and Figure 3, then the theorem statements of Rectified Flow Section 3.

## What's next

Chapter 28 gives the diffusion/score-matching view that this chapter generalizes; next, Chapter 59 surveys more recent algorithms in a one-page-each format.

## References

[1] Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., Le, M. (2023). Flow Matching for Generative Modeling. *International Conference on Learning Representations (ICLR 2023)*. arXiv:2210.02747 (v1 6 Oct 2022, v2 8 Feb 2023; v2 read). <https://arxiv.org/abs/2210.02747>

[2] Chen, R. T. Q., Rubanova, Y., Bettencourt, J., Duvenaud, D. (2018). Neural Ordinary Differential Equations. *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*. <https://arxiv.org/abs/1806.07366>

[3] Liu, X., Gong, C., Liu, Q. (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. *International Conference on Learning Representations (ICLR 2023)*. arXiv:2209.03003 (v1, 7 Sep 2022, read). <https://arxiv.org/abs/2209.03003>
