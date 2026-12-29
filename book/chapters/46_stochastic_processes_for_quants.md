# Chapter 46: Stochastic Processes for Quants - Poisson, Brownian Motion, Martingales

## The idea this chapter builds toward

Until now, almost every random object in this book was a single number or a fixed-length vector: a sample mean, a coefficient, a loss. But prices, queues, gradient-descent trajectories and the noising steps of a diffusion model are random objects that **unfold in time**. A **stochastic process** is simply a collection of random variables $X_t$ indexed by time, and three families of processes carry almost all of the weight in quantitative finance and in modern generative modelling: the **Poisson process** (random events arriving in time), **Brownian motion** (the continuous limit of a random walk) and **martingales** (the mathematical formalization of a fair game). Chapter 24's Markov chains were the discrete-time, finite-state warm-up; this chapter is the continuous-time payoff, and it is exactly the vocabulary that quant interviews and the diffusion models of Chapter 28 share.

> **Intuition, in one breath:** a Poisson process counts surprise arrivals, Brownian motion is what a coin-flip walk looks like from far away, and a martingale is a game in which your best forecast of tomorrow's wealth is today's wealth - and almost every pricing and stopping-time trick is a clever use of that single sentence.

We deliberately avoid measure theory. Every claim below is either derived with elementary algebra or checked by the companion script, so you can trust it without taking a graduate course first.

## The Poisson process: counting random arrivals

A **Poisson process** with rate $\lambda$ counts events that arrive independently and at a constant average speed. Let $N(t)$ be the number of arrivals in $[0,t]$. It is defined by three properties: $N(0)=0$, **independent increments** (counts in disjoint time windows are independent), and $N(t)-N(s)\sim\text{Poisson}(\lambda(t-s))$ [1, 2]. The distribution of the count follows from Chapter 5's Poisson formula:

$$P\big(N(t)=k\big) = e^{-\lambda t}\,\frac{(\lambda t)^k}{k!}, \qquad \mathbb{E}[N(t)] = \operatorname{Var}\big(N(t)\big) = \lambda t.$$

**Reading it piece by piece:**
- **$\lambda$** - the arrival rate, the average number of events per unit time (for example 3 trades per hour).
- **$\lambda t$** - the expected count over a window of length $t$; the Poisson distribution has its mean and variance equal.
- **$e^{-\lambda t}$** - the probability of seeing zero events, which is also the probability that the first arrival comes after time $t$.
- **$(\lambda t)^k/k!$** - the weight for exactly $k$ events, the same shape as the Poisson pmf you already know.

The same process can be described the other way round, by **waiting times**. The gaps between successive arrivals are independent $\text{Exponential}(\lambda)$ random variables, with mean $1/\lambda$ and the memoryless property $P(T>s+t\mid T>s)=P(T>t)$ from Chapter 6. This duality (counts are Poisson, gaps are exponential) is the single most useful fact about the process.

### Thinning and merging - why Poisson processes compose so nicely

Two operations show up constantly in interview problems:

- **Thinning.** Keep each arrival independently with probability $p$. The kept arrivals form a Poisson process of rate $p\lambda$, the discarded ones form an independent Poisson process of rate $(1-p)\lambda$. The independence is the surprising part [1].
- **Merging (superposition).** Add two independent Poisson processes with rates $\lambda_1,\lambda_2$. The result is Poisson with rate $\lambda_1+\lambda_2$, and any given arrival came from stream 1 with probability $\frac{\lambda_1}{\lambda_1+\lambda_2}$, independently of everything else [1]. This is a "race of exponentials":

$$P(T_1<T_2) = \int_0^\infty \lambda_1 e^{-\lambda_1 s}\,e^{-\lambda_2 s}\,ds = \frac{\lambda_1}{\lambda_1+\lambda_2}, \qquad \min(T_1,T_2)\sim\text{Exp}(\lambda_1+\lambda_2).$$

**Reading it piece by piece:**
- **$\lambda_1 e^{-\lambda_1 s}$** - the density that stream 1 fires exactly at time $s$.
- **$e^{-\lambda_2 s}$** - the probability that stream 2 has not fired by then.
- **Integrating over $s$** - summing over every possible winning time, which collapses to the ratio of rates.
- **$\min(T_1,T_2)$** - the time until the first merged arrival, which is exponential with the summed rate.

<div class="lab" data-lab="random-walk"></div>

## Worked example - a Poisson process, by hand

A market maker sees trades arriving at rate $\lambda=3$ per hour. **Question 1:** what is the probability of exactly 5 trades in the next hour? $\lambda t = 3$, so

$$P(N(1)=5) = e^{-3}\frac{3^5}{5!} = 0.049787 \times \frac{243}{120} = 0.049787\times 2.025 = 0.1008.$$

**Question 2:** each trade is independently "informed" (toxic) with probability $1/3$. How many informed trades per hour, and are they related to the uninformed ones? By thinning, informed trades form a Poisson process of rate $3\times\frac13=1$ per hour, uninformed trades have rate $2$, and the two counts are **independent** - knowing that you saw many informed trades tells you nothing about the uninformed count. The script confirms a correlation of $0.001$ between the simulated streams.

**Question 3:** a second venue sends orders at rate $2$ per hour, and the first venue at rate $3$. What is the chance that the next order overall comes from the second venue, and how long until it arrives? Merged rate $5$, so $P=\frac{2}{5}=0.4$ for the second venue and the expected wait is $\frac15=0.2$ hours (12 minutes). Simulation gives $0.402$ and $0.201$.

**Takeaway: Poisson arithmetic is rate arithmetic - split rates by thinning, add rates by merging, and treat counts as Poisson while treating gaps as exponential.**

## From a random walk to Brownian motion

Take a simple random walk with steps $\pm1$ (Chapter 24's walk, and the lab above). After $n$ steps its variance is $n$. To get a continuous limit, shrink space and time together: let steps be $\pm\sqrt{\Delta t}$ taken every $\Delta t$. After time $t=n\Delta t$,

$$W_t \approx \sqrt{\Delta t}\sum_{i=1}^{n}\xi_i, \qquad \operatorname{Var}(W_t) = \Delta t\cdot n = t, \qquad W_t\xrightarrow{\;d\;}N(0,t),$$

where the $\xi_i$ are independent fair $\pm1$ signs and the last step is the Central Limit Theorem of Chapter 8. The limit is **standard Brownian motion** $W_t$, characterized by $W_0=0$, independent increments, $W_t-W_s\sim N(0,t-s)$ and continuous paths (Chapter 3 of [3]).

**Reading it piece by piece:**
- **$\sqrt{\Delta t}$** - the step size; it must scale like the square root of time, otherwise the variance would explode or vanish.
- **$\sum\xi_i$** - the raw random walk, with variance $n$.
- **$\operatorname{Var}(W_t)=t$** - uncertainty grows linearly in time, so the standard deviation grows like $\sqrt t$ (the root-time rule used to scale volatility from daily to annual).
- **$N(0,t-s)$ increments** - the change over any window is Gaussian with variance equal to its length, independent of the past.

<div class="lab" data-lab="brownian-paths"></div>

### Quadratic variation - the fact that makes stochastic calculus different

Ordinary smooth curves satisfy $(dx)^2\approx 0$ because $dx\sim dt$. Brownian motion does not: its increments are of size $\sqrt{dt}$, so $(dW)^2\sim dt$ is **not negligible** [3]. Over $[0,T]$ with $n$ steps,

$$\sum_{i=1}^{n}\big(W_{t_i}-W_{t_{i-1}}\big)^2 \;\longrightarrow\; T, \qquad\text{while}\qquad \sum_{i=1}^{n}\big|W_{t_i}-W_{t_{i-1}}\big|\;\longrightarrow\;\infty.$$

**Reading it piece by piece:**
- **The squared sum** - called the **quadratic variation**; it converges to the elapsed time $T$, so $(dW)^2=dt$ is a deterministic rule of thumb.
- **The absolute sum** - the total variation, which diverges like $\sqrt{n}$, meaning a Brownian path is continuous but infinitely wiggly and nowhere differentiable.
- **Consequence** - second-order terms in a Taylor expansion no longer vanish, which is exactly where Ito's lemma comes from.

For our $\pm\sqrt{\Delta t}$ walk with $n=1000$ steps over $T=1$, every step squares to exactly $0.001$, so the sum is exactly $1$ on every single path (the script prints std $0.0000$), while the total variation is $1000\times\sqrt{0.001}=\sqrt{1000}=31.62$ and keeps growing with $n$. Another useful property is the **reflection principle** [3]: $P\big(\max_{s\le t}W_s>a\big)=2P(W_t>a)$. For $a=1,t=1$ this is $2\times0.1587=0.3173$, and the discretized walk gives $0.3119$ (slightly lower because a discrete walk can step over the barrier unobserved).

## Geometric Brownian motion and lognormal prices

Prices cannot go negative and move in percentages, so quants model returns, not price changes. **Geometric Brownian motion** (GBM), the model underlying Black-Scholes [4], says the relative change over a tiny window is a drift plus noise:

$$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t.$$

**Reading it piece by piece:**
- **$\mu$** - the expected return per unit time (drift).
- **$\sigma$** - the volatility, the standard deviation of the return per $\sqrt{\text{unit time}}$.
- **$S_t\,dt$ and $S_t\,dW_t$** - both terms scale with the current price, so a 1% move means the same thing at any price level.
- **$dW_t$** - Brownian increment, of size $\sqrt{dt}$, supplying the randomness.

### Ito's lemma, with no measure theory

To solve the equation we need the chain rule for a function of $S_t$. Taylor-expand $f(S+dS)$ to second order and substitute the one rule from the previous section, $(dW)^2=dt$ (the other products, $dt\,dW$ and $(dt)^2$, are of smaller order and vanish). Ito's lemma [3, 5] for $f(S_t)$ then reads

$$df = f'(S)\,dS + \tfrac12 f''(S)\,(dS)^2 = \Big(\mu S f' + \tfrac12\sigma^2S^2 f''\Big)dt + \sigma S f'\,dW_t.$$

**Reading it piece by piece:**
- **$f'(S)\,dS$** - the ordinary chain-rule term you know from calculus.
- **$\tfrac12 f''(S)\,(dS)^2$** - the new correction; since $(dS)^2=\sigma^2S^2\,dt$, it contributes a deterministic drift of size $\tfrac12\sigma^2S^2f''$.
- **The $dt$ bracket** - total drift: the original one plus the convexity correction.
- **$\sigma S f'\,dW_t$** - the surviving random part.

Apply it to $f=\ln S$ (so $f'=1/S$ and $f''=-1/S^2$): the convexity term is $-\tfrac12\sigma^2$, giving

$$d\ln S_t = \big(\mu-\tfrac12\sigma^2\big)dt + \sigma\,dW_t \quad\Longrightarrow\quad S_T = S_0\exp\!\Big(\big(\mu-\tfrac12\sigma^2\big)T+\sigma\sqrt T\,Z\Big),\ Z\sim N(0,1).$$

So $\ln S_T$ is Normal and $S_T$ is **lognormal**. The $-\tfrac12\sigma^2$ is not a typo: volatility *drags down* the typical (median) growth rate even when the expected price still grows at rate $\mu$, because $\mathbb E[e^{\sigma\sqrt T Z}]=e^{\sigma^2T/2}$ exactly compensates (Jensen's inequality, met again in Chapter 31). The key moments are

$$\mathbb E[S_T]=S_0e^{\mu T},\qquad \operatorname{median}(S_T)=S_0e^{(\mu-\sigma^2/2)T},\qquad \mathbb E[S_T^2]=S_0^2e^{(2\mu+\sigma^2)T}.$$

## Worked example - GBM numbers, by hand

Let $S_0=100$, $\mu=8\%$, $\sigma=20\%$, $T=1$ year. **Mean:** $100e^{0.08}=108.33$. **Median:** the log-drift is $0.08-\tfrac12(0.04)=0.06$, so $100e^{0.06}=106.18$ - the median is below the mean, the signature of a right-skewed lognormal. **Variance:** $\mathbb E[S_T^2]=10000\,e^{0.2}=12214.03$, so $\operatorname{Var}=12214.03-108.33^2=478.9$ and the standard deviation is about $21.9$. **A tail probability:** $P(S_T>110)=P\big(Z>d\big)$ with

$$d=\frac{\ln(110/100)-0.06}{0.2\sqrt1}=\frac{0.09531-0.06}{0.2}=0.1766,\qquad P=1-\Phi(0.1766)=1-0.5701=0.4299.$$

A million-path simulation returns mean $108.34$, median $106.18$, variance $478.8$ and $P=0.4300$ - the formulas are verified. Notice the interview trap: the probability of ending above the *mean* is not $50\%$ but $P(S_T>108.33)=1-\Phi\big(\tfrac{0.08-0.06}{0.2}\big)=0.4602$, since the median sits lower.

**Takeaway: Ito's lemma is just a second-order Taylor expansion plus the rule $(dW)^2=dt$, and its most important output is the $-\tfrac12\sigma^2$ drag that separates the median path from the mean.**

## Martingales: the mathematics of a fair game

A process $M_t$ is a **martingale** [6] if, given everything known up to time $s$, the expected future value equals the current value:

$$\mathbb{E}\big[M_t\mid\mathcal F_s\big]=M_s\quad\text{for all }t\ge s,\qquad\text{so in particular}\quad \mathbb E[M_t]=M_0.$$

**Reading it piece by piece:**
- **$\mathcal F_s$** - the information available at time $s$ (the history of the process up to then).
- **$\mathbb E[M_t\mid\mathcal F_s]=M_s$** - the best forecast of the future is the present; no strategy based on the past can predict gains.
- **$\mathbb E[M_t]=M_0$** - the unconditional expectation never moves, the fair-game property.

Examples: a fair-coin random walk $S_n$; Brownian motion $W_t$; $W_t^2-t$ (because $\mathbb E[W_t^2]=t$, subtracting $t$ removes the drift); the exponential martingale $\exp(\sigma W_t-\tfrac12\sigma^2t)$ (GBM with $\mu=0$); and for a biased walk with up-probability $p$, $q=1-p$, the process $(q/p)^{S_n}$.

### Optional stopping - turning a martingale into a calculator

If $\tau$ is a **stopping time** (a rule that decides whether to stop using only information available so far, such as "stop when wealth first hits 0 or $N$"; see [6] for the theorem and its conditions) and the stopped process is well behaved (bounded, or $\tau$ has finite expectation with bounded steps), then

$$\mathbb E[M_\tau]=\mathbb E[M_0].$$

**Reading it piece by piece:**
- **$\tau$** - the random stopping time; it may not peek into the future.
- **$M_\tau$** - the value of the martingale at the moment you stop.
- **The equation** - you cannot beat a fair game by choosing when to quit. Without the "well behaved" condition it fails (the double-up strategy "bet until you win" seems to beat a fair game, but needs unbounded credit).

## Worked example - gambler's ruin by optional stopping

You start with $\$3$, bet $\$1$ on fair coin flips, and stop at $\$0$ or $\$10$. The wealth $S_n$ is a martingale and $\tau$ is bounded in practice by the two barriers, so $\mathbb E[S_\tau]=S_0=3$. Writing $P_{\text{win}}$ for the chance of reaching 10: $10\,P_{\text{win}}+0\,(1-P_{\text{win}})=3$, so $P_{\text{win}}=0.3$. No recursion needed.

For the **expected duration**, use the martingale $S_n^2-n$: $\mathbb E[S_\tau^2]-\mathbb E[\tau]=S_0^2=9$. Since $\mathbb E[S_\tau^2]=100\times0.3=30$, we get $\mathbb E[\tau]=30-9=21$, which matches the general formula $i(N-i)=3\times7=21$ [7] (simulation: $20.84$).

For an **unfair game** with $p=0.48$, $q=0.52$ the wealth is no longer a martingale but $M_n=(q/p)^{S_n}$ is. With $r=q/p=1.0833$, optional stopping gives $r^3=P_{\text{win}}\,r^{10}+(1-P_{\text{win}})\cdot1$, hence

$$P_{\text{win}}=\frac{1-r^{3}}{1-r^{10}}=\frac{1-1.2714}{1-2.2265}=0.2213.$$

A tiny 2% disadvantage cuts the winning chance from $30\%$ to $22\%$ (simulation $0.2211$). The same trick on Brownian motion: starting at $0$ and stopping on exiting $(-a,b)$, $W_t$ gives $P(\text{hit }b)=\frac{a}{a+b}$ and $W_t^2-t$ gives $\mathbb E[\tau]=ab$.

<div class="lab" data-lab="gamblers-ruin"></div>

## Risk-neutral pricing on a binomial tree

Here is the idea that earns quants their salaries: **the price of a derivative is the discounted expectation of its payoff under a special probability measure in which discounted prices are martingales** [8, 9] - and that measure is generally not the real-world one.

Consider one period. A stock at $S_0=100$ goes to $110$ ($u=1.10$) or $90$ ($d=0.90$), cash grows by $r=5\%$, and a call with strike $100$ pays $10$ or $0$. Instead of guessing probabilities, **replicate** the option: hold $\Delta$ shares and borrow $L$ so that the portfolio matches the payoff in both states:

$$110\Delta-1.05L=10,\qquad 90\Delta-1.05L=0\quad\Longrightarrow\quad \Delta=0.5,\; L=42.857.$$

The cost today is $100(0.5)-42.857=7.143$. Now compute the same number as an expectation. Choose the probability $q$ that makes the stock's discounted price a martingale:

$$\begin{aligned}q&=\frac{(1+r)-d}{u-d}=\frac{1.05-0.90}{0.20}=0.75,\\[4pt] C_0&=\frac{q\cdot10+(1-q)\cdot0}{1+r}=\frac{7.5}{1.05}=7.1429.\end{aligned}$$

**Reading it piece by piece:**
- **$q$** - the **risk-neutral probability**, defined so that $\frac{q\,uS_0+(1-q)\,dS_0}{1+r}=S_0$, i.e. the discounted stock price is a martingale.
- **$(1+r)-d$ over $u-d$** - how far the risk-free growth sits inside the $[d,u]$ range.
- **$C_0$** - discounted expected payoff under $q$, which equals the cost of the replicating portfolio.
- **What is missing** - the real-world probability of an up move. If it were $0.6$, the real expected payoff would be $6$ and a naive discounted value $5.71$, but the no-arbitrage price remains $7.143$ because replication fixes the price regardless of beliefs.

### The limit: Black-Scholes

Chop one year into $n$ periods with $u=e^{\sigma\sqrt{\Delta t}}$, $d=1/u$ and $q=\frac{e^{r\Delta t}-d}{u-d}$ (the Cox-Ross-Rubinstein tree [10]). The log-price is then a random walk with variance $\sigma^2$ per year, which by the Brownian scaling above converges to GBM with drift $r$ under the risk-neutral measure. The tree price converges to the Black-Scholes formula [4, 10]; for $S_0=K=100$, $r=5\%$, $\sigma=20\%$, $T=1$ the exact value is $10.4506$ and the script prints

| $n$ | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|
| tree call | 12.1623 | 10.2534 | 10.4306 | 10.4486 |

so the binomial tree is a discretization of the very process of the previous sections.

## Connection to diffusion models (Chapter 28)

The forward noising process of a diffusion model is a discretized stochastic differential equation. With $\alpha_t=1-\beta_t$ the step is $x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\varepsilon$, which in continuous time becomes the **variance-preserving SDE** [11]

$$dx_t=-\tfrac12\beta(t)\,x_t\,dt+\sqrt{\beta(t)}\,dW_t.$$

**Reading it piece by piece:**
- **$-\tfrac12\beta(t)x_t\,dt$** - a mean-reverting drift pulling the data toward zero (an Ornstein-Uhlenbeck process, the "mean-reverting cousin" of Brownian motion).
- **$\sqrt{\beta(t)}\,dW_t$** - Brownian noise injected at an intensity set by the schedule.
- **Variance preserving** - the shrinkage and the noise are balanced so a unit-variance input stays at unit variance; this is the same bookkeeping as the $-\tfrac12\sigma^2$ in Ito's lemma.

With the linear schedule of Chapter 28 ($\beta$ from $10^{-4}$ to $0.02$ over $1000$ steps, as in [12]) the script finds $\bar\alpha_{1000}=4.0\times10^{-5}$, and data centred at $5$ with standard deviation $0.1$ becomes $N(0.04,1.00)$, essentially pure Gaussian noise. Generation runs the SDE backwards in time, using the learned score as the missing drift term [11], and Brownian scaling is why the noise std at the end is $\sqrt{1-\bar\alpha}\approx1$.

## Figures

The script saves a figure to `/tmp/ch46_fig.png`: sample paths of the scaled random walk on the left, and the right-skewed lognormal histogram of GBM terminal prices on the right.

## Run it yourself

`book/code/ch46_stochastic_processes_for_quants.py` reproduces every number in this chapter: the Poisson pmf with thinning and merging by simulation, the variance and quadratic variation of the scaled random walk, the GBM mean, median and tail probability, gambler's ruin (fair and unfair) with expected duration, the one-period tree price and its convergence to Black-Scholes, and the diffusion forward-process check. It runs headless in a few seconds.

```bash
python book/code/ch46_stochastic_processes_for_quants.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Diffusion and score-based models**: training and sampling are the forward and reverse-time SDE of this chapter; the Brownian increment and the Ito correction are literally the mathematics (Chapter 28).
- **SGD as a diffusion**: with small learning rates, minibatch noise makes the parameter trajectory a Brownian-driven process [13], which is why the learning rate controls the noise "temperature" (Chapters 22 and 35).
- **Martingale arguments in learning theory**: concentration bounds such as Azuma-Hoeffding [14, 15] and online-learning regret analyses are martingale results.
- **Event modelling**: Poisson and Hawkes [16] processes model arrivals of requests, clicks and trades, and underlie queueing for serving large models.

**In everyday, non-AI life:**

- **Waiting and queues**: the memoryless exponential gap explains why the bus you have waited 20 minutes for is not "due".
- **Investing**: the volatility drag $-\tfrac12\sigma^2$ is why a portfolio that alternates $+50\%$ and $-50\%$ loses money on average over time even though each year's mean return looks fine.

## Check your understanding

- Why must the random-walk step shrink like $\sqrt{\Delta t}$ and not like $\Delta t$ in order to get a non-trivial Brownian limit?
- Why is the median of a GBM price below its mean, and what does that say about the typical investor's outcome versus the average one?
- Explain in words why the real-world probability of an up-move does not appear in the binomial option price.

## Exercises

### Exercise 1 - Thinning
A shop receives customers as a Poisson process at 12 per hour, and each customer buys independently with probability $0.4$. What is the probability that nobody buys anything during the next 30 minutes?

<details><summary>Show solution</summary>

Buyers form a thinned Poisson process of rate $12\times0.4=4.8$ per hour. In half an hour the mean count is $2.4$. Here $4.8\times0.5=2.4$, so $P(\text{no buyers})=e^{-2.4}=0.0907$.

Sanity check by the long route: customers in 30 minutes have mean $6$; each is a non-buyer with probability $0.6$, so $P(\text{none})=\sum_k e^{-6}\frac{6^k}{k!}0.6^k=e^{-6}e^{3.6}=e^{-2.4}$. Both routes agree, as thinning promises.

</details>

### Exercise 2 - GBM probabilities
A stock has $S_0=50$, $\mu=5\%$, $\sigma=30\%$. Find the median and mean of $S_2$ and the probability that $S_2<45$.

<details><summary>Show solution</summary>

Log-drift: $\mu-\tfrac12\sigma^2=0.05-0.045=0.005$ per year, so the median is $50e^{0.005\times2}=50e^{0.01}=50.50$, and the mean is $50e^{0.05\times2}=50e^{0.1}=55.26$.

For the tail: $d=\frac{\ln(45/50)-0.01}{0.3\sqrt2}=\frac{-0.10536-0.01}{0.42426}=-0.2719$, so $P(S_2<45)=\Phi(-0.2719)=0.3928$. Even with a positive expected return, there is a nearly 40% chance of ending more than 10% lower after two years.

</details>

### Exercise 3 - Optional stopping for Brownian motion
A Brownian motion starts at $0$ and stops when it first hits $+3$ or $-2$. Find the probability it exits at $+3$ and the expected exit time.

<details><summary>Show solution</summary>

$W_t$ is a martingale, so $\mathbb E[W_\tau]=0$: $3p-2(1-p)=0$, which gives $p=\tfrac25=0.4$. For the time, $W_t^2-t$ is a martingale, so $\mathbb E[W_\tau^2]=\mathbb E[\tau]$. Now $\mathbb E[W_\tau^2]=9(0.4)+4(0.6)=3.6+2.4=6$, so $\mathbb E[\tau]=6=a\cdot b$ with $a=2,b=3$. This is the continuous twin of the gambler's ruin duration $i(N-i)$.

</details>

## What's next

Chapter 47 steps back from models to method: the twelve recurring techniques (symmetry, linearity, conditioning, martingales and more) that solve most quant-interview and research probability problems, each with a short worked example and pointers into the Probability Problem Bank.

## References

[1] Kingman, J. F. C. (1993). *Poisson Processes*. Oxford Studies in Probability 3. Oxford University Press (Clarendon Press). <https://openlibrary.org/works/OL4298027W>

[2] Grimmett, G. R., Stirzaker, D. R. (2020). *Probability and Random Processes*, 4th ed. Oxford University Press. <https://openlibrary.org/works/OL25253617W>

[3] Shreve, S. E. (2004). *Stochastic Calculus for Finance II: Continuous-Time Models*. Springer Finance. Springer. <https://openlibrary.org/works/OL20783587W>

[4] Black, F., Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. *Journal of Political Economy*, 81(3), 637-654. <https://doi.org/10.1086/260062>

[5] Itô, K. (1951). On a formula concerning stochastic differentials. *Nagoya Mathematical Journal*, 3, 55-65. <https://doi.org/10.1017/S0027763000012216>

[6] Williams, D. (1991). *Probability with Martingales*. Cambridge University Press. <https://openlibrary.org/works/OL6803554W>

[7] Feller, W. (1968). *An Introduction to Probability Theory and Its Applications, Volume 1*, 3rd ed. John Wiley & Sons. <https://openlibrary.org/works/OL29246736W>

[8] Harrison, J. M., Kreps, D. M. (1979). Martingales and arbitrage in multiperiod securities markets. *Journal of Economic Theory*, 20(3), 381-408. <https://doi.org/10.1016/0022-0531(79)90043-7>

[9] Shreve, S. E. (2004). *Stochastic Calculus for Finance I: The Binomial Asset Pricing Model*. Springer Finance. Springer. <https://openlibrary.org/works/OL6037042W>

[10] Cox, J. C., Ross, S. A., Rubinstein, M. (1979). Option pricing: A simplified approach. *Journal of Financial Economics*, 7(3), 229-263. <https://doi.org/10.1016/0304-405X(79)90015-1>

[11] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., Poole, B. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. *International Conference on Learning Representations (ICLR 2021)*. <https://arxiv.org/abs/2011.13456>

[12] Ho, J., Jain, A., Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://arxiv.org/abs/2006.11239>

[13] Mandt, S., Hoffman, M. D., Blei, D. M. (2017). Stochastic Gradient Descent as Approximate Bayesian Inference. *Journal of Machine Learning Research*, 18(134), 1-35. <https://arxiv.org/abs/1704.04289>

[14] Azuma, K. (1967). Weighted sums of certain dependent random variables. *Tohoku Mathematical Journal*, 19(3), 357-367. <https://doi.org/10.2748/tmj/1178243286>

[15] Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*, 58(301), 13-30. <https://doi.org/10.1080/01621459.1963.10500830>

[16] Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 58(1), 83-90. <https://doi.org/10.1093/biomet/58.1.83>
