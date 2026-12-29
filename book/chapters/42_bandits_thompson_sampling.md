# Chapter 42: Multi-Armed Bandits and Thompson Sampling - Exploration vs Exploitation

## The idea this chapter builds toward

Every method so far learned from a dataset that was already sitting there. But in many real systems the data you get depends on what you *choose to do*: show an ad and you learn whether *that* ad gets clicked, never whether the other ad would have. Chapter 17 taught you how to update a belief when data arrives; this chapter asks the harder question of which data to go and get. The simplest model of that problem is the **multi-armed bandit** - a row of slot machines with unknown payout rates, where every pull both earns money and teaches you something. Pull the arm that looks best (**exploit**) and you may be stuck with a mediocre arm forever; pull unfamiliar arms (**explore**) and you pay for information with lost reward. We will build three solutions of increasing elegance - epsilon-greedy, UCB1 (derived from Chapter 11-style concentration bounds), and **Thompson sampling** (Chapter 17's Beta posteriors turned into a decision rule) - and see why the best of them achieves regret that grows only like $\log T$.

> **Intuition, in one breath:** act optimistically (or randomly, in proportion to your own uncertainty) where you are unsure, so that every arm is tried exactly as often as its remaining chance of being the best deserves - no more, no less.

## The setup and the right yardstick: regret

There are $K$ arms. Arm $i$ pays a random reward with unknown mean $\mu_i$ (we use Bernoulli rewards - click or no click - throughout). At each round $t = 1,\dots,T$ you pick an arm $a_t$ and see only its reward. Let $\mu^* = \max_i \mu_i$ and define the **gap** $\Delta_i = \mu^* - \mu_i$. Total reward is a poor yardstick (it depends on how good the best arm is), so we measure **regret**: the reward lost relative to always playing the best arm.

$$R_T = T\mu^* - \mathbb{E}\Big[\sum_{t=1}^{T} \mu_{a_t}\Big] = \sum_{i=1}^{K} \Delta_i\,\mathbb{E}[N_i(T)].$$

**Reading it piece by piece:**
- **$T\mu^*$** - what an oracle who knew the best arm from the start would collect on average.
- **$\mathbb{E}[\sum_t \mu_{a_t}]$** - what your policy collects on average (expected mean reward of the arms it actually picked).
- **$N_i(T)$** - how many times arm $i$ was pulled in $T$ rounds.
- **$\Delta_i\,\mathbb{E}[N_i(T)]$** - the second form: every pull of a suboptimal arm costs exactly its gap, so regret is "gap times number of mistakes", summed over arms.

Two regimes matter. A policy with **linear** regret $R_T \propto T$ never stops making mistakes (it eventually locks onto the wrong arm, or explores forever at a fixed rate). A policy with **logarithmic** regret $R_T \propto \log T$ makes mistakes ever more rarely - the per-round loss $\to 0$. Chapter 9's law of large numbers is why this is possible at all: more pulls of an arm shrink the error of its sample mean like $1/\sqrt{n}$.

## Strategy 1: epsilon-greedy

Keep each arm's sample mean $\hat\mu_i$. With probability $1-\varepsilon$ pull $\arg\max_i \hat\mu_i$; with probability $\varepsilon$ pull a uniformly random arm. It is easy and a decent baseline, but the exploration is **blind**: a random pull is just as likely to hit an arm already known to be terrible as one that is truly uncertain. With a fixed $\varepsilon$ the policy wastes about $\varepsilon \cdot \frac1K\sum_i \Delta_i$ per round forever - **linear regret**. Decaying $\varepsilon_t \sim 1/t$ can repair this, but needs knowledge of the smallest gap to tune.

### Epsilon-greedy by hand

Take $\mu=(0.50,0.45,0.40,0.30)$, so the gaps are $\Delta=(0,\,0.05,\,0.10,\,0.20)$ with mean gap $0.0875$. Even after the policy has *perfectly* identified arm 1, an $\varepsilon=0.1$ rule still pulls a uniformly random arm 10% of the time, which costs on average $0.1\times 0.0875 = 0.00875$ reward per round. Over $T=100{,}000$ rounds that is $875$ units of regret that no amount of learning can remove - the signature of linear regret.

## Strategy 2: UCB1 - optimism in the face of uncertainty

Be smarter about *where* to explore: give each arm the benefit of the doubt in proportion to how little you know about it. Step 1 is Hoeffding's inequality for rewards in $[0,1]$: after $n$ pulls, the sample mean $\hat\mu$ of an arm with true mean $\mu$ satisfies

$$P\big(\mu \ge \hat\mu + \varepsilon\big) \le e^{-2n\varepsilon^2}.$$

Set the right side equal to a small failure probability $\delta_t$ and solve for $\varepsilon$. Choosing $\delta_t = t^{-4}$ (small enough that a union bound over rounds and arms stays summable) gives $e^{-2n\varepsilon^2} = t^{-4}$, hence $\varepsilon = \sqrt{2\ln t / n}$. That is a **confidence radius**: with overwhelming probability the true mean lies below $\hat\mu + \varepsilon$. UCB1 [1] pulls the arm with the highest such **upper confidence bound**:

$$a_t = \arg\max_i \left[\hat\mu_i + \sqrt{\frac{2\ln t}{N_i(t)}}\right].$$

**Reading it piece by piece:**
- **$\hat\mu_i$** - the exploitation term: how good arm $i$ has looked so far.
- **$\sqrt{2\ln t / N_i(t)}$** - the exploration bonus: large when the arm has few pulls $N_i$, shrinking as $1/\sqrt{N_i}$ (the same standard-error shrinkage as Chapter 11).
- **$\ln t$** - grows slowly with time, so an arm that has been ignored for a long while has its bonus creep back up until it must be re-tried.
- **$\arg\max$** - pick the most optimistic plausible arm. If it really is good you gain; if not, the pull shrinks its bonus and you learn.

### Why this yields logarithmic regret

A suboptimal arm $i$ can only be chosen while its UCB exceeds the best arm's UCB. Roughly, that requires its bonus to be at least about $\Delta_i/2$, i.e. $\sqrt{2\ln t/N_i} \gtrsim \Delta_i/2$, which rearranges to $N_i \lesssim \frac{8\ln t}{\Delta_i^2}$. Once $N_i$ exceeds that, arm $i$'s UCB falls below the optimum's (up to a vanishing probability of a Hoeffding failure) and it is not pulled again (the full proof, with the constant 8, is Theorem 1 of [1]). Therefore

$$\mathbb{E}[N_i(T)] \lesssim \frac{8\ln T}{\Delta_i^2} + O(1), \qquad R_T \lesssim \sum_{i:\Delta_i>0} \frac{8\ln T}{\Delta_i} + O(K).$$

A smaller gap makes an arm harder to rule out, so it needs more pulls (note the $\Delta_i^2$): distinguishing 0.50 from 0.51 takes far more samples than 0.50 from 0.90.

## Strategy 3: Thompson sampling - sample your beliefs

Thompson [2] proposed in 1933 something that sounds too simple: keep a Bayesian posterior for each arm's $\mu_i$, **draw one random sample from each posterior, and pull the arm whose sample is largest.** Equivalently: pull each arm with exactly the probability that it is the best arm, given everything you know. For Bernoulli rewards with a $\mathrm{Beta}(1,1)$ prior, Chapter 17's conjugate update makes this trivial. After $s_i$ successes and $f_i$ failures:

$$\mu_i \mid \text{data} \sim \mathrm{Beta}(1+s_i,\ 1+f_i), \qquad a_t = \arg\max_i \theta_i,\quad \theta_i \sim \mathrm{Beta}(1+s_i,\ 1+f_i).$$

**Reading it piece by piece:**
- **$\mathrm{Beta}(1+s_i, 1+f_i)$** - Chapter 17's posterior: starts flat, sharpens as data accumulates.
- **$\theta_i$** - one plausible "what if the true rate were this" draw from arm $i$'s posterior.
- **$\arg\max_i \theta_i$** - act as if the sampled world were true. A poorly-known arm has a wide posterior and often produces a high draw (exploration); a well-known bad arm almost never does.
- **No tuning parameter** - exploration shrinks automatically as posteriors narrow. This is why it beats hand-tuned $\varepsilon$ in practice.

Under Thompson sampling the probability of picking a bad arm decays as its posterior concentrates away from the best arm, and the regret is also logarithmic [3, 4]. A practical tutorial is [5].

<div class="lab" data-lab="beta-bayes"></div>

## How good can any policy be? The Lai-Robbins lower bound

Lai and Robbins [6] proved in 1985 that no reasonable (consistent) policy can beat a specific logarithmic rate. To rule out a suboptimal arm you must collect enough samples to *statistically distinguish* its distribution from the best arm's - and the number of samples needed to distinguish two Bernoullis is inversely proportional to their KL divergence (Chapter 21). The result:

$$\liminf_{T\to\infty}\frac{R_T}{\ln T} \;\ge\; \sum_{i:\Delta_i>0} \frac{\Delta_i}{D_{KL}(\mu_i \,\|\, \mu^*)}, \qquad D_{KL}(p\|q) = p\ln\frac pq + (1-p)\ln\frac{1-p}{1-q}.$$

Intuition: each bad arm must be pulled about $\ln T / D_{KL}$ times, each pull costing $\Delta_i$. UCB1's constant $8/\Delta_i$ is within a constant factor of this (since $D_{KL} \ge 2\Delta^2$ by Pinsker's inequality, $\Delta/D_{KL} \le 1/(2\Delta)$); Thompson sampling with Beta priors matches the Lai-Robbins constant asymptotically for Bernoulli rewards [3].

## Worked example - UCB1 and Thompson by hand

Three ad variants have been shown $t = 20$ times in total: arm A was pulled 10 times with 6 clicks, arm B 6 times with 3 clicks, arm C 4 times with 1 click. Which arm next?

**UCB1.** $\ln 20 = 2.9957$.

| Arm | $n$ | $\hat\mu$ | bonus $\sqrt{2\ln 20/n}$ | UCB |
|---|---|---|---|---|
| A | 10 | 0.600 | $\sqrt{0.5991}=0.7740$ | 1.3740 |
| B | 6 | 0.500 | $\sqrt{0.9986}=0.9993$ | **1.4993** |
| C | 4 | 0.250 | $\sqrt{1.4979}=1.2239$ | 1.4739 |

UCB1 pulls **B**: it has neither the best average (A does) nor the fewest pulls (C does), but the best *mixture* of the two. Notice C, with a poor 0.25 average, is nearly as attractive purely because it is so under-sampled.

**Thompson.** Posteriors with a flat prior: A $\sim \mathrm{Beta}(7,5)$, B $\sim \mathrm{Beta}(4,4)$, C $\sim \mathrm{Beta}(2,4)$, with means $7/12 = 0.583$, $4/8 = 0.500$, $2/6 = 0.333$. The probability that each is the best (estimated by 400,000 joint draws in the script) is about **0.588, 0.321, 0.091**. So Thompson plays A 59% of the time, B 32%, C 9% - a graded, probability-matched compromise, whereas UCB1 is deterministic. Both explore C and B more than a greedy rule that would always play A.

**Regret check.** For true rates $\mu = (0.50, 0.45, 0.40, 0.30)$ and $T = 3000$, the script averages 60 simulated runs: Thompson regret $\approx 50$, epsilon-greedy ($\varepsilon=0.1$) $\approx 53$, UCB1 $\approx 115$. The Lai-Robbins constant is $\sum_i \Delta_i/D_{KL}(\mu_i\|\mu^*) = 17.38$, so the asymptotic floor is $17.38\ln T \approx 139$ at $T=3000$. Epsilon-greedy looks fine here only because $T$ is moderate and the gaps are large enough for 10% exploration to be cheap: the bound is asymptotic and epsilon-greedy's linear regret ($\approx 0.00875$ per round here, i.e. $0.1 \times$ the mean gap) overtakes the logarithmic policies if you run long enough. UCB1 pays for its worst-case guarantee - its Hoeffding bonus is conservative, so in practice it over-explores. That is the well-documented reason Thompson sampling is usually preferred in production.

## Contextual bandits and LinUCB

Real decisions come with a **context** $x_t$ (user features, prompt embedding, market state). Now each arm's value depends on it. The simplest model is linear: reward for arm $a$ has mean $x_{t,a}^\top\theta$. Maintain the ridge-regression statistics (Chapter 16) $A = I + \sum x x^\top$ and $b = \sum r\,x$, so $\hat\theta = A^{-1}b$. **LinUCB** [7] picks

$$a_t = \arg\max_a\Big[\, x_{t,a}^\top\hat\theta + \alpha\sqrt{x_{t,a}^\top A^{-1}x_{t,a}}\,\Big].$$

**Reading it piece by piece:**
- **$x_{t,a}^\top\hat\theta$** - the predicted reward for this arm in this context.
- **$\sqrt{x^\top A^{-1}x}$** - the standard error of that prediction (Chapter 15's prediction variance): large when $x$ points in a direction where you have collected little data.
- **$\alpha$** - how optimistic to be; the contextual analogue of $\sqrt{2\ln t}$.

In the script's synthetic problem ($d=5$ features, 6 arms, 2000 rounds), LinUCB accumulates regret 4.8 against 2517 for a uniformly random policy and recovers $\theta$ to error 0.004. Thompson sampling extends too: sample $\tilde\theta \sim N(\hat\theta, A^{-1})$ and act greedily on it.

## Three views of the same trade-off

- **Optimism** (UCB): act as if each arm were as good as the data allows you to believe. Deterministic, easy to analyze, tends to over-explore.
- **Probability matching** (Thompson): choose each arm with the probability that it is the best. Randomized, Bayesian, near-optimal in practice.
- **Index policies** (Gittins): for a discounted, Bayesian, infinite-horizon bandit, the optimal policy assigns each arm a single number (its Gittins index) computed from that arm's own posterior alone and pulls the largest. It is exactly optimal [8] but expensive to compute, which is why UCB and Thompson are the practical approximations.

All three share one idea: **uncertainty is a resource**. An arm you know little about has option value, and the three methods differ only in how they price it. The same pricing reappears when the "arm" is a point in a continuous space in Chapter 43.

## Practical details that decide whether it works

- **Delayed and batched feedback.** A click arrives seconds later, a purchase days later; posteriors simply lag. Thompson sampling is robust to this (it still randomizes), UCB1's determinism can send an entire batch to one arm.
- **Non-stationarity.** If arm quality drifts, discount old data: use $\mathrm{Beta}(1+\gamma s, 1+\gamma f)$ with a forgetting factor $\gamma<1$, or a sliding window.
- **Best-arm identification vs regret.** If you only need to *find* the winner (and do not care about reward during the test) a pure-exploration algorithm is more sample-efficient than a regret-minimizing one.
- **Peeking.** Unlike a fixed-horizon A/B test (Chapter 13), a bandit is *designed* to be monitored continuously; the price is that final effect-size estimates for the losing arms are biased and noisier, so report them with care.

## Bandit vs classical A/B test, side by side

| | Fixed A/B test (Chapter 13) | Bandit |
|---|---|---|
| Traffic split | fixed (e.g. 50/50) | adapts toward the winner |
| Goal | unbiased effect estimate, controlled error rates | maximize reward while learning |
| Cost of a bad variant | full share of traffic until the end | shrinks as evidence accumulates |
| Stopping | pre-registered sample size | can run indefinitely |
| Best when | you need a defensible causal estimate | the decision repeats and lost reward matters |

Neither is universally better: a drug approval needs the left column, a headline picker for a news site wants the right one. Many teams run a bandit for allocation and a held-out uniform slice of traffic for clean measurement.

## Common pitfalls

- **Forgetting the baseline.** Report regret against the best arm *in hindsight*, not raw reward; otherwise improvements are hidden by the arm quality.
- **Too little initial exploration.** Any greedy variant that never tries an arm twice can permanently discard the best arm after one unlucky failure (a single 0 gives sample mean 0 forever). UCB's and Thompson's wide early uncertainty is exactly what protects against this.
- **Misspecified rewards.** A bandit optimizes whatever number you feed it. Optimizing click-through alone can favor click-bait; optimize a metric that reflects what you actually want (compare reward hacking, Chapter 27).
- **Reading too much into the winner's average.** The arm that was chosen most often has, by selection, an inflated sample mean. Use held-out data or a bias-corrected estimate before reporting its effect size.

## Run it yourself

`book/code/ch42_bandits_thompson_sampling.py` reproduces the hand-worked UCB1 table and Thompson win probabilities exactly, simulates epsilon-greedy, UCB1 and Thompson sampling over 60 runs each to show their regret curves against the Lai-Robbins constant, and runs a LinUCB contextual bandit on synthetic data. It runs in about 15 seconds and saves its plot to `/tmp`.

```bash
python book/code/ch42_bandits_thompson_sampling.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **A/B/n testing and experimentation platforms**: instead of splitting traffic 50/50 until a fixed sample size, Thompson sampling shifts traffic to the winning variant as evidence accumulates, cutting the cost of testing bad variants (compare Chapter 13).
- **Collecting data for RLHF**: choosing which prompts or which pair of model responses to send to expensive human labelers is a bandit problem (Chapter 37) - uncertain reward-model regions deserve more labels, and dueling-bandit variants work directly on pairwise comparisons.
- **LLM routing and prompt selection**: with several models or prompts of different cost and quality, a contextual bandit learns online which to call for which query, trading answer quality against latency and price.
- **Recommenders and ads**: LinUCB was developed for, and evaluated on, news-article personalization [7], and every cold-start item is an under-explored arm (Chapter 17).
- **Market-making**: choosing among candidate quote widths or venues, where each quote shown reveals fill rates only for the quote chosen, is a non-stationary bandit - too-tight quotes lose money to informed traders, too-wide quotes never fill, and the right exploration rate depends on how fast the market regime drifts.

**In everyday, non-AI life:**

- **Choosing restaurants**: always going to your current favorite is exploitation; trying a new place is exploration. The mathematically right answer is to explore a lot early in life in a new city and less as your information (and the remaining number of evenings) changes.
- **Clinical trials**: response-adaptive trials move patients toward the better treatment as evidence builds, which is Thompson sampling with ethics attached; clinical-trial allocation was Thompson's original motivation [2].

## Check your understanding

- Why is "pull the arm with the highest sample mean" a linear-regret policy, and what does UCB1 add to fix it?
- In the UCB1 derivation, where does the $\sqrt{\ln t / N_i}$ shape come from? Which inequality is used and what role does $\delta_t = t^{-4}$ play?
- Explain in one sentence why Thompson sampling "needs no exploration parameter".

## Exercises

### Exercise 1 - Thompson posteriors by hand
Arm X has 3 successes and 1 failure; arm Y has 30 successes and 20 failures; both started from $\mathrm{Beta}(1,1)$. Give both posteriors and means, and say which arm is more likely to receive the next pull and why.

<details><summary>Show solution</summary>

X: $\mathrm{Beta}(4,2)$, mean $4/6 = 0.667$. Y: $\mathrm{Beta}(31,21)$, mean $31/52 = 0.596$.

Y has a higher-confidence but lower estimate; X has a higher estimate but is far more uncertain (4 observations vs 50). A Monte Carlo of $P(\theta_X > \theta_Y)$ gives about **0.66**, so X receives the next pull about two thirds of the time even though it has barely been tried. As more X data arrives, either its posterior concentrates near 0.67 (and it keeps winning) or drops (and it loses traffic) - exploration ends itself.

</details>

### Exercise 2 - UCB1 index
At $t=100$, arm P has $n=50$ pulls with mean 0.55 and arm Q has $n=10$ pulls with mean 0.45. Compute both UCB1 indices and decide which to pull.

<details><summary>Show solution</summary>

$\ln 100 = 4.6052$, so $2\ln 100 = 9.2103$.

P: bonus $=\sqrt{9.2103/50} = \sqrt{0.18421} = 0.4292$, UCB $= 0.55 + 0.4292 = 0.9792$.

Q: bonus $=\sqrt{9.2103/10} = \sqrt{0.92103} = 0.9597$, UCB $= 0.45 + 0.9597 = 1.4097$.

Pull **Q**: its sample mean is lower, but with only 10 pulls its uncertainty is large enough that it could still be the best arm.

</details>

### Exercise 3 - Lai-Robbins constant
A two-arm problem has $\mu^* = 0.6$ and $\mu_2 = 0.5$. Compute the Lai-Robbins asymptotic regret slope and the implied regret at $T = 10{,}000$.

<details><summary>Show solution</summary>

$D_{KL}(0.5\|0.6) = 0.5\ln\frac{0.5}{0.6} + 0.5\ln\frac{0.5}{0.4} = 0.5(-0.18232) + 0.5(0.22314) = 0.02041$.

Slope $=\Delta/D_{KL} = 0.1/0.02041 = 4.899$. At $T=10{,}000$: $4.899 \times \ln 10000 = 4.899\times 9.2103 = 45.1$.

So even the best possible algorithm loses about 45 clicks-worth of reward over 10,000 rounds on a 10-point gap - versus $0.1 \times 0.5 \times 10000 = 500$ for a policy that plays the two arms uniformly at random. UCB1's bound $8\ln T/\Delta = 737$ is loose by comparison (a worst-case guarantee, not the realized value).

</details>

### Exercise 4 - A LinUCB step
Start with $A = I_2$, $b = 0$, $\alpha = 1$. You play context $x=(1,0)$ and observe reward 1. Update, then score a new context $x'=(1,1)$.

<details><summary>Show solution</summary>

$A = I + xx^\top = \begin{pmatrix}2&0\\0&1\end{pmatrix}$, $b = 1\cdot(1,0)^\top$. So $\hat\theta = A^{-1}b = (0.5, 0)^\top$.

For $x'=(1,1)$: predicted reward $x'^\top\hat\theta = 0.5$. Uncertainty $\sqrt{x'^\top A^{-1}x'} = \sqrt{\tfrac12 + 1} = \sqrt{1.5} = 1.2247$. LinUCB score $= 0.5 + 1.2247 = 1.7247$.

Most of the uncertainty comes from the second coordinate, which has never been observed - the bonus is steering exploration toward unexplored directions of feature space.

</details>

### Exercise 5 - Conceptual: choosing a bandit for LLM routing
You route queries between a cheap and an expensive LLM, and reward is a noisy 0/1 "user accepted the answer" signal that arrives with a one-hour delay. Which algorithm would you choose and what extra consideration does a cost term add?

<details><summary>Show solution</summary>

Prefer a **contextual Thompson sampling** (or LinUCB with query-embedding features): context matters because easy queries don't need the expensive model, and Thompson's randomization copes well with delayed feedback - while rewards for the last hour are missing, it keeps sampling from the current posterior instead of sending the whole queue to a single arm.

Add cost by defining the reward as acceptance minus $\lambda\times$cost (or maximizing acceptance subject to a budget with a Lagrange multiplier). Then the expensive model is selected only in contexts where its higher acceptance probability outweighs its price - the same exploration-exploitation structure, just with a net-utility reward.

</details>

### Exercise 6 - Hoeffding radius
After $n=100$ pulls of an arm, what half-width $\varepsilon$ gives a two-sided Hoeffding confidence of 95%? Compare with the Normal-theory interval for a rate near 0.5.

<details><summary>Show solution</summary>

Two-sided Hoeffding: $P(|\hat\mu-\mu|\ge\varepsilon)\le 2e^{-2n\varepsilon^2}=0.05$, so $\varepsilon=\sqrt{\ln(2/0.05)/(2n)}=\sqrt{3.6889/200}=0.1358$.

Normal theory (Chapter 11): $1.96\sqrt{0.25/100}=0.098$. Hoeffding is wider (0.136 vs 0.098) because it makes no distributional assumptions beyond boundedness and must hold for the worst-case variance; that conservatism is exactly why UCB1 tends to over-explore in practice.

</details>

## What's next

Chapter 43 asks what happens when the "arms" are not a handful of discrete choices but a continuous space - the learning rate, or a whole configuration of a model - and each evaluation is expensive. The tool is the **Gaussian process**, a posterior over entire functions, and **Bayesian optimization**, which is a bandit algorithm (UCB, Thompson sampling, and expected improvement all reappear) running on top of it.

## References

[1] Auer, P., Cesa-Bianchi, N., Fischer, P. (2002). Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning*, 47(2-3), 235-256. <https://doi.org/10.1023/A:1013689704352>

[2] Thompson, W. R. (1933). On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples. *Biometrika*, 25(3-4), 285-294. <https://doi.org/10.1093/biomet/25.3-4.285>

[3] Kaufmann, E., Korda, N., Munos, R. (2012). Thompson Sampling: An Asymptotically Optimal Finite Time Analysis. *Algorithmic Learning Theory (ALT 2012)*, LNCS 7568. <https://arxiv.org/abs/1205.4217>

[4] Agrawal, S., Goyal, N. (2012). Analysis of Thompson Sampling for the Multi-armed Bandit Problem. *Proceedings of the 25th Annual Conference on Learning Theory (COLT 2012)*, PMLR 23. <https://arxiv.org/abs/1111.1797>

[5] Russo, D. J., Van Roy, B., Kazerouni, A., Osband, I., Wen, Z. (2018). A Tutorial on Thompson Sampling. *Foundations and Trends in Machine Learning*, 11(1). <https://arxiv.org/abs/1707.02038>

[6] Lai, T. L., Robbins, H. (1985). Asymptotically Efficient Adaptive Allocation Rules. *Advances in Applied Mathematics*, 6(1), 4-22. <https://doi.org/10.1016/0196-8858(85)90002-8>

[7] Li, L., Chu, W., Langford, J., Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. *Proceedings of the 19th International Conference on World Wide Web (WWW 2010)*. <https://arxiv.org/abs/1003.0146>

[8] Gittins, J. C. (1979). Bandit Processes and Dynamic Allocation Indices. *Journal of the Royal Statistical Society: Series B*, 41(2), 148-164. <https://doi.org/10.1111/j.2517-6161.1979.tb01068.x>
