# Chapter 27: The Statistical Frontier - How Modern AI Actually Uses These Ideas Today

## The idea this chapter builds toward

Every technique in this chapter - the ones powering the newest "reasoning" language models as of 2024-2026 (OpenAI's o1/o3, DeepSeek-R1, and their successors) [1, 2] - is built entirely from tools you already have: MLE (Chapter 10), KL divergence (Chapter 21), Monte Carlo sampling (Chapter 24), regression (Chapter 14), and one idea this chapter introduces fresh: **order statistics**, the statistics of "the best (or worst) out of several draws." Nothing here is conceptually new; it's the same machinery, aimed at a new problem: **given a model that can generate many candidate answers, how do you statistically pick a good one, and what goes wrong when you do this naively?** This is a direct, deep-dive answer to the "generate N, then judge" question you asked about.

> **Intuition, in one breath:** When you generate many answers and pick the one a noisy judge scores highest, you're secretly rewarding lucky noise, not real quality - so the more candidates you allow, the more the winner's apparent score overstates how good it truly is. More samples help only up to a point, and a lazily written test is an invitation to game it.

## The setup: generate N, then judge - three names for the same family of techniques

- **Best-of-N sampling**: generate $N$ candidate completions from a language model, score each one with a separate **reward model** (a learned scorer), and return the highest-scoring candidate [3].
- **Self-consistency / majority voting**: generate $N$ independent reasoning paths (chains of thought) for a math or logic problem, and return whichever *final answer* appears most often across them [4].
- **Test-time compute scaling**: the broader modern framing - instead of making the model bigger or training longer, spend extra *computation at answer-generation time* (more samples, more search) to get a better answer from the same trained model [5].

All three share the same statistical skeleton: **the model defines a distribution over possible answers; you draw $N$ samples from it; then you apply some selection rule to pick (or aggregate) a final answer from that batch.** Everything interesting in this chapter is about what that selection rule does to the statistics of your result.

## New concept: order statistics - the behavior of "the best of N"

If you draw $N$ independent samples $X_1, \ldots, X_N$ from some distribution, and sort them, the sorted values are called **order statistics** [6]: $X_{(1)} \le X_{(2)} \le \cdots \le X_{(N)}$. Best-of-N sampling is asking about $X_{(N)}$, the **maximum** - specifically, its distribution, and how it behaves as $N$ grows.

### Why the maximum's growth is slow - the key intuition

Suppose each candidate's quality score is roughly Normally distributed (Chapter 6), $N(0,1)$. A natural question: how good is the *best* of $N$ independent draws, on average? A full derivation requires extreme value theory (the relevant limiting family is called the **Gumbel distribution**, whose limit theory goes back to Fisher and Tippett in 1928 [7] and which Emil Gumbel applied from the 1930s onward to the statistics of floods and other extreme natural events [8] - a field called extreme value theory that asks "what does the *tail* of repeated sampling look like," as opposed to the CLT's question about *averages*). The one fact worth memorizing, because it explains a huge amount of real behavior in modern AI systems:

$$E[\max(X_1,\ldots,X_N)] \approx \sqrt{2\ln N} \quad \text{for } X_i \sim N(0,1)$$

**This grows like $\sqrt{\ln N}$ - agonizingly slowly.** Going from $N=10$ to $N=100$ (10x more samples, 10x more compute) only moves the expected best score from about $\sqrt{2\ln 10}\approx2.15$ to $\sqrt{2\ln 100}\approx3.03$ - a gain of well under one standard deviation, for an order of magnitude more compute. This single formula is *the* mathematical reason why "just sample more" has sharply diminishing returns, and why modern test-time-compute research (e.g. the 2024 paper "Scaling LLM Test-Time Compute Optimally," by Snell, Lee, Xu, and Kumar [5]) spends enormous effort finding *smarter* selection strategies (better reward models, tree search, process supervision) rather than just cranking $N$ up - because raw sampling alone runs into this logarithmic wall.

## Reward models are Bradley-Terry models - a direct extension of Chapter 10's MLE

Where does the "judge" (reward model) actually come from? It's trained on **human preference data**: people are shown two model outputs, $A$ and $B$, for the same prompt, and say which they prefer [9]. The standard statistical model for this kind of pairwise comparison data is the **Bradley-Terry model** (1952, a model for ranking items from paired comparisons) [10]:

$$P(A \text{ preferred over } B) = \frac{e^{r(A)}}{e^{r(A)} + e^{r(B)}} = \sigma(r(A) - r(B))$$

where $r(\cdot)$ is a learned "quality score" (the reward model's output) and $\sigma$ is the logistic sigmoid - **this is exactly logistic regression** (a close cousin of the softmax derivation in Chapter 25), fit by maximizing the likelihood of the observed human preference labels, exactly Chapter 10's recipe. The reward model $r(\cdot)$ is literally an MLE-fit function whose entire job is to predict which of two outputs a human would prefer - it is not measuring quality directly, only *predicting a proxy for human preference*, and that distinction turns out to matter enormously, as the next section shows.

## The Winner's Curse: why picking the best-scoring sample can backfire

Here is the single most important, most underappreciated statistical fact in this entire pipeline, and it's a direct descendant of ideas you already have.

Any real reward model $r(\cdot)$ is an *imperfect, noisy estimate* of true quality $q(\cdot)$ - write $r(x) = q(x) + \varepsilon(x)$, where $\varepsilon$ is the reward model's error for candidate $x$ (an estimator with its own bias and variance, exactly Chapter 9's framing). Now suppose you generate $N$ candidates and pick the one with the **highest $r(x)$**. You are not just picking a high-quality candidate - you are *selecting on the noisy score itself*, which means you are disproportionately selecting candidates whose $\varepsilon(x)$ happened to be a large *positive* error, not necessarily ones with the highest true $q(x)$. The candidate you picked looks better than it really is, by an amount that **grows with $N$** (more samples means more chances for the reward model's error to spike positively for some candidate). This phenomenon has a name in classical statistics - the **winner's curse** (originally described in 1971 in the context of oil-lease auctions, where the winning bidder is, by the very logic of winning, usually the bidder who most overestimated the oil field's value) [11] - and it is *mathematically identical* to **regression to the mean** from Chapter 7's Galton backstory [12]: just as an extreme-scoring child's parents regress toward the population mean on remeasurement, an extreme-scoring *candidate's* true quality tends to be lower than its selected score suggested, once you check it against ground truth.

This is the formal statistical name for what AI practitioners call **reward hacking** or **Goodhart's Law** ("when a measure becomes a target, it ceases to be a good measure"): optimizing hard against a learned proxy (the reward model) eventually exploits that proxy's specific blind spots and errors rather than genuinely improving the thing the proxy was supposed to measure [3] - directly connecting to Chapter 22's statistical learning theory (a model/selection procedure "overfitting" to a fallible signal) and Chapter 16's overfitting mechanism (more "search capacity" - larger $N$ - mechanically finds more of the proxy's noise to exploit, exactly like adding more useless predictor columns mechanically improved raw $R^2$ in Chapter 15).

### The practical fixes, and why they're statistically principled

- **KL-penalized optimization (used throughout RLHF)** [13, 14]: when fine-tuning a model to chase a reward model's score, add a penalty term proportional to the **KL divergence** (Chapter 21) between the fine-tuned model's output distribution and the original reference model's distribution. This explicitly limits how far optimization can drift from a known-reasonable starting point, capping how hard you can exploit the reward model's specific errors - regularization (Chapter 16) wearing an RLHF costume, using the exact KL-divergence machinery from Chapter 21.
- **Ensembles of reward models**: averaging several independently-trained reward models' scores reduces the variance of the noise term $\varepsilon(x)$ (the same $1/\sqrt n$-style variance reduction from Chapter 8's CLT and Chapter 16's ensembling), making the winner's-curse inflation smaller for the same $N$.
- **Process reward models and verifiers with ground truth**: in domains with checkable answers (math, code), you can score *intermediate reasoning steps* against something closer to ground truth (does this step logically follow? does this code compile and pass tests?) rather than relying purely on a learned, noisy holistic judgment [15] - directly shrinking $\varepsilon(x)$ by replacing a learned proxy with an actual verifier wherever one is available. This is the core idea behind the tree-search-guided reasoning used in the current generation of "reasoning" models.

## Self-consistency / majority voting: the other, statistically safer way to use N samples

Instead of trusting a single noisy judge to pick the best of $N$ outputs, **self-consistency** sidesteps the winner's-curse problem entirely: generate $N$ independent reasoning paths, extract each one's final answer, and return the **most frequent** answer (the mode of the empirical distribution over final answers) - no learned reward model involved at all. This is a direct application of the Law of Large Numbers (Chapter 3) and the ensembling-reduces-variance logic (Chapter 8/16): if the model's correct-answer probability per sample is only modestly above its probability of landing on any single specific wrong answer, taking a majority vote across many independent samples concentrates the aggregate answer around the true mode far more reliably than trusting any one sample - exactly how averaging many noisy measurements concentrates around the truth in Chapter 8's CLT, just for a discrete, non-numeric outcome (the "mode" rather than the "mean"). This is why self-consistency, despite being conceptually simpler than reward-model-guided best-of-N, is remarkably hard to beat on tasks with a single verifiable correct answer - it has no reward model to Goodhart against.

## Scaling laws: regression in log-log space, at an unprecedented scale

The empirical "scaling laws" papers (Kaplan et al. 2020 [16], Hoffmann et al. 2022's "Chinchilla" paper) [17] that guide how large AI labs decide how big to make a model and how much data to train on are, mechanically, nothing more exotic than **Chapter 14's linear regression**, fit in log-log space: plotting $\log(\text{loss})$ against $\log(\text{compute})$, $\log(\text{parameters})$, and $\log(\text{data})$ reveals a strikingly linear relationship (a power law in the original, non-logged units), and the fitted slope tells researchers how much additional loss reduction to expect from a given increase in model size or data - a genuinely billion-dollar application of the exact regression machinery from Chapter 14, just at a scale Gauss and Legendre could never have imagined. The newer test-time-compute scaling laws (how much a model improves as you throw more best-of-N samples or more search at inference) follow the same methodology: fit a curve (often logarithmic, matching this chapter's $\sqrt{\ln N}$ intuition) to observed performance-versus-compute data, exactly the regression diagnostics from Chapter 14-15 applied to a new, extremely current research question.

## Run it yourself

`book/code/ch27_best_of_n_and_reward_hacking.py` simulates the entire pipeline end to end: it creates a population of candidate answers with a *true* quality score and a *noisy, imperfect* reward-model score, runs best-of-N selection at increasing $N$, and plots two curves side by side - the reward model's (inflated) predicted score for its chosen candidate, and that same candidate's actual true quality - making the winner's curse / reward-hacking gap directly visible and growing with $N$, exactly as this chapter predicts. It also simulates self-consistency majority voting on a toy "correct answer" problem and shows its accuracy climbing smoothly with $N$ with no analogous curse, and plots the $\sqrt{2\ln N}$ expected-maximum growth curve against simulated maxima of Normal samples to confirm the order-statistics formula above.

```bash
python book/code/ch27_best_of_n_and_reward_hacking.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**
- RLHF pipelines training today's frontier chat and reasoning models combine every piece of this chapter: a Bradley-Terry reward model (MLE), best-of-N or PPO-based optimization against it [18], and a KL penalty (Chapter 21) to limit reward hacking (the winner's curse).
- Production LLM APIs that offer "best of N" or majority-vote reasoning modes (used in coding assistants and math-solving tools) are directly applying this chapter's self-consistency and order-statistics logic to get more reliable answers from the same underlying model, without retraining it.
- **Process reward models and verifier-guided search in reasoning LLMs**: the current generation of reasoning models (o1-style, DeepSeek-R1-style) replaces a noisy holistic reward model with intermediate-step verifiers or ground-truth checkers, directly shrinking the $\varepsilon(x)$ noise term this chapter identifies as the driver of the winner's curse and reward hacking.
- **Extreme value theory in AI safety monitoring**: because best-of-N selection is literally an order-statistics maximum, detecting when a sampler has been pushed so hard that its outputs drift into the extreme tails of its own distribution is a growing concern for generative-model monitoring, using exactly the Gumbel/EVT framing this chapter introduces alongside Chapter 24's Monte Carlo sampling.

**In everyday, non-AI life:**
- **Hiring the "best" candidate out of many interviewed**: whoever most impressed the interview panel is partly genuinely excellent and partly just whoever had the best day/got the most flattering questions - the exact same winner's curse, which is why many of the most-hyped new hires or acquisitions quietly underperform their interview-stage promise, on average.
- **The winning bid in an auction** (the original 1971 domain the term came from): the winning bidder for an oil lease, a company acquisition, or a sports free agent is, mathematically, usually the party that most overestimated the asset's true value - "winning" the auction is itself statistical evidence you overpaid.

## Worked example - by hand, larger

Let's make the winner's curse concrete with numbers you can check. Suppose each candidate answer has a *true* quality $q$ drawn from $N(0,1)$, and the reward model's score is $r = q + \varepsilon$ with noise $\varepsilon \sim N(0,1)$, independent of $q$. When you pick the candidate with the highest $r$, its expected *true* quality is lower than its expected *score* - let's quantify that gap for small $N$ by direct reasoning.

**N = 1.** The score of the single candidate is $r = q+\varepsilon$. Taking expectation: $E[r] = 0$ and $E[q]=0$, so the apparent score and true quality agree - no curse with no selection.

**N = 2.** Let’s compute the expected *score of the winner* using the fact that, for the max of two independent $N(0,\text{something})$... but here score and quality are correlated. Simplify by noting the winner's score exceeds the winner's true quality by $\varepsilon_{\text{winner}}$, and selection on high $r$ tends to select positive $\varepsilon$. A clean approximation: with both $q$ and $\varepsilon$ standard Normal, the score $r$ has variance 2, and the selection step picks the higher of two. Using the standard half-normal result $E[\max(X_1,X_2)] = \frac{\sigma}{\sqrt\pi}$ for iid $N(0,\sigma^2)$: the expected winning score is $E[r_{\max}] = \frac{\sqrt2}{\sqrt\pi} = \frac{1.4142}{1.7725} = 0.7979$.

**The gap comes from regression to the mean.** True quality $q$ and score $r=q+\varepsilon$ have $\text{Cov}(q,r)=1$ and $\text{Var}(r)=2$, so the best prediction of quality given a score is $E[q\mid r]=\frac{\text{Cov}(q,r)}{\text{Var}(r)}\,r = 0.5\,r$: only half of any score is real signal. Selecting on $r$ therefore gives $E[q_{\text{winner}}] = 0.5 \times 0.7979 = 0.3989$. The remaining inflation is the curse: $E[r_{\max}] - E[q_{\text{winner}}] = 0.7979 - 0.3989 = 0.3989$ - the winner *looks* about 0.40 units better than it *is*.

**Check against the order-statistics rate.** For large $N$ the expected best *score* grows like $\sqrt{2\ln N}\times\sigma_r$ with $\sigma_r=\sqrt2$, while the true quality of the winner grows only like $0.5\times$ that - the shrinkage factor $\frac{\text{Var}(q)}{\text{Var}(q)+\text{Var}(\varepsilon)}=0.5$ stays fixed, so the *absolute* gap between score and quality widens as $N$ grows.

**Distill the driver.** The curse gap grows with $N$ because the expected max score keeps growing like $\sqrt{2\ln N}$ while the winner's expected true quality is only the shrunken fraction $\frac{\text{Var}(q)}{\text{Var}(q)+\text{Var}(\varepsilon)}$ of it - a noisier judge (larger noise variance) shrinks that fraction and makes the quality gain lag further behind the score gain.

**The takeaway:** the winner's "score minus real quality" is a real, computable penalty that grows with the number of candidates, and it shrinks only if you make the judge more accurate (raise that correlation) - which is exactly why verifiers and ensembles of reward models matter more than brute-force sampling.

## Check your understanding

- Why does $E[\max(X_1,\ldots,X_N)]$ grow like $\sqrt{\ln N}$ rather than, say, linearly in $N$ - what does that imply about doubling your compute budget for sampling?
- Explain, in your own words, why the winner's curse is mathematically the same phenomenon as Galton's regression to the mean, applied to candidate selection instead of parent/child height.
- Why does self-consistency majority voting avoid the winner's-curse problem that reward-model-based best-of-N selection suffers from?

## Exercises

### Exercise 1 - Expected best of N
Using $E[\max(X_1,\ldots,X_N)] \approx \sqrt{2\ln N}$ for standard Normal samples, compute the expected best score for $N=4$ and $N=64$. What multiple of compute did the second take, and what did it buy in standard deviations?

<details><summary>Show solution</summary>

$N=4$: $\sqrt{2\ln 4} = \sqrt{2\times1.3863} = \sqrt{2.7726} = 1.665$.
$N=64$: $\sqrt{2\ln 64} = \sqrt{2\times4.1589} = \sqrt{8.3178} = 2.884$.

Compute: $64/4 = 16$x more samples. Gain in expected best score: $2.884 - 1.665 = 1.219$ standard deviations. So 16x the sampling compute buys only about 1.2 standard deviations of improvement - the logarithmic wall in action, which is precisely why smarter selection beats brute-force $N$.

</details>

### Exercise 2 - Wins above replacement and the curse
A leaderboard ranks 100 sales reps by monthly revenue. Reps' true ability is $N(0,1)$ (in $100k units) and reported revenue is ability plus noise $N(0,1)$. The top rep reports 300k. Roughly what true ability should you expect, and why is promoting them on this number a winner's-curse mistake?

<details><summary>Show solution</summary>

Winning report $= 3.0$ (in $100k$). Since score $r$ has variance $2$ (ability + noise, each variance 1) and $\text{Cov}(q,r)=1$, the best estimate of true ability is $E[q\mid r]=\frac{1}{2}\times 3.0 = 1.5$ (best linear predictor / regression to the mean), not 3.0.

Promoting on the observed 3.0 overstates the rep's durable ability by about $3.0 - 1.5 = 1.5$ units ($150k/month$ of expected disappointment). With 100 reps, the winner was likely partly the person who got the largest *positive noise* draw. The statistically principled fix: shrink extreme scores toward the mean when they're noisy (Empirical Bayes shrinkage), rather than treating the top of a noisy ranking as literal.

</details>

### Exercise 3 - Why self-consistency is "safer"
A model answers a math problem correctly with probability 0.6 per independent sample, and otherwise gives one of two specific wrong answers with probabilities 0.25 and 0.15. Compare majority voting (self-consistency) over 5 samples with best-of-N using a perfect-ish but imperfect reward model. Which is more robust, and why?

<details><summary>Show solution</summary>

Majority vote over $N=5$: probability the *correct* answer is the plurality. Correct per-sample probability is $0.6$, the largest of the three (next is $0.25$), so the correct answer is the mode. With the correct answer already the most likely single outcome, a plurality vote across 5 independent draws concentrates heavily on it - the correct answer wins unless a wrong answer somehow gathers more votes, which requires at least 3 of 5 draws to be the same wrong answer: roughly $\binom{5}{3}(0.25)^3 + \binom{5}{4}(0.25)^4 + (0.25)^5 \approx 10\times0.015625 + 5\times0.003906 + 0.000977 \approx 0.1563+0.0195+0.001 = 0.177$ for the first wrong answer, similar for the other, but these overlap heavily and the correct answer still wins in the vast majority of cases (accuracy well above the 0.6 single-sample baseline).

Best-of-N with a reward model adds a selection step against a *noisy proxy*: even a decent reward model can rank a confidently-wrong answer above the right one, and the harder you optimize (bigger $N$) the more you exploit that proxy's errors - the winner's curse. Since majority voting uses no learned proxy at all, it has nothing to game: it can only fail if the model itself genuinely prefers wrong answers. That is why self-consistency is remarkably hard to beat on tasks with verifiable answers.

</details>

## What's next

You've now followed one continuous thread from "what is a sample mean" (Chapter 1) all the way to the statistical machinery behind the newest reasoning AI systems being built as this book is being read. Chapter 26's pointers (causal inference, time series, experimental design) remain the natural next steps for breadth; this chapter's references - extreme value theory, the Bradley-Terry model, and the test-time-compute scaling literature - are the natural next steps for depth on exactly this frontier.

## References

[1] OpenAI (2024). OpenAI o1 System Card. *arXiv preprint*. <https://arxiv.org/abs/2412.16720>

[2] DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Wang, P., et al. (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. *arXiv preprint*. <https://arxiv.org/abs/2501.12948>

[3] Gao, L., Schulman, J., Hilton, J. (2023). Scaling Laws for Reward Model Overoptimization. *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*. <https://arxiv.org/abs/2210.10760>

[4] Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. *International Conference on Learning Representations (ICLR 2023)*. <https://arxiv.org/abs/2203.11171>

[5] Snell, C., Lee, J., Xu, K., Kumar, A. (2024). Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters. *arXiv preprint*. <https://arxiv.org/abs/2408.03314>

[6] David, H. A., Nagaraja, H. N. (2003). *Order Statistics*, 3rd ed. Wiley. <https://doi.org/10.1002/0471722162>

[7] Fisher, R. A., Tippett, L. H. C. (1928). Limiting forms of the frequency distribution of the largest or smallest member of a sample. *Mathematical Proceedings of the Cambridge Philosophical Society*, 24(2), 180-190. <https://doi.org/10.1017/S0305004100015681>

[8] Gumbel, E. J. (1941). The Return Period of Flood Flows. *The Annals of Mathematical Statistics*, 12(2), 163-190. <https://doi.org/10.1214/aoms/1177731747>

[9] Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., Amodei, D. (2017). Deep reinforcement learning from human preferences. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. <https://arxiv.org/abs/1706.03741>

[10] Bradley, R. A., Terry, M. E. (1952). Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons. *Biometrika*, 39(3-4), 324-345. <https://doi.org/10.1093/biomet/39.3-4.324>

[11] Capen, E. C., Clapp, R. V., Campbell, W. M. (1971). Competitive Bidding in High-Risk Situations. *Journal of Petroleum Technology*, 23(6), 641-653. <https://doi.org/10.2118/2993-PA>

[12] Galton, F. (1886). Regression Towards Mediocrity in Hereditary Stature. *The Journal of the Anthropological Institute of Great Britain and Ireland*, 15, 246-263. <https://doi.org/10.2307/2841583>

[13] Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., et al. (2019). Fine-Tuning Language Models from Human Preferences. *arXiv preprint*. <https://arxiv.org/abs/1909.08593>

[14] Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., et al. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. <https://arxiv.org/abs/2203.02155>

[15] Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., et al. (2024). Let's Verify Step by Step. *International Conference on Learning Representations (ICLR 2024)*. <https://arxiv.org/abs/2305.20050>

[16] Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., et al. (2020). Scaling Laws for Neural Language Models. *arXiv preprint*. <https://arxiv.org/abs/2001.08361>

[17] Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. (2022). Training Compute-Optimal Large Language Models. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. <https://arxiv.org/abs/2203.15556>

[18] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint*. <https://arxiv.org/abs/1707.06347>
