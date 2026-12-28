# Chapter 50: DeepSeekMath and GRPO Explained - Reinforcement Learning Without a Critic

## ELI5 (the one-minute version)

Imagine a teacher who gives your whole class the same tricky puzzle. Everybody writes down an answer. The teacher does not have a "perfect answer key in her head" and does not hire a second teacher to guess how well each kid is doing halfway through. She simply looks at the class: "Most of you got about half right today. If you did better than the class average, do more of what you just did. If you did worse than the average, do less of that."

That is the whole trick. Nobody needs a personal coach who predicts your score before you finish; the other answers to the same puzzle are the yardstick. A kid who beats the class average gets a gold star, a kid below the average gets a gentle "try something else", and if the whole class scored exactly the same, nobody learns anything that day, because nobody did better or worse than anybody else.

There is one more rule: a kid may not change so wildly in one day that they turn into someone else, so a rubber band ties each kid to how they used to behave.

**What problem did the authors have?** Reinforcement learning for language models normally needs a huge second network (the "critic") that is as big as the model itself, and training it is hard when only the very last word of an answer gets a score. They wanted the benefits of RL without paying for that second network.

## The backstory

Chapter 38 described the classic recipe: train a reward model (Chapter 37), then run PPO (Chapter 30) with a KL leash to a reference model (Chapter 21). PPO is an actor-critic method. Besides the policy, it trains a **value function** that estimates, for each token position, how much reward is still to come. That value function is used as a baseline to reduce variance (Chapter 7 and Chapter 30).

The DeepSeekMath paper (arXiv 2402.03300, DeepSeek-AI and collaborators) names two concrete pains with that setup:

- The value function is "typically another model of comparable size as the policy model", so it adds "a substantial memory and computational burden".
- In the language-model setting "usually only the last token is assigned a reward score by the reward model", which "may complicate the training of a value function that is accurate at each token".

The paper's main story is a 7B model for mathematics: continued pre-training of DeepSeek-Coder-Base-v1.5 7B on 120B math-related tokens from Common Crawl plus natural language and code data, followed by instruction tuning and then RL. The abstract credits the model's math ability to two things: the data pipeline and GRPO. This chapter is only about the second one. In the paper's RL experiments (Section 4.2), the RL stage starts from DeepSeekMath-Instruct 7B and trains on roughly 144K chain-of-thought-format questions related to GSM8K and MATH. The paper reports 88.2% on GSM8K and 51.7% on MATH for the resulting DeepSeekMath-RL 7B using chain-of-thought reasoning.

Chapter 39 explains why verifiable rewards are special. GRPO is the algorithm that made that recipe cheap, and Chapter 51 shows how it was reused at scale for DeepSeek-R1.

## The core idea in plain words

PPO needs a baseline $b$ so that "reward minus baseline" (the advantage) has low variance. A learned critic provides $b$ per token. GRPO replaces it with something free: **sample a group of several answers to the same question, and use the group's own average reward as the baseline.**

```
question q
   |
   +--> sample G answers from the old policy:  o_1  o_2  o_3  ...  o_G
   |
   +--> score each one:                         r_1  r_2  r_3  ...  r_G
   |
   +--> compare within the group:  A_i = (r_i - mean(r)) / std(r)
   |
   +--> every token of answer o_i inherits the same A_i
   |
   +--> PPO-style clipped update, plus a KL rubber band to a reference model
```

The paper notes this fits how reward models are trained anyway: they learn from comparisons between outputs for the same question, so a "better than its siblings" signal "aligns well with the comparative nature of reward models".

Note what disappears: the critic network, and with it its optimizer states, its memory, and its training loss. Note what stays: sampling, the importance-ratio clipping, and a KL term.

## The math, simplified

### The PPO objective as the paper writes it (Equation 1)

$$
\begin{aligned}
\mathcal{J}_{PPO}(\theta) = \mathbb{E}_{q\sim P(Q),\, o\sim\pi_{\theta_{old}}(O|q)}\;
\frac{1}{|o|}\sum_{t=1}^{|o|} \min\Big[\; & \frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{\theta_{old}}(o_t|q,o_{<t})}A_t,\\
& \text{clip}\Big(\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{\theta_{old}}(o_t|q,o_{<t})},\,1-\varepsilon,\,1+\varepsilon\Big)A_t\Big]
\end{aligned}
$$

**Reading it like a sentence:**
- $q$ is a question and $o$ is the output (answer) sampled from the old policy $\pi_{\theta_{old}}$; $o_t$ is its $t$-th token and $o_{<t}$ the tokens before it.
- The ratio $\pi_\theta/\pi_{\theta_{old}}$ says "how much more (or less) likely is this token under the model I am updating than under the model that generated it". It is the importance weight of Chapter 30.
- $A_t$ is the advantage. In PPO it comes from Generalized Advantage Estimation (GAE), which needs the rewards and a learned value function $V_\psi$. This is the expensive part.
- $\text{clip}(\cdot, 1-\varepsilon, 1+\varepsilon)$ stops the ratio from moving too far; the $\min$ keeps the pessimistic one of the clipped and unclipped terms. Remove the clip and a single lucky sample can drag the policy far away.
- $\frac{1}{|o|}\sum_t$ averages over tokens, so each answer is length-normalised.

In PPO the KL leash lives in the reward (Equation 2 of the paper): a per-token penalty $r_t = r_\varphi(q,o_{\le t}) - \beta\log\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{ref}(o_t|q,o_{<t})}$, where $\pi_{ref}$ is usually the initial SFT model and $\beta$ the penalty coefficient.

### The GRPO objective (Equation 3)

$$
\begin{aligned}
\mathcal{J}_{GRPO}(\theta) = \mathbb{E}_{q\sim P(Q),\,\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{old}}(O|q)}\;
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{ \min\Big[\; & \frac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})}\hat A_{i,t},\\
& \text{clip}\Big(\frac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})},\,1-\varepsilon,\,1+\varepsilon\Big)\hat A_{i,t}\Big]\\
& - \beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
\end{aligned}
$$

**Reading it like a sentence:**
- $\{o_1,\dots,o_G\}$ is a group of $G$ outputs for the same question. The extra $\frac1G\sum_i$ averages over the group.
- $\hat A_{i,t}$ is the advantage of token $t$ of output $i$, "calculated based on relative rewards of the outputs inside each group only" (next formula).
- The bracket is the same clipped surrogate as PPO. Nothing about the trust-region idea changed.
- $\beta\,\mathbb{D}_{KL}$ is subtracted inside the sum: the KL goes **directly into the loss**, not into the reward. The paper says this avoids "complicating the calculation of $\hat A_{i,t}$". Compared with PPO, the advantage is no longer polluted by a KL term and you do not need a per-token reward stream.
- Set $\beta=0$ and the policy may drift arbitrarily far from $\pi_{ref}$; make $\beta$ huge and it barely moves.

### The KL estimator (Equation 4)

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] = \frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})} - \log\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})} - 1
$$

**Reading it like a sentence:**
- Write $\rho = \pi_{ref}/\pi_\theta$ for the token's probability ratio. The estimator is $\rho - \log\rho - 1$.
- It is $0$ when $\rho=1$ (the two models agree on this token) and positive otherwise, because $\log\rho \le \rho-1$. The paper says it is "guaranteed to be positive" and cites Schulman (2020) for it being an unbiased estimator when the token is sampled from $\pi_\theta$. The script checks both numerically.
- It is evaluated only on the sampled token, so it costs nothing beyond the log-probabilities you already have.
- It is not the plain $\log(\pi_\theta/\pi_{ref})$ that PPO-style penalties use. That quantity can be negative for individual samples; this one cannot.

### The group-relative advantage - outcome supervision (Section 4.1.2)

$$
\hat A_{i,t} = \tilde r_i = \frac{r_i - \operatorname{mean}(\mathbf r)}{\operatorname{std}(\mathbf r)}, \qquad \mathbf r = \{r_1,\dots,r_G\}
$$

**Reading it like a sentence:**
- A reward model (or a checker) gives one score $r_i$ per whole output. Subtract the group mean (the baseline), divide by the group spread.
- All tokens of output $i$ receive the same number $\tilde r_i$. A correct answer in a mostly-wrong group gets a big positive push on every token; a wrong answer in a mostly-right group gets a big negative one.
- Without the mean subtraction there is no baseline and variance rises (Chapter 30). Without the division by std, questions where rewards are widely spread would produce larger updates than questions where they are tight.
- The paper does not say whether std is the population or sample version and does not discuss what happens when std is zero (all rewards equal). In practice the advantage there is zero (no signal), which is what the script implements; some implementations add a small constant to the denominator.

### The process-supervision variant (Section 4.1.3)

Here a process reward model scores each reasoning step. If output $i$ has $K_i$ steps and step $j$ ends at token $index(j)$, the rewards are $r_i^{index(j)}$. They are normalised with the mean and std of **all** step rewards in the group, $\mathbf R$:

$$
\tilde r_i^{index(j)} = \frac{r_i^{index(j)} - \operatorname{mean}(\mathbf R)}{\operatorname{std}(\mathbf R)}, \qquad
\hat A_{i,t} = \sum_{index(j)\ge t} \tilde r_i^{index(j)}
$$

**Reading it like a sentence:**
- Every step gets its own normalised score.
- The advantage of a token is the sum of the normalised scores of every step that ends at or after that token. Early tokens collect credit and blame from all later steps; late tokens only from the last ones.
- This is the "reward-to-go" idea of Chapter 30 with a group baseline.
- The paper's later experiments find that this step-aware variant (written GRPO+PS) did better than outcome supervision (GRPO+OS) in its 1.3B comparison in Figure 5. The paper reports this from a figure; the chapter does not quote values.

### The gradient coefficient (Equations 20-21, unified view)

For one update per exploration stage ($\pi_{\theta_{old}}=\pi_\theta$) the paper writes the GRPO gradient as

$$
\nabla_\theta\mathcal{J}_{GRPO}(\theta) = \mathbb{E}\Big[\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\Big(\hat A_{i,t} + \beta\Big(\frac{\pi_{ref}(o_{i,t}|o_{i,<t})}{\pi_\theta(o_{i,t}|o_{i,<t})}-1\Big)\Big)\nabla_\theta\log\pi_\theta(o_{i,t}|q,o_{i,<t})\Big]
$$

**Reading it like a sentence:**
- The "gradient coefficient" $GC_{GRPO} = \hat A_{i,t} + \beta(\pi_{ref}/\pi_\theta - 1)$ says how strongly to push each token's log-probability up or down.
- The first part is the reward signal (up for better-than-group, down for worse). The second part comes from the KL term and pulls the token back toward the reference model.
- Compare with Online RFT in the paper, which uses a coefficient of 1 for correct answers and nothing for wrong ones. GRPO also penalises bad answers by an amount that depends on how far below the group they fall. The paper reports GRPO beating Online RFT in its experiments.
- The script checks this formula against a finite-difference derivative of the objective: they agree to six digits.

### Iterative RL (Section 4.1.4, Algorithm 1)

The reward model can go stale as the policy improves. The paper's iterative GRPO generates new training data for the reward model from policy samples and keeps training it "using a replay mechanism that incorporates 10% of historical data", then resets the reference model to the current policy. Hyperparameters reported for DeepSeekMath-RL: policy learning rate 1e-6, KL coefficient 0.04, 64 sampled outputs per question, max length 1024, batch size 1024, with a single policy update after each exploration stage.

## A tiny worked example by hand

Take one question and $G=8$ sampled answers. A checker gives reward 1 to correct answers and 0 otherwise. Three are correct:
$\mathbf r=\{1,0,0,1,0,0,1,0\}$.

1. Mean: $3/8 = 0.375$.
2. Variance (population): $0.375\times0.625 = 0.2344$, so std $=0.4841$.
3. Advantage of a correct answer: $(1-0.375)/0.4841 = 1.291$.
4. Advantage of a wrong answer: $(0-0.375)/0.4841 = -0.7746$.
5. Check: $3\times1.291 + 5\times(-0.7746) = 0$. Advantages inside a group always sum to zero.

Now one token of a correct answer, where the new policy is 1.3 times as likely to emit it as the old one ($\varepsilon=0.2$):

- Unclipped: $1.3\times1.291 = 1.678$. Clipped ratio is $1.2$, so $1.2\times1.291=1.549$. The $\min$ picks $1.549$. The update gain is capped.
- For a token of a wrong answer with the same ratio: $1.3\times(-0.7746) = -1.007$ and $1.2\times(-0.7746)=-0.930$; the $\min$ is $-1.007$, i.e. the **un**clipped one. When the token got more likely but the answer was bad, the clip does not shield you, and the full penalty is kept.
- At ratio $0.7$ and $A=+1.291$: $\min(0.9037,\ 0.8\times1.291=1.0328) = 0.9037$.

KL part: suppose $\pi_{ref}/\pi_\theta = 0.8$ on that token. Then $0.8 - \ln 0.8 - 1 = 0.8+0.2231-1 = 0.0231$. With $\beta=0.04$ the penalty is $0.04\times0.0231=0.0009$. Tiny, and that is intentional; the leash only matters when the policy drifts.

Combined token term for the correct answer: $1.5492-0.0009 = 1.5483$.

Edge cases: a group of four correct answers $\{1,1,1,1\}$ has std $=0$, so all advantages are $0$ and the question contributes only the KL term. This is relevant for training efficiency: very easy and very hard questions give no signal.

Process supervision, three outputs with step rewards $[0.9,0.8,0.2]$, $[0.7,0.6]$, $[0.3,0.1,0.1,0.0]$: the nine step rewards have mean $0.4111$ and std $0.3213$. Output 1's normalised step rewards are $1.522, 1.211, -0.657$, so the tokens of its first step get advantage $1.522+1.211-0.657 = 2.075$, the second step $0.553$, the last step $-0.657$. A bad last step therefore only hurts the tokens that lead up to it - as it should.

## What actually changed vs. before

| Aspect | PPO (as described in the paper) | GRPO |
|---|---|---|
| Baseline | learned value function $V_\psi$, a model "of comparable size" to the policy | mean reward of a group of samples for the same question |
| Advantage | GAE from rewards and $V_\psi$, per token | normalised group reward, same value for every token (outcome) or step-sum (process) |
| KL penalty | added to the reward at each token | added to the loss as a separate term, estimated by $\rho-\log\rho-1$ |
| Extra memory / compute | critic parameters, its optimizer state and its training | none for the critic, but $G$ samples per question |
| Reported behaviour | standard in RLHF (Ouyang et al., 2022) | "significantly reducing training resources"; used for DeepSeekMath-RL |

What the paper reports empirically (always check the figures yourself):
- DeepSeekMath-RL 7B improves over DeepSeekMath-Instruct 7B on all evaluation metrics, although RL used only GSM8K/MATH-style chain-of-thought data.
- In the unified-paradigm study (Section 5.2.1; SFT, RFT, DPO, Online RFT, PPO, GRPO compared as different data source / reward / gradient coefficient choices), online sampling beat offline sampling, and GRPO beat Online RFT.
- Section 5.2.2, "Why RL works?": RL improved Maj@K but not Pass@K. The authors read this as RL making the output distribution more robust (boosting correct answers already within the model's top samples) rather than adding fundamental capability. This is a caution worth remembering when you read claims about "RL teaches reasoning".

The cost is not free: sampling $G$ outputs per question is more generation work. The paper's claim is about the removed critic, not about total compute being small.

## Run it yourself

```
python3 book/code/ch50_grpo.py
```

It prints every number above: the advantages for the 8-sample group, the process-supervision advantages, the clipped terms, the KL estimator values, the checks that the vectorised advantages match a loop and that the analytic gradient coefficient matches finite differences, and a tiny 5-answer bandit comparing GRPO against REINFORCE without a baseline. In that bandit (20 seeds, $G=8$) the mean probability of the correct answer after 10 steps is 0.771 for the group-normalised update versus 0.478 without a baseline. The plot goes to /tmp/ch50_grpo_bandit.png. It is a toy, not a claim about language models.

## Why it matters / what to remember

- GRPO = PPO-style clipped update + a group mean as the baseline + a KL term in the loss. The critic is gone.
- The advantage $\tilde r_i = (r_i - \bar r)/\text{std}$ is a z-score inside the group; advantages sum to zero.
- A group where every answer gets the same reward carries no learning signal.
- The KL estimator $\rho - \log\rho - 1$ is non-negative and cheap, and sits in the loss, not in the reward.
- The paper's own analysis says RL mostly sharpened the output distribution (Maj@K up, Pass@K flat), so treat "RL adds new skills" claims carefully.

## Common misunderstandings

- "GRPO is a completely new RL algorithm." It keeps PPO's clipping; what is new is where the baseline comes from.
- "No critic means no variance reduction." The group mean is still a baseline (Chapter 30 shows any baseline independent of the action leaves the gradient unbiased); it is just estimated from samples instead of a network.
- "Every token gets its own advantage." In outcome supervision every token of an output shares the same number.
- "The KL term is in the reward as in PPO." In GRPO it is a separate loss term.
- "Process supervision is always better." The paper reports step-aware GRPO+PS above GRPO+OS in its experiments, but DeepSeek-R1 (Chapter 51) deliberately dropped neural process reward models for reasoning RL.

## Check your understanding

### Exercise 1 - Advantages by hand
A group has rewards $\{2,0,4,2\}$. Compute the group-relative advantages (population std).

<details><summary>Show solution</summary>

Mean $=2$; deviations $0,-2,2,0$; variance $=(0+4+4+0)/4=2$; std $=1.4142$. Advantages $\{0,-1.4142,1.4142,0\}$. The two average answers receive no push at all.

</details>

### Exercise 2 - One winner in four
$G=4$ and rewards $\{1,0,0,0\}$. What are the advantages? What do they sum to?

<details><summary>Show solution</summary>

Mean $0.25$; variance $=0.25\times0.75=0.1875$; std $=0.4330$. The winner gets $0.75/0.4330=1.732$; each loser gets $-0.25/0.4330=-0.577$. Sum: $1.732-3\times0.577=0$. A rare success gets a large boost.

</details>

### Exercise 3 - Clipping
With $\varepsilon=0.2$, ratio $0.7$ and $A=-0.7746$, what does the $\min$ choose?

<details><summary>Show solution</summary>

Unclipped: $0.7\times(-0.7746)=-0.5422$. Clipped ratio is $0.8$: $0.8\times(-0.7746)=-0.6197$. The $\min$ is $-0.6197$ (the clipped one). So for a bad answer, once the token's probability has already dropped by more than 20 percent, the objective's gradient with respect to that token vanishes - further decrease is not rewarded.

</details>

### Exercise 4 - The KL estimator
Compute $\rho-\log\rho-1$ for $\rho=2$ and $\rho=0.5$. Why are both positive although $\rho$ is on either side of 1?

<details><summary>Show solution</summary>

$\rho=2$: $2-0.6931-1=0.3069$. $\rho=0.5$: $0.5+0.6931-1=0.1931$. Both positive because $\log\rho\le\rho-1$ with equality only at $\rho=1$. The estimator is asymmetric (0.3069 vs 0.1931), which is fine; it is unbiased for the KL only when tokens are sampled from $\pi_\theta$.

</details>

### Exercise 5 - Conceptual: why not just use the raw reward?
In a group where all five answers are wrong except one correct, why subtract the mean?

<details><summary>Show solution</summary>

Without a baseline, each wrong answer has reward $0$ (no push) and the correct one is pushed up. The gradient is still unbiased but noisy, because an unlucky group gives a very different push than a lucky one. With the mean subtracted, wrong answers are pushed down slightly and the right one up, and the push is centred. The bandit in the script shows learning about 2x faster in steps at the same learning rate.

</details>

### Exercise 6 - Process-supervision credit
An output has three steps with normalised rewards $\{1.5, 1.2, -0.7\}$. What advantage do tokens of the first, second and third step get?

<details><summary>Show solution</summary>

Sum of the normalised rewards from that step onward: first $1.5+1.2-0.7=2.0$; second $1.2-0.7=0.5$; third $-0.7$.

</details>

## Source papers

- arXiv 2402.03300, "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo (first submitted 5 Feb 2024; the text read for this chapter is the HTML version of the latest arXiv revision, v3).
- Read in this order: abstract, Section 4.1.1 (PPO to GRPO, Figure 4), 4.1.2-4.1.3 (outcome and process supervision), 4.2 (settings), then 5.2 (unified paradigm and "Why RL works"). Appendix A.1.6 repeats the derivation of the GRPO gradient.
- Related: Schulman et al., PPO (2017) and "Approximating KL Divergence" (2020), both cited by the paper.

Equation numbers above follow the paper's main text (1, 3, 4) and its appendix (20, 21). The chapter writes $\mathbb{D}_{KL}$ inside the braces exactly as the paper does.

## What's next

Chapter 51 shows what DeepSeek-R1 did with this algorithm at scale: rule-based rewards, no human reasoning traces, and the multi-stage pipeline around it.
