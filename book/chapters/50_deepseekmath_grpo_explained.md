# Chapter 50: DeepSeekMath and GRPO Explained - Reinforcement Learning Without a Critic

## ELI5 (the one-minute version)

Imagine a teacher who gives your whole class the same tricky puzzle. Everybody writes down an answer. The teacher does not have a "perfect answer key in her head" and does not hire a second teacher to guess how well each kid is doing halfway through. She simply looks at the class: "Most of you got about half right today. If you did better than the class average, do more of what you just did. If you did worse than the average, do less of that."

That is the whole trick. Nobody needs a personal coach who predicts your score before you finish; the other answers to the same puzzle are the yardstick. A kid who beats the class average gets a gold star, a kid below the average gets a gentle "try something else", and if the whole class scored exactly the same, nobody learns anything that day, because nobody did better or worse than anybody else.

There is one more rule: a kid may not change so wildly in one day that they turn into someone else, so a rubber band ties each kid to how they used to behave.

**What problem did the authors have?** Reinforcement learning for language models normally needs a huge second network (the "critic") that is as big as the model itself, and training it is hard when only the very last word of an answer gets a score. They wanted the benefits of RL without paying for that second network.

## Where the analogy breaks

The class-average story gets the main point right: the baseline comes from siblings answering the same question, and nobody needs a personal predictor. What it hides is that the "students" here are one single model sampled many times, so the class is not made of different people with different skills; it is the same model's different tries. It also hides the token level. The teacher grades the whole answer, but the update is applied to every single word-piece of that answer, and in the basic version all of them get the same credit. Finally, the "rubber band" is a precise formula (a KL term), and the rule "nobody learns if everybody scores the same" has a real cost: very easy and very hard questions waste compute.

## What you need first

- **Expectation and variance (Chapter 7):** the baseline trick is a statement about the variance of an estimator.
- **Policy gradients and PPO (Chapter 30):** the log-derivative trick, REINFORCE, the advantage and PPO's clipped objective; GRPO is a modification of exactly this.
- **KL divergence (Chapter 21):** the leash to the reference model and the estimator in Equation 4.
- **Reward models (Chapter 37) and RLHF/DPO (Chapter 38):** where the reward comes from and why a KL leash exists.
- **Verifiable rewards (Chapter 39):** the setting where GRPO shines, and pass@k versus majority voting.

## The backstory

Chapter 38 described the classic recipe: train a reward model (Chapter 37), then run PPO (Chapter 30) with a KL leash to a reference model (Chapter 21). PPO [1] is an actor-critic method. Besides the policy, it trains a **value function** that estimates, for each token position, how much reward is still to come. That value function is used as a baseline to reduce variance (Chapter 7 and Chapter 30).

The DeepSeekMath paper [2] (arXiv 2402.03300, DeepSeek-AI and collaborators) names two concrete pains with that setup:

- The value function is "typically another model of comparable size as the policy model", so it adds "a substantial memory and computational burden".
- In the language-model setting "usually only the last token is assigned a reward score by the reward model", which "may complicate the training of a value function that is accurate at each token".

The paper's main story is a 7B model for mathematics: continued pre-training of DeepSeek-Coder-Base-v1.5 7B for 500B tokens, of which 56% come from a 120B-token math corpus mined from Common Crawl (the rest is arXiv, code and natural language), followed by instruction tuning and then RL [2]. The abstract credits the model's math ability to two things: the data pipeline and GRPO. This chapter is only about the second one. In the paper's RL experiments (Section 4.2), the RL stage starts from DeepSeekMath-Instruct 7B and trains on roughly 144K chain-of-thought-format questions related to GSM8K and MATH. The paper reports 88.2% on GSM8K and 51.7% on MATH for the resulting DeepSeekMath-RL 7B using chain-of-thought reasoning [2].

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

The paper notes this fits how reward models are trained anyway [2]: they learn from comparisons between outputs for the same question, so a "better than its siblings" signal "aligns well with the comparative nature of reward models".

Note what disappears: the critic network, and with it its optimizer states, its memory, and its training loss. Note what stays: sampling, the importance-ratio clipping, and a KL term.

## The architecture as a picture

{{diagram:50_grpo_step|One GRPO training step: sample a group, score it, normalise inside the group, take a clipped step with a KL leash. Tap a block for shapes, math and a worked number.}}

### Walking through the diagram, layer by layer

1. **Question q.** One prompt is drawn from the training set. It is the only input from outside the loop; everything below happens to this one question's group.
2. **Old policy sampling.** The policy as it was at the start of the step writes $G$ complete answers. These are the "siblings". In the DeepSeekMath-RL experiments the paper used $G=64$ and a maximum length of 1024 tokens [2], so one question can cost up to $64\times1024=65{,}536$ generated tokens (my multiplication). The output goes to the verifier (whole answers) and, later, to the ratio (token probabilities).
3. **The G outputs.** We keep each answer together with its token log-probabilities under the old policy. They are the raw material for both the reward and the gradient.
4. **Verifier or reward model.** One number per whole answer. In DeepSeekMath this was a trained reward model; with a checker it is simply 1 or 0. This is the only place where "what is good" enters the algorithm.
5. **Rewards.** A vector of $G$ numbers such as $(1,0,0,1)$.
6. **Group mean and std.** Two scalars. The mean is the baseline that replaces PPO's value network.
7. **Advantages.** Each reward becomes a z-score. For outcome supervision every token of answer $i$ gets the same $\hat A_i$, and the advantages in a group sum to zero.
8. **Ratio and clip.** For each token, $\rho=\pi_\theta/\pi_{\theta_{old}}$ is multiplied by the advantage and clipped. The advantage arrives from above, the probabilities from the sampling step. It exists so that one batch of samples cannot drag the policy far.
9. **Reference model.** A frozen copy of an earlier policy (the SFT model, or the policy at the start of an iteration in the iterative variant).
10. **KL term.** Per token, $\rho_{ref}-\log\rho_{ref}-1$ with $\rho_{ref}=\pi_{ref}/\pi_\theta$. Non-negative and almost free, because it only needs log-probabilities you already have.
11. **Objective.** The clipped term minus $\beta$ times the KL, averaged over tokens, outputs and questions.
12. **Gradient step.** One optimiser step (learning rate $10^{-6}$ as reported for DeepSeekMath-RL), then $\pi_{old}\leftarrow\pi_\theta$. The dashed arrow is that loop.

**How the pieces fit together.** One training step is: pick a question; let the current policy try it $G$ times; let a judge grade each try; turn grades into "better or worse than my siblings" numbers; nudge up the probability of every token in better-than-average tries and nudge down the worse ones, but never more than the clip allows and never so far that the model leaves the reference behind. No second network is involved.

### PPO versus GRPO, block by block

{{diagram:50_ppo_vs_grpo|The same job done two ways. Left: PPO with a learned critic and GAE. Right: GRPO with a group mean. Tap any block.}}

Read the two columns top to bottom. Both sample and score. They differ from row three on: PPO adds a KL penalty to the reward, needs a **value network** (a second model of comparable size), builds a per-token advantage with GAE, and updates two models. GRPO computes a group mean and std, builds one advantage per answer, keeps the KL as its own loss term and updates only the policy.

**In numbers (real-world cost).** Take a 7B-parameter policy (the size of DeepSeekMath). A critic "of comparable size" adds roughly $7\times10^9$ parameters. At 2 bytes per parameter that is $14$ GB of weights, and fp32 Adam moments (8 bytes per parameter) add another $56$ GB, about $70$ GB for the critic alone. These byte counts are my arithmetic under stated assumptions, not figures from the paper. In exchange GRPO samples $G=64$ answers per question instead of one: more generation, but no second model to store or train.

**In numbers (what GAE does).** Standard GAE [3] is $A_t=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$ with $\delta_t=r_t+\gamma V_{t+1}-V_t$ (the DeepSeekMath paper only cites it). Toy: 3 tokens, critic values $V=(0.4,0.5,0.7)$, no reward until the last token, which gets $1$, $\gamma=1$. Then $\delta=(0.1,0.2,0.3)$. With $\lambda=1$: $A=(0.6,0.5,0.3)$. With $\lambda=0.95$: $A=(0.561,0.485,0.3)$. The advantage moves with $\lambda$; the R1 paper notes PPO is "highly sensitive" to this coefficient [4] (Chapter 51). GRPO has no such knob.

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
- $\text{clip}(\cdot, 1-\varepsilon, 1+\varepsilon)$ stops the ratio from moving too far [1]; the $\min$ keeps the pessimistic one of the clipped and unclipped terms. Remove the clip and a single lucky sample can drag the policy far away.
- $\frac{1}{|o|}\sum_t$ averages over tokens, so each answer is length-normalised.

**In numbers.** A 3-token answer with ratios $\rho=(1.1,0.9,1.5)$, advantage $A_t=0.5$ for all tokens and $\varepsilon=0.2$. Token 1: $\min(0.55,\,1.1\times0.5)=0.55$. Token 2: $\min(0.45,\,0.9\times0.5)=0.45$ (0.9 is inside $[0.8,1.2]$ so nothing is clipped). Token 3: $\min(0.75,\,1.2\times0.5)=0.6$ (clipped). Average: $(0.55+0.45+0.6)/3=0.5333$. The jump to $\rho=1.5$ earned only $0.6$ instead of $0.75$: the clip caps the reward for moving too far.

In PPO the KL leash lives in the reward (Equation 2 of [2]): a per-token penalty $r_t = r_\varphi(q,o_{\le t}) - \beta\log\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{ref}(o_t|q,o_{<t})}$, where $\pi_{ref}$ is usually the initial SFT model and $\beta$ the penalty coefficient.

**In numbers.** With $\beta=0.04$ and a token whose log-ratio $\log(\pi_\theta/\pi_{ref})$ is $0.1$ (the policy is about 10.5 percent more likely than the reference to emit it), the penalty subtracted from that token's reward is $0.04\times0.1=0.004$. Because PPO subtracts it at every token, a 1000-token answer whose tokens all drift by that amount loses $4.0$ in total reward, which is why the paper notes PPO's approach "may implicitly penalize the length of the response" (Appendix A.3 of the R1 paper [4], Chapter 51).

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

**In numbers.** Two answers, $\beta=0$ to keep it simple, $\varepsilon=0.2$. Answer 1 has 2 tokens, $A=+1$, ratios $(1.1,1.3)$: terms $1.1$ and $\min(1.3,1.2)=1.2$, mean $1.15$. Answer 2 has 3 tokens, $A=-1$, ratios $(0.9,1.0,0.7)$: terms $-0.9$, $-1.0$ and $\min(-0.7,-0.8)=-0.8$, mean $-0.9$. Objective $=(1.15+(-0.9))/2=0.125$. Note each answer is averaged over its own length first, so a long answer does not get more total weight than a short one (a design choice of this formula). **Real-scale values** reported for DeepSeekMath-RL: $\beta=0.04$, $G=64$, maximum length 1024, learning rate $10^{-6}$.

### The KL estimator (Equation 4)

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] = \frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})} - \log\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})} - 1
$$

**Reading it like a sentence:**
- Write $\rho = \pi_{ref}/\pi_\theta$ for the token's probability ratio. The estimator is $\rho - \log\rho - 1$.
- It is $0$ when $\rho=1$ (the two models agree on this token) and positive otherwise, because $\log\rho \le \rho-1$. The paper says it is "guaranteed to be positive" and cites Schulman (2020) [5] for it being an unbiased estimator when the token is sampled from $\pi_\theta$. The script checks both numerically.
- It is evaluated only on the sampled token, so it costs nothing beyond the log-probabilities you already have.
- It is not the plain $\log(\pi_\theta/\pi_{ref})$ that PPO-style penalties use. That quantity can be negative for individual samples; this one cannot.

**In numbers.** With $\rho=\pi_{ref}/\pi_\theta$: $\rho=0.5$ gives $0.5+0.6931-1=0.1931$; $\rho=0.8$ gives $0.0231$; $\rho=1$ gives $0$; $\rho=1.25$ gives $0.0269$; $\rho=2$ gives $0.3069$. A token whose probability the policy has doubled relative to the reference ($\rho=0.5$) gets an estimator value of $0.19$; with $\beta=0.04$ that is $0.0077$ in the loss, small next to an advantage of order 1. The script confirms the estimator's average over samples equals the true KL: for $\pi=(0.5,0.3,0.2)$ and $\pi_{ref}=(0.3,0.4,0.3)$ the true KL is $0.08802$ and a 400,000-sample average gives $0.08806$.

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
- The paper's later experiments find that this step-aware variant (written GRPO+PS) did better than outcome supervision (GRPO+OS) in its 1.3B comparison in Figure 5 [2]. The paper reports this from a figure; the chapter does not quote values.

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

**In numbers.** Take a token of a correct answer with $\hat A=+1.291$, $\beta=0.04$ and $\pi_{ref}/\pi_\theta=0.8$: the coefficient is $1.291+0.04\times(0.8-1)=1.283$, so the KL part shaves $0.008$ off the push. Now a token with $\hat A=0$ (an average answer) where the policy has become less likely than the reference, $\pi_{ref}/\pi_\theta=2$: the coefficient is $0+0.04\times(2-1)=+0.04$, a gentle push back up toward the reference. The finite-difference check in the script reproduces the gradient of a 4-token softmax policy: $(-0.2230,-0.7046,1.1167,-0.1891)$ both ways.

### Iterative RL (Section 4.1.4, Algorithm 1)

The reward model can go stale as the policy improves. The paper's iterative GRPO generates new training data for the reward model from policy samples and keeps training it "using a replay mechanism that incorporates 10% of historical data" [2], then resets the reference model to the current policy. Hyperparameters reported for DeepSeekMath-RL: policy learning rate 1e-6, KL coefficient 0.04, 64 sampled outputs per question, max length 1024, batch size 1024, with a single policy update after each exploration stage.

## Derive it step by step

### Derivation 1 - a baseline does not bias the gradient

Chapter 30's policy gradient for one sampled answer is $\hat g = (r - b)\,\nabla_\theta\log\pi_\theta(o)$. We need $\mathbb{E}[b\,\nabla\log\pi_\theta(o)]=0$ when $b$ does not depend on the sampled $o$.

1. Write the expectation as a sum over all possible answers: $\mathbb{E}_{o\sim\pi_\theta}[b\,\nabla\log\pi_\theta(o)]=\sum_o \pi_\theta(o)\,b\,\nabla\log\pi_\theta(o)$.
2. Use $\nabla\log\pi=\nabla\pi/\pi$ (the log-derivative trick of REINFORCE [6]): $\pi_\theta(o)\nabla\log\pi_\theta(o)=\nabla\pi_\theta(o)$.
3. So the sum is $b\sum_o\nabla\pi_\theta(o)$, pulling the constant $b$ out.
4. Swap sum and gradient: $b\,\nabla\sum_o\pi_\theta(o)$.
5. Probabilities sum to one, $\sum_o\pi_\theta(o)=1$, a constant, so its gradient is $0$. The whole term is $0\cdot b=0$. $\blacksquare$

**Caveat that matters here.** The GRPO baseline is the mean of $G$ samples *including* output $i$ itself, so it does depend slightly on $o_i$. The argument above is then only approximate for small $G$ (the leave-one-out mean would be exactly independent). I state this as my own note; the paper does not discuss it.

**In numbers.** $\pi=(0.5,0.3,0.2)$ over three answers, $\nabla_{\text{logit}_1}\log\pi(a)=\mathbf 1[a=1]-\pi_1$: $0.5\times(1-0.5)+0.3\times(0-0.5)+0.2\times(0-0.5)=0.25-0.15-0.10=0$. The script prints the same zero.

### Derivation 2 - why $\rho-\log\rho-1$ estimates the KL without bias

We want $\mathbb{E}_{o\sim\pi_\theta}[\rho-\log\rho-1]=D_{KL}(\pi_\theta\|\pi_{ref})$ with $\rho=\pi_{ref}(o)/\pi_\theta(o)$.

1. Split the expectation into three: $\mathbb{E}[\rho]-\mathbb{E}[\log\rho]-1$.
2. $\mathbb{E}[\rho]=\sum_o\pi_\theta(o)\frac{\pi_{ref}(o)}{\pi_\theta(o)}=\sum_o\pi_{ref}(o)=1$ (the samples come from $\pi_\theta$, which cancels).
3. $-\mathbb{E}[\log\rho]=\sum_o\pi_\theta(o)\log\frac{\pi_\theta(o)}{\pi_{ref}(o)}=D_{KL}(\pi_\theta\|\pi_{ref})$ by definition.
4. Total: $1+D_{KL}-1=D_{KL}$. $\blacksquare$
5. Non-negativity per sample: $\log\rho\le\rho-1$ for all $\rho>0$, so $\rho-\log\rho-1\ge0$.

**In numbers.** For $\pi=(0.5,0.3,0.2)$, $\pi_{ref}=(0.3,0.4,0.3)$: $\mathbb{E}[\rho]=1.000$, $-\mathbb{E}[\log\rho]=0.08802$, and the exact sum of the three terms is $0.08802$.

### Derivation 3 - where the gradient coefficient comes from

Assume one update per exploration stage, so $\pi_{\theta_{old}}=\pi_\theta$ at the moment we differentiate and the clip is inactive. One token's term is $\frac{\pi_\theta}{\pi_{\theta_{old}}}\hat A-\beta(\rho-\log\rho-1)$ with $\rho=\pi_{ref}/\pi_\theta$.

1. First part: $\nabla\frac{\pi_\theta}{\pi_{\theta_{old}}}=\frac{\nabla\pi_\theta}{\pi_{\theta_{old}}}=\frac{\pi_\theta}{\pi_{\theta_{old}}}\nabla\log\pi_\theta$. At $\pi_\theta=\pi_{\theta_{old}}$ the factor is $1$, giving $\hat A\,\nabla\log\pi_\theta$.
2. KL part: $\rho=\pi_{ref}/\pi_\theta$, so $\nabla\rho=-\rho\,\nabla\log\pi_\theta$, and $\nabla\log\rho=-\nabla\log\pi_\theta$.
3. Then $\nabla(\rho-\log\rho-1)=-\rho\nabla\log\pi_\theta+\nabla\log\pi_\theta=-(\rho-1)\nabla\log\pi_\theta$.
4. Multiply by $-\beta$: the KL part contributes $+\beta(\rho-1)\nabla\log\pi_\theta$.
5. Add: $\big[\hat A+\beta(\tfrac{\pi_{ref}}{\pi_\theta}-1)\big]\nabla\log\pi_\theta$, the paper's gradient coefficient. $\blacksquare$

**In numbers.** The script differentiates a 4-logit softmax policy numerically and gets exactly the analytic coefficient times $\nabla\log\pi$.

### Derivation 4 - how often does a group carry no signal?

For a question where each answer is independently correct with probability $p$ and rewards are 0/1, all $G$ rewards are equal with probability $p^G+(1-p)^G$ (all correct, or all wrong). Then std $=0$ and every advantage is zero.

**In numbers.** $G=16$ (R1-Zero's group size, next chapter): $p=0.5$ gives $3.1\times10^{-5}$; $p=0.9$ gives $0.185$; $p=0.99$ gives $0.851$. $G=64$ (DeepSeekMath-RL): $p=0.9$ gives $0.0012$; $p=0.99$ gives $0.526$; $p=0.05$ gives $0.0375$. So a question the model solves 99 percent of the time is wasted in more than half of the groups, even at $G=64$. Bigger groups reduce wasted groups but cost more samples.

### Try to reconstruct it yourself

Without scrolling up: (a) write the advantage for $G=3$ rewards $(1,0,0)$; (b) show that the KL estimator's expectation under $\pi_\theta$ is the KL; (c) say in one sentence why the GRPO gradient coefficient has $+\beta(\rho-1)$ and not $-\beta(\rho-1)$.

<details><summary>Show solution</summary>

(a) Mean $1/3$, variance $\frac13\cdot\frac23=\frac29$, std $0.4714$; advantages $(0.667/0.4714,\ -0.333/0.4714,\ -0.333/0.4714)=(1.414,-0.707,-0.707)$. (b) $\mathbb{E}[\rho]=1$ and $-\mathbb{E}\log\rho=D_{KL}$, so the estimator averages to $1+D_{KL}-1$. (c) The loss subtracts $\beta$ times a quantity that is minimised at $\rho=1$; ascending $J$ therefore pushes the token's probability up when $\pi_\theta<\pi_{ref}$ ($\rho>1$) and down when it is above the reference.

</details>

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
| Reported behaviour | standard in RLHF [7] | "significantly reducing training resources"; used for DeepSeekMath-RL |

What the paper reports empirically (always check the figures yourself):
- DeepSeekMath-RL 7B improves over DeepSeekMath-Instruct 7B on all evaluation metrics [2], although RL used only GSM8K/MATH-style chain-of-thought data.
- In the unified-paradigm study (Section 5.2.1; SFT, RFT, DPO, Online RFT, PPO, GRPO compared as different data source / reward / gradient coefficient choices), online sampling beat offline sampling, and GRPO beat Online RFT [2].
- Section 5.2.2, "Why RL works?": RL improved Maj@K but not Pass@K [2]. The authors read this as RL making the output distribution more robust (boosting correct answers already within the model's top samples) rather than adding fundamental capability. This is a caution worth remembering when you read claims about "RL teaches reasoning".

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

## References

[1] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv preprint. <https://arxiv.org/abs/1707.06347>

[2] Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv preprint (v3, 27 April 2024). <https://arxiv.org/abs/2402.03300>

[3] Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *International Conference on Learning Representations (ICLR 2016)*. <https://arxiv.org/abs/1506.02438>

[4] DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Wang, P., et al. (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv preprint (v2, 4 January 2026). <https://arxiv.org/abs/2501.12948>

[5] Schulman, J. (2020). Approximating KL Divergence. Blog post, 7 March 2020. <http://joschu.net/blog/kl-approx.html>

[6] Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3-4), 229-256. <https://doi.org/10.1007/BF00992696>

[7] Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., et al. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. <https://arxiv.org/abs/2203.02155>
