# Chapter 51: DeepSeek-R1 Explained - Reasoning From Reinforcement Learning

## ELI5 (the one-minute version)

Picture two ways to teach a kid to play chess. In the first, a coach shows the kid thousands of finished games annotated by grandmasters: "play like this". The kid copies the grandmasters, and can never get much better than the examples, because copying has a ceiling.

In the second way, you hand the kid a board and only tell them one thing at the end of every game: "you won" or "you lost". Nobody explains how to think. The kid plays and plays, and slowly starts doing things nobody showed them: pausing before a move, double-checking a trade, saying "hang on, that was a mistake, let me re-think".

The R1 team tried the second way with a language model on maths and coding problems, where a computer program can check the final answer, so "you won / you lost" is cheap and honest. The model began writing longer and longer "thinking" before its answer, and began to check itself. But a kid who learned everything alone also develops odd habits (mumbling in two languages at once). So the team ran a second, tidier teaching round with some human-style examples, and finally used the big model as a coach to teach smaller models.

**What problem did the authors have?** How to get strong step-by-step reasoning without paying humans to write thousands of reasoning traces - and without the reward cheating that learned judges invite.

## The backstory

Before this paper, the usual route to a reasoning model was: collect human-written chain-of-thought examples, fine-tune on them (SFT), then maybe polish with RLHF using a learned reward model (Chapters 37-38). The DeepSeek-R1 paper (arXiv 2501.12948, DeepSeek-AI) lists the drawbacks of the first step in its introduction: dependence on human-annotated reasoning traces "hinders scalability and introduces cognitive biases", and by copying human thought processes, "performance is inherently capped by the human-provided exemplars".

Their bet: use the algorithm of Chapter 50 (GRPO), a base model (DeepSeek-V3-Base), and a reward that only looks at whether the **final answer** is right (the verifiable-reward idea of Chapter 39). The paper states that the reward is "solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself" and that they "bypass the conventional SFT phase before RL".

Two things in the paper are worth knowing up front. First, the text I read is the second arXiv version (v2, stamped 04 Jan 2026 in the HTML; the original appeared 22 Jan 2025), which carries a long appendix; section numbers below follow that version. Second, the authors say that small models were a problem: in their early experiments a 7B dense model and a 16B mixture-of-experts model "consistently failed to yield meaningful improvements" on AIME, and larger bases (a 32B dense model, a 230B MoE and the 671B MoE) were needed.

## The core idea in plain words

There are two models and one recipe.

```
DeepSeek-V3-Base
   |
   | (A) RL only, rule-based reward: accuracy + format        --->  DeepSeek-R1-Zero
   |        strong reasoning, but messy (mixed languages, hard to read)
   |
   | (B) the full pipeline                                     --->  DeepSeek-R1
   |      1. cold-start SFT on thousands of readable long CoTs        (Dev1)
   |      2. reasoning-oriented RL (GRPO) + language consistency      (Dev2)
   |      3. rejection sampling -> ~600k reasoning + ~200k general SFT (Dev3)
   |      4. second RL stage: reasoning rules + helpful/harmless RMs   (R1)
   |
   | (C) distill: fine-tune smaller Qwen / Llama models on the 800k samples
```

Pure RL (A) shows that **reasoning behaviour can be incentivised**. The pipeline (B) fixes what pure RL left rough and makes the model good at general tasks too. Distillation (C) shares the result cheaply.

## The math, simplified

R1 reuses Chapter 50's algorithm, but the paper rewrites it at the sequence level. Here is the version printed in the R1 paper (Equations 1-3) - note it is a simplified form of the DeepSeekMath one, where the ratio and KL were per token:

$$
\begin{aligned}
\mathcal{J}_{GRPO}(\theta) &= \mathbb{E}_{q\sim P(Q),\,\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{old}}(O|q)}\\
&\quad\frac1G\sum_{i=1}^{G}\Big(\min\Big(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}A_i,\\
&\text{clip}\Big(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)},1-\varepsilon,1+\varepsilon\Big)A_i\Big)\\
&-\beta\,\mathbb{D}_{KL}\big(\pi_\theta\,\|\,\pi_{ref}\big)\Big)
\end{aligned}
$$

**Reading it like a sentence:**
- For each question, sample a group of $G$ outputs from the old policy, score them, and increase the probability of those better than their group.
- $\pi_\theta(o_i|q)$ over $\pi_{\theta_{old}}(o_i|q)$ is the importance ratio of a whole output (the paper writes it without the token-level indices; the underlying implementation is token-level as in Chapter 50 - this is my reading, the R1 text itself just uses the compact form).
- The $\min/\text{clip}$ pair is the PPO trust region (Chapter 30); remove it and a single update can overshoot.
- $-\beta\,\mathbb{D}_{KL}$ is the leash to the reference policy; remove it and the policy may wander arbitrarily far.

$$
\mathbb{D}_{KL}\big(\pi_\theta\,\|\,\pi_{ref}\big) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log\frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1,
\qquad
A_i = \frac{r_i - \operatorname{mean}(\{r_1,\dots,r_G\})}{\operatorname{std}(\{r_1,\dots,r_G\})}
$$

**Reading it like a sentence:**
- The KL estimator is the non-negative $\rho-\log\rho-1$ from Chapter 50, with $\rho=\pi_{ref}/\pi_\theta$.
- $A_i$ is the z-score of output $i$'s reward within its group. It says "better or worse than your siblings, in units of their spread". No critic is needed.
- If you change std to a constant, questions with a wide spread of rewards would dominate the update.

### The reward of R1-Zero (Equation 4)

$$
\text{Reward}_{\text{rule}} = \text{Reward}_{\text{acc}} + \text{Reward}_{\text{format}}
$$

**Reading it like a sentence:**
- $\text{Reward}_{\text{acc}}$ checks correctness with rules: for maths, the final answer must be given in a specified format (for example inside a box) so it can be matched against the known result; for code, a compiler runs the answer against predefined test cases.
- $\text{Reward}_{\text{format}}$ rewards putting the reasoning between the tags `<think>` and `</think>` (the answer goes in `<answer>`). The paper's template (its Table 1) is a plain conversation prompt that asks the model to think first and then answer.
- The paper says the two are "combined with the same weight".
- No neural reward model is used for reasoning tasks, "whether outcome-based or process-based", because the authors observed that "neural reward models are susceptible to reward hacking during large-scale reinforcement learning" and that retraining them is costly.
- If you removed the accuracy term the model could earn full reward by emitting empty tags; if you removed the format term the thinking would no longer be delimited and analysable.

### Rewards added in the later stages (Equations 7 and 8-10)

$$
\text{Reward}_{\text{language}} = \frac{\text{Num}(\text{Words}_{\text{target}})}{\text{Num}(\text{Words})}
$$

$$
\begin{aligned}
\text{Reward} &= \text{Reward}_{\text{reasoning}} + \text{Reward}_{\text{general}} + \text{Reward}_{\text{language}}\\
\text{Reward}_{\text{reasoning}} &= \text{Reward}_{\text{rule}}\\
\text{Reward}_{\text{general}} &= \text{Reward}_{\text{reward\_model}} + \text{Reward}_{\text{format}}
\end{aligned}
$$

**Reading it like a sentence:**
- The language consistency reward is the fraction of words in the chain of thought that are in the target language. A thought written entirely in the question's language scores 1.0; half-English half-Chinese scores about 0.5. The paper says it slightly reduced benchmark performance in an ablation but made output more readable.
- In the final RL stage, reasoning prompts are still scored by rules, while general prompts (helpfulness, harmlessness) are scored by learned reward models: a helpfulness model trained on 66,000 preference pairs and a safety model trained on 106,000 labelled prompts (numbers as reported).
- Learned reward models are used only for non-reasoning data and for a limited number of steps. The paper says that more steps with the model-based preference reward "may lead to reward hacking".

### Reported training settings

For R1-Zero: learning rate 3e-6, KL coefficient 0.001, sampling temperature 1, 16 sampled outputs per question, maximum length 32,768 tokens (raised to 65,536 after step 8.2k), 32 unique questions per step (a batch of 512 outputs), 10,400 steps (1.6 epochs), reference model replaced by the latest policy every 400 steps. For the first stage of R1 the paper also states a GRPO clip ratio $\varepsilon$ of 10 (as printed; it explains that a lower value truncates the gradient of many tokens and a higher one can destabilise training). The second RL stage lowers the temperature to 0.7 and runs 1,700 steps, with the general preference data used only in the last 400.

## A tiny worked example by hand

One question, $G=8$ sampled outputs. Each gets accuracy reward 1 (correct) or 0 and format reward 1 (tags used) or 0. Totals: $\mathbf r=\{2,2,1,1,1,0,2,1\}$.

1. Sum $=10$, mean $=1.25$.
2. Squared deviations: three outputs at $0.75^2=0.5625$, four at $0.25^2=0.0625$, one at $1.25^2=1.5625$; total $3.5$, variance $0.4375$, std $0.6614$.
3. Advantages: reward 2 gives $0.75/0.6614=1.134$; reward 1 gives $-0.25/0.6614=-0.378$; reward 0 gives $-1.25/0.6614=-1.890$.

Observe the effect of "same weight": a correct answer that forgot the tags (reward 1) and a wrong answer that used the tags (reward 1) receive the **same** advantage, $-0.378$ here. That is why the format term is easy to satisfy early (the toy below learns it within about 50 steps) and the accuracy term does the long-run steering.

Language reward: if 45 of the 50 words in a chain of thought are in the question's language, $\text{Reward}_{\text{language}}=0.9$.

**The shape of the learning curve in the paper.** The paper reports for R1-Zero on AIME 2024 an average pass@1 rising from 15.6% to 77.9% over training, and 86.7% with self-consistency decoding (majority voting over samples). It also reports that average response length on the training set keeps growing during RL.

## The "aha moment" as the paper states it

In Table 2 the authors show an intermediate R1-Zero response to the algebra question "if $a>1$, the sum of the real solutions of $\sqrt{a-\sqrt{a+x}}=x$". Halfway through, the model writes "Wait, wait. Wait. That's an aha moment I can flag here." and then restarts the derivation step by step. The authors call it "an aha moment for us".

What the paper says, precisely:
- The model produced a spontaneous re-evaluation inside its chain of thought, in an anthropomorphic tone.
- In the appendix (C.2, Figure 9) they counted reflective words picked by three human experts ("wait", "mistake", "however", "verify", "check", and others). The count rose "5- to 7-fold compared to the start of training".
- The word "wait" was "nearly absent during early training, showed occasional usage between steps 4000-7000, and then exhibited significant spikes after step 8000".

What it does not establish: the paper does not claim the model "understands" anything. Its reference list also contains a third-party note titled "There may not be aha moment in r1-zero-like training - a pilot study" (cited in the related-work section); I only saw the title, not its content, so I draw no conclusion from it. Treat the "aha moment" as an observed behaviour pattern plus a vivid transcript, not as proof of a new cognitive ability.

## What actually changed vs. before

| Item | Conventional (SFT then RLHF) | R1-Zero | R1 (full pipeline) |
|---|---|---|---|
| Human reasoning traces | human-written traces (the paper's concern) | none | "thousands" of cold-start examples, then self-generated data |
| Reward for reasoning | learned reward model | rules: accuracy + format | rules for reasoning; learned models only for general data |
| Critic | PPO's value network | none (GRPO) | none (GRPO) |
| Readability | high | poor, with language mixing | repaired by cold start and language reward |

The paper's numbers for how the stages look on AIME 2024 pass@1 (its Table 3): R1-Zero 77.9, Dev1 59.0, Dev2 74.0, Dev3 78.1, final R1 79.8. The drop at Dev1 is the paper's own observation: "due to the limited size of the cold-start dataset, Dev1 exhibits a partial degradation in reasoning performance". Reasoning RL (Dev2) recovered most of it. The authors say the final stage mostly improved general instruction following and user preference.

**Stage by stage, as the paper describes them.**
1. Cold start: they collect "thousands" of long chain-of-thought examples. Raw R1-Zero traces were converted by human annotators into a more conversational first-person style, then an LLM rewrote more in that style, then humans checked again. The paper says the motivation is "primarily product-driven" and warns that human-like patterns "may elicit unwarranted trust from users".
2. Reasoning RL with GRPO, rule-based rewards plus the language consistency reward.
3. Rejection sampling from the stage-2 checkpoint: sample multiple responses per prompt, keep only the correct ones, filter mixed-language and unreadable chains. About 600k reasoning samples plus about 200k non-reasoning ones (writing, factual QA, translation, and so on) give the roughly 800k SFT set.
4. Second RL stage with the combined reward above.

**Distillation.** The smaller models (Qwen and Llama based: 1.5B, 7B, 14B, 32B, 8B, 70B) were fine-tuned with SFT only on the 800k samples, 2-3 epochs, no RL stage. The paper's reasoning for including this: "models distilled from high-quality teacher outputs consistently outperform those trained directly on human-generated data". In its direct comparison (Appendix F.1), RL alone for over 10K steps on Qwen2.5-32B-Base (Qwen2.5-32B-Zero) reached AIME 2024 pass@1 of 47.0, whereas DeepSeek-R1-Distill-Qwen-32B reached 72.6. The authors conclude that distillation is economical and effective, but that "advancing beyond the boundaries of human intelligence may still require more powerful base models and larger-scale reinforcement learning".

## What the paper says did not work

Appendix G.2 ("Unsuccessful Attempts"), with the caveat that it "does not imply that these approaches are incapable of developing effective reasoning models":

- **Process reward models (PRMs)**: (1) it is hard to define a fine-grained step in general reasoning; (2) deciding whether an intermediate step is right is hard, automated labels are poor and manual labels do not scale; (3) a model-based PRM "inevitably leads to reward hacking" and its retraining complicates the pipeline. PRMs help to rerank top-N answers or guide search, but their benefit was "limited compared to the additional computational overhead".
- **Monte Carlo Tree Search (MCTS)**, inspired by AlphaGo/AlphaZero: token generation has an exponentially larger search space than chess; capping node expansion led to local optima; and a fine-grained value model is hard to train, which blocked the iterative loop. MCTS plus a pre-trained value model can help at inference, but iterative self-improvement through search remained hard.
- **Small base models**: the early 7B dense and 16B MoE models gave no meaningful AIME gains under RL; the authors suspected the models could not exploit long chains of thought (they showed repetition as responses got longer).

Compare with Chapter 50: DeepSeekMath tested process supervision and found it helpful, but R1's authors decided not to use neural process rewards for large-scale reasoning RL. Both statements are in the papers; they are not contradictory, since the setups differ.

## Run it yourself

```
python3 book/code/ch51_r1_reward_toy.py
```

The script builds a toy "verifiable task": each response picks a format (follows the tag template or not) and a thinking length (short, medium, long), and P(correct) is assumed to be 0.30, 0.60, 0.85 for the three lengths. The reward is accuracy plus format with equal weight, and training uses group-normalised advantages with no critic. Averaged over 5 seeds with 16 prompts per step and $G=16$:

- Mean reward goes from about 1.10 at step 0 to 1.79 at step 50 and 1.83 at step 199 (the optimum is 1.85).
- The share of responses following the format goes from about 0.52 to 0.98 within 50 steps.
- Mean thinking length (pretend tokens) rises from about 1,025 to 1,852 at step 50 and 1,974 at step 199.
- Two simpler estimators (raw reward without baseline; mean-subtracted only) learn about as well but a bit slower in this toy (mean reward at step 50: 1.730 and 1.713 against 1.791).
- With group normalisation, 3.7% of groups have zero spread at step 199, so they give no reward signal - saturation costs sample efficiency.

This is a toy. The length growth is built into the assumed accuracy curve; the script shows only that a reward which sees nothing but the final answer is enough to push the policy toward longer thinking *if longer thinking helps*. It demonstrates mechanism, not the real model's behaviour.

## Why it matters / what to remember

- Pure RL with verifiable rewards (accuracy + format) was enough to raise reasoning performance and lengthen chains of thought, per the paper's R1-Zero results.
- GRPO's group z-score replaces the critic; the rule-based reward replaces the learned reward model for reasoning.
- The released R1 is a pipeline: small cold start, reasoning RL, rejection-sampling SFT, final RL; each stage fixes something (readability, breadth, preferences).
- The authors found distilling into small models beat running RL directly on a 32B base in their comparison.
- A reliable verifier is the ingredient. The paper warns that learned rewards invite reward hacking and that writing-like tasks lack a trustworthy rule.

## Common misunderstandings

- "R1 learned to reason from nothing." R1-Zero started from DeepSeek-V3-Base, a pre-trained model; the paper itself argues that pre-trained checkpoints "inherently possess substantial potential".
- "The final R1 is pure RL." No: it has cold-start SFT, a rejection-sampling SFT round, and two RL stages.
- "The aha moment proves emergent understanding." It is a transcript of reflective behaviour plus a word-frequency count; the paper's own wording is about observed self-evolution, and it is one cherry-picked example, not a measurement of understanding.
- "Process reward models are useless." The paper says they were not worth the cost in its large-scale RL and that its attempt does not rule them out.
- "RL always beats distillation." In the paper's 32B comparison distillation won; the authors expect new frontiers to still need RL on stronger bases.

## Check your understanding

### Exercise 1 - Advantages with an accuracy plus format reward
Rewards in a group of 4 are $\{2,1,1,0\}$. Compute the advantages (population std).

<details><summary>Show solution</summary>

Mean $1$; deviations $1,0,0,-1$; variance $0.5$; std $0.7071$. Advantages $\{1.414,0,0,-1.414\}$. The two middle outputs are exactly average, whichever of accuracy or format they missed.

</details>

### Exercise 2 - Why is the format reward easy to learn first?
In the toy script about half the initial outputs use the tags. Explain why the format share saturates within about 50 steps while thinking length keeps changing.

<details><summary>Show solution</summary>

The format reward is deterministic and independent of the question: every format-following output gains exactly 1 over its siblings that did not. Accuracy is noisy (it depends on the sampled reasoning and on chance), so its signal is weaker and slower. Early in training the format difference dominates the group spread.

</details>

### Exercise 3 - Language consistency
A chain of thought has 120 words, of which 108 are in the target language. What is $\text{Reward}_{\text{language}}$, and what does it do to the final reward?

<details><summary>Show solution</summary>

$108/120=0.9$. It is simply added to the total reward (Equation 8 of the paper), so mixed-language chains are penalised by up to 1 unit compared to clean ones, on the same scale as the accuracy and format terms.

</details>

### Exercise 4 - Conceptual: why not use a learned reward model for maths?
Give two reasons the authors gave, in your own words.

<details><summary>Show solution</summary>

Neural reward models are susceptible to reward hacking when the policy is optimised hard against them for many steps, and retraining them as the policy changes costs compute and complicates the pipeline. A rule-based checker of the final answer cannot be argued with by the policy.

</details>

### Exercise 5 - Rejection sampling by hand
A prompt gets 16 samples and 5 are correct. After filtering for correctness (and readability), how many go into the SFT set for this prompt? What happens to a prompt with 0 correct samples?

<details><summary>Show solution</summary>

Five (fewer if some fail readability filters). A prompt with zero correct samples contributes nothing: rejection sampling can only distil what the model already sometimes gets right, which is why the R1 pipeline needs RL first.

</details>

### Exercise 6 - Reading the stage table
Using the paper's AIME 2024 numbers (R1-Zero 77.9, Dev1 59.0, Dev2 74.0, Dev3 78.1, R1 79.8), by how many points did Dev1 fall below R1-Zero, and what did the authors blame?

<details><summary>Show solution</summary>

$77.9-59.0=18.9$ points. The authors attribute the degradation to the limited size of the cold-start dataset, which is later repaired by reasoning RL.

</details>

## Source papers

- arXiv 2501.12948, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", DeepSeek-AI. First submitted 22 Jan 2025; the text read for this chapter is the v2 HTML version (stamped 04 Jan 2026).
- arXiv 2402.03300, "DeepSeekMath" (the GRPO source; Chapter 50).
- Read in this order: Section 2 (R1-Zero, rewards, Table 1-2), Section 3 (pipeline, Figure 2, Table 3), Appendix A.3 (GRPO vs PPO), B.3 (cold start and 800K data), C.2 (reflective words), F (distillation vs RL), G.2 (unsuccessful attempts).

Facts I could not verify independently of the paper: the benchmark numbers are as reported by the authors; I did not re-run any model. I did not verify claims in the appendix references (for example the third-party pilot study named in the aha-moment section) beyond noting they appear in the reference list.

## What's next

Chapter 41 shows how to evaluate such models honestly (pass@k, majority voting, confidence intervals). For the same ideas applied to preferences rather than verifiers, revisit Chapter 38.
