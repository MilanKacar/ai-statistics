# Chapter 59: Research Radar - Recent Algorithms Explained in One Page Each

## ELI5 (the one-minute version)

Think of training a giant language model as running a huge restaurant kitchen. The recipe book (the algorithm) was written years ago and it works, but in a kitchen this big, tiny details start to matter. This chapter reads five recent "kitchen upgrade" papers from 2025, and each one fixes one specific annoyance:

- **Muon** changes how the cooks *adjust* the recipe after every tasting: instead of nudging one favorite ingredient a lot, it nudges all directions evenly.
- **Dr. GRPO** notices the head chef grades long and short dishes unfairly, so cooks learn to ramble on bad dishes.
- **DAPO** is a field manual that fixes four practical kitchen problems when you train a reasoning model by trial and error.
- **GSPO** says: you grade whole dishes, so do the "was this much different from before?" check on whole dishes, not on each pinch of salt.
- **DeepSeek Sparse Attention** gives every cook a tiny "who should I listen to?" assistant, so nobody has to listen to the whole kitchen shouting at once.

Each section below is one page: an ELI5, the backstory, the real formulas read like sentences, and a tiny number example that the script `ch59_research_radar.py` re-checks.

**What problem did the authors have?** The earlier algorithms (AdamW, GRPO, dense attention) work, but at the scale of long reasoning chains and long contexts they show specific, measurable flaws - slow optimization, length bias, instability, quadratic cost - and each paper targets one flaw.

## The backstory

Chapter 50 covers GRPO (group-relative advantages, no value network), Chapter 38 covers DPO/PPO-style preference optimization, Chapter 30 covers policy gradients and PPO clipping, and Chapter 52 covers MLA (compressed KV cache). All five papers below build directly on these. Four of five are about reinforcement learning with verifiable rewards for reasoning models (after the R1-style recipes became public), and the fifth pair (Muon and DSA) are about the two main costs of pretraining and long-context inference: the optimizer and attention.

All five arXiv pages and HTML texts were fetched and read for this chapter. Dates below are the submission dates on the arXiv pages; they are all in 2025. We did not find (and did not look for) 2026 papers that we could fetch and verify, so none is included.

---

## Paper 1 - Muon is Scalable for LLM Training (arXiv 2502.16982)

**ELI5.** Imagine pushing a heavy wardrobe. If you push mostly in one direction the wardrobe just slides that way. Adam gives each weight its own step size; Muon treats a whole weight *matrix* as one object and makes its push "round": every direction the matrix can move in gets a push of the same strength.

**Backstory.** Muon was proposed by Jordan et al. (2024, a blog post cited by the paper) and worked on small language models. The Moonshot AI paper says the open questions were scaling it to billions of parameters, running it in a distributed setting, and using it in both pretraining and fine-tuning. It reports two ingredients for scaling: weight decay and a per-matrix update scale.

**The formulas (paper eq. 1-4).**

$$\begin{aligned}
\mathbf M_t &= \mu\,\mathbf M_{t-1} + \nabla\mathcal L_t(\mathbf W_{t-1}),\\
\mathbf O_t &= \text{Newton-Schulz}(\mathbf M_t)\ \approx\ (\mathbf M_t\mathbf M_t^{\!\top})^{-1/2}\mathbf M_t = \mathbf U\mathbf V^{\!\top},\\
\mathbf W_t &= \mathbf W_{t-1} - \eta_t\,\mathbf O_t .
\end{aligned}$$

**Reading it like a sentence**
- $\mathbf M_t$ is ordinary momentum of the gradient matrix (the paper uses $\mu=0.95$).
- $\mathbf U\mathbf\Sigma\mathbf V^{\top}$ is the SVD of $\mathbf M_t$. The orthogonalized update $\mathbf U\mathbf V^{\top}$ keeps the directions but sets every singular value to 1: "move equally in every direction the gradient points in".
- Computing an SVD each step is expensive, so Newton-Schulz approximates it with matrix multiplications only.
- Remove the orthogonalization and you are back to SGD with momentum, where a few dominant directions take most of each step.

**The Newton-Schulz iteration (eq. 2).**

$$\begin{aligned}
\mathbf X_0 &= \mathbf M_t/\|\mathbf M_t\|_F,\\
\mathbf X_k &= a\mathbf X_{k-1} + b\,(\mathbf X_{k-1}\mathbf X_{k-1}^{\!\top})\mathbf X_{k-1} + c\,(\mathbf X_{k-1}\mathbf X_{k-1}^{\!\top})^2\mathbf X_{k-1},
\end{aligned}$$

with $a=3.4445,\ b=-4.7750,\ c=2.0315$ and $N=5$ steps in the paper.

**Reading it like a sentence**
- Each singular value $x$ of $\mathbf X$ is pushed through the polynomial $f(x)=ax+bx^3+cx^5$ independently (matrix products only mix them via the shared basis). The coefficients are chosen so $f$ pushes small values up quickly toward 1.
- Dividing by the Frobenius norm first puts every singular value at most 1, which the iteration needs in order to behave.
- The paper says $N=10$ gives a more accurate orthogonalization than $N=5$ but not better performance, so it uses 5. Our toy shows why this is only approximate: values land near, not at, 1.

**What the paper adds for scale (eq. 3, 4 and Lemma 1).**

$$\begin{aligned}
\mathbf W_t &= \mathbf W_{t-1} - \eta_t\big(\mathbf O_t + \lambda\mathbf W_{t-1}\big) &&\text{(weight decay)},\\
\mathrm{RMS}(\mathbf U\mathbf V^{\!\top}) &= \sqrt{1/\max(A,B)} &&\text{(Lemma 1, shape }[A,B]),\\
\mathbf W_t &= \mathbf W_{t-1} - \eta_t\big(0.2\cdot\mathbf O_t\sqrt{\max(A,B)} + \lambda\mathbf W_{t-1}\big) &&\text{(match AdamW's update size)}.
\end{aligned}$$

**Reading it like a sentence**
- Line 1: the paper found that without weight decay some weights and layer outputs grew too large over long training, and plain Muon's early advantage faded; adding the usual AdamW decay fixed it.
- Line 2: a full-rank $A\times B$ matrix with all singular values 1 has Frobenius norm$^2$ equal to $\min(A,B)$ spread over $AB$ entries, so entries are smaller for bigger matrices. Muon's step size would therefore depend on matrix shape.
- Line 3: multiply by $\sqrt{\max(A,B)}$ to cancel that, and by 0.2 to match the update RMS the paper says AdamW usually has (0.2 to 0.4). The payoff stated by the authors: Muon can reuse AdamW's learning rate and weight decay.

**Tiny numeric example.** Take $\mathbf M=\mathrm{diag}(4,1)$. Then $\|\mathbf M\|_F=\sqrt{17}$ and the singular values of $\mathbf X_0$ are $(0.9701,\ 0.2425)$, a ratio of 4:1. After one Newton-Schulz step they are $(0.7275,\ 0.7690)$ - nearly equal - and after five steps $(0.7374,\ 0.7429)$. (Exactly orthogonalizing would give $(1,1)$; the iteration lands in a band near 1, not at 1.) Shape check from the script: for a $256\times1024$ matrix $\mathrm{RMS}(\mathbf U\mathbf V^{\top})=0.0312=\sqrt{1/1024}$, and after the $0.2\sqrt{\max}$ rescale it is exactly $0.2000$.

**Reported results (not independently verified).** The paper reports about 2x compute efficiency versus AdamW in scaling-law experiments, equivalently roughly 52% of the training FLOPs for comparable performance, and releases Moonlight (3B/16B-parameter MoE, 5.7T tokens).

---

## Paper 2 - Understanding R1-Zero-Like Training: A Critical Perspective, "Dr. GRPO" (arXiv 2503.20783)

**ELI5.** A teacher grades essays by dividing each score by the essay's length, and also divides by how much the scores in the class varied. Short good essays get a bigger bonus than long good ones, and long bad essays get a smaller penalty than short bad ones. Students learn to ramble when wrong. Dr. GRPO deletes the two divisions.

**Backstory.** R1-Zero-style training showed response length growing during RL, often read as "emerging reflection". The paper argues part of the growth can be an optimization bias in the GRPO objective, and also notes that several open-source PPO implementations normalize the loss by response length, which it says does not match the PPO objective.

**The formulas (GRPO eq. 3 of the paper, then the fix).**

$$\begin{aligned}
\mathcal J_{\text{GRPO}} &= \frac1G\sum_{i=1}^{G}\underbrace{\frac{1}{|\mathbf o_i|}}_{\text{length term}}\sum_{t=1}^{|\mathbf o_i|}\min\!\Big(\rho_{i,t}\hat A_{i,t},\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\Big),\\
\hat A_{i,t} &= \frac{R_i-\mathrm{mean}(\mathbf R)}{\underbrace{\mathrm{std}(\mathbf R)}_{\text{std term}}},\qquad \rho_{i,t}=\frac{\pi_\theta(o_{i,t}\mid \mathbf q,\mathbf o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid \mathbf q,\mathbf o_{i,<t})}.
\end{aligned}$$

Dr. GRPO is obtained by deleting the two marked terms (the paper's Section 3.2), leaving $\tilde A_{i,t}=R_i-\mathrm{mean}(\mathbf R)$ and no $1/|\mathbf o_i|$.

**Reading it like a sentence**
- $\rho_{i,t}$ is the PPO-style probability ratio for token $t$ of response $i$ (new policy over old); $\hat A$ says whether response $i$ beat its group.
- The length term: for a correct response ($\hat A>0$) dividing by $|\mathbf o_i|$ gives shorter responses bigger per-token updates; for a wrong one it penalizes long responses less per token. Net effect per the paper: bias toward brevity when right and toward length when wrong.
- The std term: questions where almost all samples are right or all wrong have a small std, so they get a larger weight. The paper calls this a question-level difficulty bias.
- After the deletion the objective matches PPO with a Monte-Carlo return and an unbiased baseline. In code, the paper replaces the mask-sum divisor by a constant such as the generation budget.

**Tiny numeric example.** One group of 4 responses with rewards $(1,1,0,0)$ and lengths $(10,40,10,40)$. GRPO advantages are $(1,1,-1,-1)$ (population std 0.5), so the per-token coefficients $\hat A_i/|\mathbf o_i|$ are $(0.1,\ 0.025,\ -0.1,\ -0.025)$: the short correct answer gets 4x the per-token push of the long correct answer, and the long wrong answer is penalized 4x less per token than the short wrong one. Dr. GRPO with a constant divisor of 100: all four coefficients are $\pm0.005$. Difficulty bias with a group of 8: one correct sample gets GRPO advantage $2.646$ versus $0.875$ unnormalized; seven correct gets $0.378$ versus $0.125$.

**Reported results (not independently verified).** The paper reports 43.3% on AIME 2024 with a 7B base model using its minimal R1-Zero recipe.

---

## Paper 3 - DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv 2503.14476)

**ELI5.** Four small fixes to a training recipe, like a cookbook that tells you which burners to turn up: let unlikely-but-promising ideas grow a bit more, skip practice questions the model always gets right or always gets wrong (no lesson there), count every word equally rather than every essay equally, and do not punish a good answer just because it was cut off for being too long.

**Backstory.** The authors say key details of o1 and DeepSeek-R1 were not disclosed. Their initial GRPO run on Qwen2.5-32B reached 30 AIME points, well below the 47 reported for R1's RL, and they attribute the gap to entropy collapse, reward noise and instability. They release the algorithm, code (built on verl) and the DAPO-Math-17K dataset.

**The formula (paper eq. 8 / 10-12).**

$$\begin{aligned}
\mathcal J_{\text{DAPO}}(\theta) &= \mathbb E\Bigg[\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}\min\!\Big(r_{i,t}\hat A_{i,t},\ \mathrm{clip}\big(r_{i,t},\,1-\varepsilon_{\text{low}},\,1+\varepsilon_{\text{high}}\big)\hat A_{i,t}\Big)\Bigg],\\
&\text{s.t. } 0<\big|\{o_i : \texttt{is\_equivalent}(a,o_i)\}\big|<G .
\end{aligned}$$

**Reading it like a sentence**
- $\varepsilon_{\text{low}}\neq\varepsilon_{\text{high}}$ is **Clip-Higher**: the paper uses 0.2 and 0.28. A larger upper bound lets low-probability "exploration" tokens rise more; with the usual $\varepsilon=0.2$ a token at probability 0.01 can only reach 0.012 per update while one at 0.9 can reach 1.08 (the ratio bound). The lower bound stays at 0.2 because raising it would push token probabilities to 0 and collapse the sampling space.
- The constraint is **Dynamic Sampling**: keep only prompts with at least one right and at least one wrong sample, since all-right or all-wrong groups have zero advantage and zero gradient.
- The single division by $\sum_i|o_i|$ is the **token-level loss**: every token counts equally, so long responses have more total influence (the opposite of GRPO's per-sample averaging).
- The paper also drops the KL term for long-CoT reasoning, uses a rule-based reward of +1/-1, and adds **Soft Overlong Punishment**: zero penalty up to $L_{\max}-L_{\text{cache}}$, a linear ramp down to $-1$ at $L_{\max}$ (settings: 16,384 expected, 4,096 cache, 20,480 max tokens).

**Tiny numeric example.** Clip-Higher with the paper's numbers: ratio caps $0.01\to0.0120$ and $0.9\to1.08$ at $\varepsilon=0.2$; with $\varepsilon_{\text{high}}=0.28$ the caps become $0.0128$ and $1.152$ (script). Overlong penalty: with $L_{\max}=20480$, $L_{\text{cache}}=4096$, a response of 18,432 tokens gets $\frac{16384-18432}{4096}=-0.5$.

**Reported results (not independently verified).** 50 points on AIME 2024 with Qwen2.5-32B base, compared with 47 for DeepSeek-R1-Zero-Qwen-32B, using 50% of the training steps (paper's abstract and introduction).

---

## Paper 4 - Group Sequence Policy Optimization, GSPO (arXiv 2507.18071)

**ELI5.** The reward arrives once per whole answer, yet GRPO checks "has the model changed too much?" separately for each word, with a noisy yardstick. GSPO checks it once per answer, with one yardstick, which is steadier.

**Backstory.** From the Qwen team. They say GRPO showed severe instability on very large models and attribute it to misapplied importance weights: an importance ratio is meant to be averaged over many samples, but GRPO applies it per token using a single sample, adding high-variance noise that grows with response length. They report GSPO stabilizes MoE RL training without the "Routing Replay" trick GRPO needed, and that it contributed to Qwen3 models.

**The formulas (paper eq. 5-7).**

$$\begin{aligned}
\mathcal J_{\text{GSPO}}(\theta) &= \mathbb E\Bigg[\frac1G\sum_{i=1}^{G}\min\!\Big(s_i(\theta)\hat A_i,\ \mathrm{clip}\big(s_i(\theta),1-\varepsilon,1+\varepsilon\big)\hat A_i\Big)\Bigg],\\
s_i(\theta) &= \Bigg(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)}\Bigg)^{1/|y_i|}
=\exp\!\Bigg(\frac1{|y_i|}\sum_{t=1}^{|y_i|}\log\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x,y_{i,<t})}\Bigg).
\end{aligned}$$

**Reading it like a sentence**
- $\hat A_i$ is the same group-normalized advantage as GRPO, one number per whole response.
- $s_i$ is the **geometric mean** of the per-token ratios, i.e. the full-sequence likelihood ratio taken to the power $1/|y_i|$. The exponent keeps $s_i$ in a stable numeric range and makes different lengths comparable; without it a few tokens could swing the ratio wildly and each length would need its own clip range.
- Clipping now removes whole responses that are too off-policy rather than individual tokens. The paper reports this clips about two orders of magnitude more tokens than GRPO yet trains more efficiently, and it uses very small clip ranges (left 3e-4, right 4e-4) versus GRPO's 0.2 and 0.27 because the ratio is defined differently.
- Gradient view (paper eq. 10 vs 12): GRPO weights each token's log-likelihood gradient by its own ratio, which varies from token to token; GSPO weights all tokens in a response equally by $s_i$.
- The paper also gives a token-level variant, GSPO-token, that is numerically identical when advantages are equal across tokens and allows per-token advantages.

**Tiny numeric example.** Four tokens with ratios $(1.3,\ 0.9,\ 1.1,\ 0.8)$. The full-sequence ratio is $1.3\cdot0.9\cdot1.1\cdot0.8=1.0296$ and $s=1.0296^{1/4}=1.0073$. GRPO-style clipping at $\varepsilon=0.2$ with positive advantage flags the first token alone; GSPO with the right range $4\times10^{-4}$ would flag the entire response since $1.0073>1.0004$. Variance check (toy: each token log-ratio $\sim\mathcal N(0,0.05^2)$): the standard deviation of the raw sequence ratio is 0.161, 0.607, 10.759 at lengths 10, 100, 1000, while the length-normalized $s$ has 0.0157, 0.0050, 0.0016.

**Reported results (not independently verified).** Experiments on a cold-start model fine-tuned from Qwen3-30B-A3B-Base; GSPO shows higher training efficiency than GRPO under the same compute (curves only; we quote no numbers).

---

## Paper 5 - DeepSeek-V3.2 and DeepSeek Sparse Attention, DSA (arXiv 2512.02556)

**ELI5.** In a very long conversation, each word normally looks back at every earlier word, which is like reading the whole book to answer each question. DSA adds a fast "index card" system: a tiny scorer ranks earlier words by how relevant they look, and the real attention only reads the top 2048 of them.

**Backstory.** The paper (submitted 2 Dec 2025, DeepSeek-AI) says V3.2 has the same architecture as V3.2-Exp and, relative to V3.1-Terminus, the only architectural change is DSA, added through continued training; DSA is instantiated on top of MLA (Chapter 52) in its MQA mode. The paper also describes post-training changes to GRPO (an unbiased KL estimate, off-policy sequence masking, keeping MoE routing and sampling masks) which we do not cover here.

**The formulas (paper eq. 1-4).**

$$\begin{aligned}
I_{t,s} &= \sum_{j=1}^{H^I} w^I_{t,j}\cdot\mathrm{ReLU}\big(\mathbf q^I_{t,j}\cdot\mathbf k^I_s\big),\\
\mathbf u_t &= \mathrm{Attn}\Big(\mathbf h_t,\ \{\mathbf c_s \mid I_{t,s}\in\mathrm{Top\text{-}k}(I_{t,:})\}\Big),\\
\mathcal L^I &= \sum_t D_{\mathrm{KL}}\Big(p_{t,:}\ \Big\|\ \mathrm{Softmax}(I_{t,:})\Big)\quad\text{(dense warm-up)},\\
\mathcal L^I &= \sum_t D_{\mathrm{KL}}\Big(p_{t,\mathcal S_t}\ \Big\|\ \mathrm{Softmax}(I_{t,\mathcal S_t})\Big)\quad\text{(sparse stage, }\mathcal S_t=\text{selected set}).
\end{aligned}$$

**Reading it like a sentence**
- $I_{t,s}$: the relevance score of earlier token $s$ for the current token $t$: a few small indexer heads ($H^I$), each computing a ReLU of a dot product between a query and key, mixed by learned weights $w^I_{t,j}$. The paper chose ReLU for throughput and says the indexer can run in FP8.
- $\mathbf u_t$: ordinary attention, but only over the $k$ key-value entries with the highest $I_{t,s}$ (the paper uses $k=2048$). Remove the top-k and you have dense attention; as $k\to L$ they coincide.
- $\mathcal L^I$ (warm-up): $p_{t,:}$ is the main attention distribution summed over heads and L1-normalized. The KL loss trains the indexer to imitate where the real attention looks. Only the indexer is trained in this stage.
- $\mathcal L^I$ (sparse stage): the same imitation, restricted to the selected tokens; the indexer input is detached so it learns only from this loss while the main model learns only from the language-modeling loss.
- Cost: core attention goes from $O(L^2)$ to $O(Lk)$; the indexer is still $O(L^2)$ but much cheaper than MLA per the paper.

**Tiny numeric example.** Indexer with 2 heads, weights $(0.5,1.0)$, head dot products for token $A$: $(2,-1)$ gives $I=0.5\cdot2+1.0\cdot0=1.0$ (ReLU kills $-1$); for token $B$: $(-3,4)$ gives $I=0+4=4.0$, so $B$ ranks higher. Distribution matching: a true attention $p=(0.7,0.2,0.1)$ versus indexer scores $(2,0,-1)$ whose softmax is $(0.844,0.114,0.042)$ has $D_{KL}=0.068$, and the loss is 0 if the indexer scores equal $\log p$. Training budgets quoted in the paper: warm-up 1000 steps of 16 sequences of 128K tokens (2.1B tokens, learning rate $10^{-3}$); sparse stage 15,000 steps of 480 sequences (943.7B tokens, learning rate $7.3\times10^{-6}$).

**Reported results (not independently verified).** The paper says benchmark performance of V3.2-Exp is on par with V3.1-Terminus and reports an "end-to-end speedup in long-context scenarios" without a single headline number we quote here. Plain arithmetic: at position 131,072 a query attends to 2,048 instead of 131,072 entries, a 64x reduction in per-query attended tokens, not a measured speedup.

---

## What actually changed vs. before

| Paper | Before | Change | Evidence level |
|---|---|---|---|
| Muon | AdamW per-element steps | orthogonalized matrix updates + weight decay + RMS rescale | scaling-law curves (paper's report) |
| Dr. GRPO | GRPO with $1/\lvert o\rvert$ and std terms | delete both terms | ablation on 1.5B and others (paper's report) |
| DAPO | naive GRPO, 30 AIME points | 4 techniques, KL removed | 50 AIME points on 32B (paper's report) |
| GSPO | per-token ratio and clip | per-sequence geometric-mean ratio and clip | training curves on a Qwen3-30B-A3B base (paper's report) |
| DSA | dense $O(L^2)$ attention | indexer + top-2048, trained by KL | parity on benchmarks (paper's report) |

Note that Dr. GRPO and DAPO disagree on loss normalization (per-sequence constant versus per-token); both are experimentally motivated in their own settings, so treat this as an open design choice and not a settled answer.

## Run it yourself

`book/code/ch59_research_radar.py` (numpy only, about 1 second). It prints:

1. **Muon.** Singular values after $N=1,2,5,10$ Newton-Schulz steps on a random $6\times4$ matrix (they land in a band around 1, for example $[1.096,1.063,0.717,0.683]$ at $N=5$), Lemma 1 for three shapes, and the rescaled RMS of exactly $0.2000$ each time.
2. **GRPO family.** The coefficient tables for GRPO, Dr. GRPO and DAPO, Clip-Higher bounds, the GSPO ratio $s=1.0073$ for the toy sequence, and the variance of raw versus length-normalized ratios.
3. **DSA.** A 12-token indexer toy: top-$k=3$ differs from dense attention by norm 1.707, $k=6$ by 0.0027, and $k=12$ matches dense attention exactly (0.0000). The warm-up KL at random initialization is 8.8 (the indexer is untrained).

## Why it matters / what to remember

- Optimizers are algorithms with geometry: Muon is "equalize the singular values of the update", with a shape-dependent scale that needs fixing.
- In GRPO-style RL, small normalization choices (divide by length, divide by std, per-token versus per-sequence ratio) change who gets credit, and can bias length.
- Zero-advantage groups waste compute; DAPO's dynamic sampling filters them.
- Importance ratios should match the unit of the reward: whole answers get whole-answer ratios (GSPO).
- Sparse attention needs a learned selector; training it to imitate the dense attention distribution with a KL loss is the key trick in DSA.

## Common misunderstandings

- "Muon is exact SVD-based." It uses a 5-step polynomial approximation, and the resulting singular values are only near 1.
- "Dr. GRPO and DAPO are the same fix." They address different parts: Dr. GRPO removes length and std normalization; DAPO changes clipping, sampling, loss aggregation and reward shaping, and they take different stances on normalization.
- "GSPO's tiny clip range means it barely updates." The range applies to the geometric-mean ratio, which is defined differently from per-token ratios, so ranges are not comparable; the paper reports GSPO clipping many more tokens and still learning faster.
- "DSA just drops old tokens." It chooses tokens per query using a learned relevance score, not recency, so any earlier token can be selected.
- "The reported gains are guaranteed on your model." All results above are the authors' own reports on specific models and have not been reproduced here.

## Check your understanding

**1.** A $128\times512$ matrix is orthogonalized to $\mathbf U\mathbf V^\top$. What is its RMS, and what is the RMS after the paper's rescaling in eq. 4 (ignoring $\lambda$)?

<details><summary>Show solution</summary>

Lemma 1: $\sqrt{1/\max(128,512)}=\sqrt{1/512}=0.0442$. After multiplying by $0.2\sqrt{512}$ the RMS is $0.2$.
</details>

**2.** Rewards $(1,0,0,0)$ for a group of 4. What are the GRPO and Dr. GRPO advantages for the correct sample?

<details><summary>Show solution</summary>

Mean $=0.25$, population std $=\sqrt{0.25\cdot0.75}=0.4330$. GRPO: $(1-0.25)/0.4330=1.732$. Dr. GRPO: $0.75$.
</details>

**3.** Token ratios $(1.1,1.1,0.9,0.9)$: compute the GSPO ratio $s$.

<details><summary>Show solution</summary>

Product $=1.21\cdot0.81=0.9801$. $s=0.9801^{1/4}=0.99499\approx0.995$.
</details>

**4.** A DAPO response has 19,456 tokens with $L_{\max}=20480$, $L_{\text{cache}}=4096$. What is the length penalty?

<details><summary>Show solution</summary>

$L_{\max}-L_{\text{cache}}=16384$. The response lies in $(16384,20480]$, so the penalty is $(16384-19456)/4096=-0.75$.
</details>

**5.** Why must the indexer in DSA be trained with a separate loss and a detached input?

<details><summary>Show solution</summary>

Top-k selection is not differentiable, so the language-modeling loss cannot teach the indexer which tokens to select. The KL loss against the main attention distribution gives it a direct training signal, and detaching its input keeps the indexer's loss from changing the main model, which is trained only on the language-modeling loss (paper, Section 2.1.1).
</details>

## Source papers

All were fetched from arxiv.org (abstract page and HTML full text) and read on the day this chapter was written; arXiv equation numbers refer to those HTML versions.

- arXiv 2502.16982, *Muon is Scalable for LLM Training*, Jingyuan Liu, Jianlin Su and coauthors, Moonshot AI (and UCLA); submitted 24 Feb 2025 (v1).
- arXiv 2503.20783, *Understanding R1-Zero-Like Training: A Critical Perspective*, Zichen Liu and coauthors; submitted 26 Mar 2025 (v1; a v2 exists).
- arXiv 2503.14476, *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, ByteDance Seed, Tsinghua AIR and HKU; submitted 18 Mar 2025, we read v2 (20 May 2025).
- arXiv 2507.18071, *Group Sequence Policy Optimization*, Chujie Zheng and coauthors, Qwen Team, Alibaba Inc.; v1 24 Jul 2025, we read v2 (28 Jul 2025).
- arXiv 2512.02556, *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*, DeepSeek-AI; v1 submitted 2 Dec 2025.

Reading order: Dr. GRPO Section 3, then DAPO Section 3, then GSPO Section 4 (GRPO-family); Muon Section 2 on its own; DSA Section 2.1 last, after Chapter 52. Venue acceptance claims (for example, conference acceptances) were not checked in the papers and are omitted.

## What's next

Chapter 50 is the best companion for the GRPO-family sections, and Chapter 58 (flow matching) shows the same "turn a hard objective into a simple regression" pattern in generative modeling.
