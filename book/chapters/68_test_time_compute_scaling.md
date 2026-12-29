# Chapter 68: Test-Time Compute Scaling - Spending Thinking Tokens Wisely

## ELI5 (the one-minute version)

Imagine a student taking a hard exam with a fixed amount of scrap paper, and the rule that you may spend that paper however you like. One student writes ten completely independent attempts at the first question, then asks a strict teacher's assistant, "which of these looks best?" Another writes one attempt, reads it back, and fixes it, over and over. A third writes the solution one line at a time and shows each line to the assistant, who says "this line looks promising, this one looks like a dead end", so the student only continues the promising lines.

All three are *spending thinking*. Nobody changed the student's brain; they just decided how to use the paper. And there is a cleverer move still: an easy question needs a quick re-read, a nasty one needs many fresh starts, so a good student looks at the question first and decides how to spend the paper. A fourth student, instead of changing the strategy, uses a simple rule: "you are not allowed to hand in the exam until you have thought for at least this long - and when time runs out, you must write down your best answer immediately." When this student wants to stop too early, a note slides across the desk that says "Wait...", and surprisingly often the student then spots a mistake.

**What problem did the authors have?** Language models can be made better by training them more (more parameters, more data), which is expensive and done once. The first paper asks how much a *fixed* model can improve when you give it extra computation per question and spend it well; the second asks for the simplest possible way to get that improvement.

## Where the analogy breaks

The student picture gets the main point right: capability is not only stored in the brain, it also depends on how long and how cleverly you think. What it hides is that the "teaching assistant" is itself a learned model that makes mistakes, and the harder you optimise against its opinion the more you reward answers that fool it (Chapter 27's winner's curse). It also hides that spending more thinking only helps if the model *can* get the question right some of the time: a student who has never seen calculus does not become good at calculus by writing a thousand attempts. Finally, a real student cannot copy a wrong line a hundred times by accident, but a model forced to continue thinking can fall into repetitive loops, which the s1 paper reports [1].

## What you need first

- **Order statistics and the winner's curse** (Chapter 27): the best of $N$ noisy scores grows only like $\sqrt{2\ln N}$, and picking the winner of a noisy judge overestimates it.
- **Probability of "at least one" and the binomial** (Chapters 3 and 5): pass@$k$ and majority-vote accuracy are binomial calculations.
- **pass@k and its unbiased estimator** (Chapter 41): how to measure "at least one of $k$ samples is right" from $n\ge k$ samples.
- **Reward models and Bradley-Terry** (Chapter 37) and **verifiable rewards, outcome vs process rewards** (Chapter 39): what a verifier is and what a process reward model (PRM) scores.
- **Reasoning models trained with RL** (Chapters 50 and 51): the long chains of thought that budget forcing controls come from that kind of training (although s1 uses plain supervised fine-tuning).

## The backstory

For a few years the recipe for better models was "train bigger, on more data" (scaling laws, Chapter 45). But a trained model is then used millions of times, and each use spends a fixed few hundred tokens of computation, whatever the difficulty of the question. Chapter 27 already described the cheap trick of spending more at answer time: sample $N$ candidates and pick one. Snell, Lee, Xu and Kumar (arXiv 2408.03314, submitted 6 August 2024 [2]) point out that the literature on this was contradictory. Some work showed that extra inference computation helped, other work found little benefit on hard reasoning problems. Their answer: it depends on the *prompt*, so study the strategies systematically, on one benchmark (MATH, high-school competition problems) with one model family (PaLM 2-S*, fine-tuned for the tasks needed), and see whether choosing the strategy per prompt helps. It does, and they add a striking FLOPs-matched comparison against a model about 14 times larger [2].

Months later, OpenAI's o1 showed that more thinking tokens could improve a model steadily, but did not publicly share its methodology [1]. Muennighoff and colleagues (arXiv 2501.19393, submitted 31 January 2025, version 3 on 1 March 2025 [1]) ask for the simplest open recipe that reproduces the effect: fine-tune on only 1,000 carefully chosen reasoning traces (the s1K dataset), then control the length of thinking at decoding time with a trivial rule they call **budget forcing**. Together the two papers cover the two ways of scaling at test time that this chapter is organised around: **parallel** (many independent samples, then select) and **sequential** (a longer chain of thought, or revisions that build on earlier attempts), with **search** as a mix of the two.

## The core idea in plain words

A model is a probability distribution over answers. Test-time computation lets you *reshape* that distribution for a specific prompt, using one of two knobs (Snell et al.'s "proposer and verifier" view):

```
knob 1 (change the proposer):  condition the model on extra tokens
        e.g. its own previous attempts (revision), or a longer chain of thought
knob 2 (use a verifier):       sample many candidates, then select with a scorer
        e.g. majority vote, outcome verifier (ORM), per-step scorer (PRM) + search
```

Then three observations organise everything below:

```
easy prompt : the model is usually right -> a little refinement; over-optimising the verifier hurts
medium      : some samples right, some wrong -> search against a verifier shines
very hard   : almost never right -> sampling more barely helps; a bigger model helps instead
```

The "compute-optimal" strategy of Snell et al. is simply: **estimate how hard the prompt is, then use the strategy that wins for that difficulty and that budget.**

## The architecture, as two diagrams

The first diagram is the taxonomy of Snell et al.: one prompt and a budget go in, a router picks among parallel sampling with a verifier, sequential revision, and tree search against a process reward model. The second is the s1 decoding loop. Click any block for its meaning, a formula and a number example.

{{diagram:68_test_time_strategies|Test-time strategies as a flow: estimate difficulty, route to parallel sampling plus verifier, sequential revision, or tree search with a PRM, and return one answer.}}

### Walking through the taxonomy, block by block

1. **Prompt and budget.** The input is a question $q$ and a budget of $N$ generations, where one generation is one complete sampled answer. The paper uses budgets from 4 to 256 [2]. Everything else is about how to turn $N$ into accuracy.
2. **Estimate difficulty.** The paper defines difficulty relative to the model: sample 2048 answers per question, measure the pass@1 rate, and cut the questions into five quantile bins. At deployment there is no answer key, so they replace correctness by the verifier's average score on those same samples ("model-predicted difficulty"). Both versions gave similar curves, but the paper does not charge for the 2048 samples [2].
3. **Compute-optimal policy.** A table: for each difficulty bin and budget, the best-performing setting found on validation data. The router then picks the lane below (or a mix, such as a split between parallel and sequential). The paper cross-validates with two folds to avoid choosing and judging on the same questions.
4. **Parallel sampling.** Draw $N$ independent answers. Different samples can try different approaches, so this is a "global" search, and it parallelises perfectly over hardware.
5. **Verifier or vote.** Choose one answer from the $N$. Majority vote needs no model. A verifier scores each answer; the paper uses "best-of-$N$ weighted", summing the scores of all answers that share a final result, and it uses the PRM's score at the *last* step as the answer's score [2].
6. **Revision model.** A model fine-tuned to read its previous wrong answers and write a better one; it is applied repeatedly and sees only the most recent four attempts [2]. This lane is serial but local: it edits a nearly-right answer instead of starting over.
7. **Pick from chain.** Revision can break a correct answer (about 38% of correct answers got flipped to wrong in the naive setting the paper reports [2]), so the final answer is selected with a verifier or a majority vote over all answers in the chain.
8. **Tree search.** Build the answer step by step. Beam search keeps the best-scoring partial solutions; lookahead search also rolls each candidate $k$ steps ahead to score it more accurately, at a cost of $N(k+1)$ generations.
9. **PRM step scores.** A learned scorer for partial solutions, trained without human labels by Monte Carlo rollouts (details below). It lets the search throw away bad prefixes early.
10. **Final answer.** One answer, with total cost counted in generations (and, for the pretraining comparison, in FLOPs).

**How the pieces fit together.** One question arrives with a budget of, say, $N=16$ generations. The router looks at the difficulty bin. If the question is easy, most of the budget goes to a chain of revisions with a verifier picking the best; if it is medium or hard, more goes to many independent starts and to search guided by the PRM. Whatever the lane, a selector at the end turns many candidates into one answer, and the selector is also the place where noise in the verifier can hurt, which is the subject of the next sections.

{{diagram:68_budget_forcing|The s1 budget-forcing loop: count thinking tokens, cut off at a maximum by forcing the end-of-thinking delimiter, and refuse an early stop by appending Wait.}}

### Walking through the budget-forcing loop, block by block

1. **The model.** s1-32B is Qwen2.5-32B-Instruct [3] fine-tuned on s1K: 1,000 questions with reasoning traces, 5 epochs, batch size 16, 315 gradient steps, 26 minutes on 16 H100 GPUs, as the paper reports [1]. That is $16\times26/60\approx6.9$ GPU-hours (our arithmetic).
2. **Question.** For example an AIME24 problem (30 problems, answers are integers from 000 to 999).
3. **Think (stage 1).** The model writes its reasoning between special delimiters. It decides by itself when to emit the end-of-thinking delimiter.
4. **Count tokens.** The decoder simply counts how many thinking tokens $t$ were written. This integer is the only state needed.
5. **Maximum check.** If $t$ has reached the chosen ceiling $a_{\max}$, thinking is cut, whatever the model wanted.
6. **Force the end.** The decoder appends the end-of-thinking delimiter and optionally "Final Answer:" so the model writes its current best answer.
7. **Minimum check.** If the model tries to stop while $t$ is below the floor $a_{\min}$, the delimiter is suppressed.
8. **Append "Wait".** Instead of the delimiter, the decoder appends "Wait" and lets the model continue; the dashed arrow returns to thinking.
9. **Answer (stage 2).** After a natural or forced end of thinking, the model writes its answer.

**How the pieces fit together.** The model thinks. Every time it tries to stop, the decoder asks one question: have I already allowed enough thinking? If not, "Wait" is written and the model keeps going; if a hard ceiling is hit, the decoder ends the thinking for it. The two rules together give a dial on thinking length with no extra training.

## The math, simplified

### 1. pass@k and best-of-N with a perfect verifier

Suppose each sample from the model is correct independently with probability $p$ for a given question. Best-of-$N$ with a perfect verifier succeeds if at least one of the $N$ samples is correct:

$$\Pr[\text{success}]=1-(1-p)^N$$

For a stored set of $n$ samples with $c$ correct, the unbiased estimator of pass@$k$ (introduced in [4]) is (Chapter 41)

$$\text{pass@}k=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}$$

**Reading it like a sentence:**
- $(1-p)^N$ - the chance that *all* $N$ independent samples are wrong. Independence is what lets you multiply.
- $1-(\cdot)$ - "at least one right" is the opposite of "all wrong".
- If you drop independence (for example by sampling at temperature near 0, so all samples are the same), the formula collapses to $p$ and extra samples are wasted.
- The binomial-ratio version corrects the naive plug-in when you reuse a finite pool of $n$ samples (sampling without replacement).

**In numbers.** With $p=0.2$: $N=4$ gives $1-0.8^4=0.5904$, $N=16$ gives $1-0.8^{16}=0.9719$. So a model that is right one time in five becomes right 97 times in 100 *if* you can recognise the right sample. For a hard question with $p=0.05$, reaching a 90% success needs $N\ge\ln0.1/\ln0.95=44.9$, so 45 samples ($1-0.95^{45}=0.9006$). With the pool estimator, $n=20$, $c=5$ gives pass@1 $=0.25$, pass@5 $=0.8063$, pass@10 $=0.9837$ (the script prints these). The word "if" is the whole chapter: the verifier must pick the right one.

### 2. Majority vote

With a vote there is no verifier. Return the most frequent final answer among $N$ samples. For a question with two possible answers (right with probability $p$, wrong otherwise) and odd $N$:

$$\Pr[\text{vote correct}]=\sum_{j=\lceil N/2\rceil}^{N}\binom{N}{j}p^{j}(1-p)^{N-j}$$

**Reading it like a sentence:**
- $\binom{N}{j}p^j(1-p)^{N-j}$ - exactly $j$ of the $N$ samples are right.
- Sum over $j>N/2$ - the right answer holds a majority.
- If $p>1/2$ more samples push this toward 1; if $p<1/2$ they push it toward 0. Voting amplifies whichever answer is already more popular.

**In numbers.** With $p=0.7$ and $N=5$: $\binom53.7^3.3^2+\binom54.7^4.3+.7^5=0.3087+0.3602+0.1681=0.8369$. With $N=15$ it is $0.95$ and with $N=51$ it is $0.9986$. With $p=0.4$ the same vote gets *worse*: $0.3174$ at $N=5$, $0.0735$ at $N=51$.

Real questions have many wrong answers, not one. The vote only needs the correct answer to be the single most frequent one (a plurality). If the correct answer has probability $0.3$ and the other $0.7$ is spread evenly over 20 wrong values (0.035 each), a plurality vote of $N=16$ is right $86.7\%$ of the time (simulation in the script), even though a single sample is right only 30%. If instead one popular wrong answer takes most of the rest, the vote fails: with 0.3 correct against a single wrong answer at 0.7, the vote gets *worse* as $N$ grows. That is why Chapter 27 called voting "safer": no learned scorer to fool, but it can still lock in a consistent mistake.

### 3. A noisy verifier, and the winner's curse

Real verifiers are imperfect. Model the verifier's score for a candidate as the true quality plus noise, as in Chapter 27: $r=q+\varepsilon$. Let $q\sim N(0,1)$ and $\varepsilon\sim N(0,s^2)$ independent. Best-of-$N$ returns the candidate with the largest $r$. How good is that candidate really?

**Derive it step by step.**

1. $r=q+\varepsilon$ is a sum of independent Normals, so $r\sim N(0,1+s^2)$ and $\operatorname{Cov}(q,r)=\operatorname{Var}(q)=1$.
2. For two jointly Normal variables with zero means, $\mathbb E[q\mid r]=\dfrac{\operatorname{Cov}(q,r)}{\operatorname{Var}(r)}\,r$. Here that is $\mathbb E[q\mid r]=\dfrac{r}{1+s^2}$. (This is the regression-to-the-mean slope of Chapter 7: the score is a stretched version of the truth, so the truth is the score shrunk back.)
3. The winner is selected *by its score*, so condition on $r_{(N)}=\max_i r_i$. Because the shrink factor depends only on $r$, the expected true quality of the winner is the shrink factor times the expected winning score:
$$\mathbb E\big[q_{\text{winner}}\big]=\frac{\mathbb E[r_{(N)}]}{1+s^2}$$
4. Each $r_i$ is marginally $N(0,1+s^2)$, so $\mathbb E[r_{(N)}]=\sqrt{1+s^2}\;\mu_N$, where $\mu_N$ is the expected maximum of $N$ standard Normals (about $\sqrt{2\ln N}$ for large $N$, Chapter 27).
5. Combine:
$$\mathbb E\big[q_{\text{winner}}\big]=\frac{\mu_N}{\sqrt{1+s^2}}$$

**Reading it like a sentence:**
- $\mu_N$ - how good the best of $N$ truly is if the verifier were perfect ($s=0$).
- $1/\sqrt{1+s^2}$ - the price of verifier noise: a factor below 1 that does not depend on $N$.
- The winner's *score* is $\sqrt{1+s^2}\,\mu_N$, so the *gap* between what the verifier says and what is true is $\mu_N\big(\sqrt{1+s^2}-1/\sqrt{1+s^2}\big)=\mu_N\,s^2/\sqrt{1+s^2}$, which grows with $N$. That growing gap is the winner's curse.

**In numbers.** Take $s=1$, so the shrink factor is $1/2$ and $1/\sqrt2=0.707$. For $N=64$ the expected maximum of 64 standard Normals is $\mu_{64}=2.34$ (numerical integration; the $\sqrt{2\ln N}$ shortcut gives 2.88, an overestimate at this $N$). Then the winner's expected *score* is $\sqrt2\times2.34=3.31$, but its expected *true* quality is $2.34/\sqrt2=1.66$. The script's simulation gives $3.32$ and $1.65$. The verifier is bragging by a factor of two. Going from $N=16$ to $N=256$ lifts the true quality only from $1.25$ to $2.00$ (simulated), the slow $\sqrt{\ln N}$ growth of Chapter 27, now shrunk by noise.

Accuracy version (the script, $p=0.2$, verifier score $=\mathbb 1[\text{correct}]+\text{noise}$): with noise standard deviation $\sigma=0.5$ best-of-$N$ accuracy is $0.516,0.846,0.967,0.991$ for $N=4,16,64,256$; with $\sigma=1$ it is $0.381,0.556,0.700,0.799$; with $\sigma=2$ it is $0.290,0.368,0.437,0.503$; and a perfect verifier gives $0.590,0.972,1.0,1.0$. More noise means a lower curve and slower returns, but with Gaussian noise the curve keeps rising.

If the verifier has a *blind spot*, so that a small share of wrong answers are wildly over-scored, the curve can even fall. In the script's example 1% of wrong answers get a score bonus of 4: accuracy is $0.503, 0.747, 0.574, 0.127$ at $N=4,16,64,256$. Searching harder finds the blind spot. This is Goodhart's law (Chapter 27), and the paper sees it in practice: beam search against the PRM degraded on easy questions as the budget grew, and over-optimised search produced degenerate solutions such as repetitive low-information final steps or overly short ones [2].

**Try to reconstruct it yourself.** (a) Why is the winner's true quality *smaller* than the winner's score even though the verifier is unbiased on average? (b) Which single quantity in the final formula depends on $N$, and which on the verifier? (c) If the verifier noise were twice as large ($s=2$ instead of 1), by what factor would the winner's true quality drop?

<details><summary>Show solution</summary>

(a) Because you select on the score: the largest $r$ is more likely to contain a large positive error $\varepsilon$, so conditioning on it being large means the truth is shrunk back by $1/(1+s^2)$. (b) $\mu_N$ depends on $N$; the factor $1/\sqrt{1+s^2}$ depends on the verifier. (c) From $1/\sqrt2=0.707$ to $1/\sqrt5=0.447$, so the true quality drops by a factor $0.447/0.707=0.632$ (about 37% lower), at the same $N$.

</details>

### 4. Outcome vs process reward models

An **outcome reward model (ORM)** scores a complete answer. A **process reward model (PRM)** scores each intermediate step. Snell et al. train their PRM without human labels, following Wang et al. [5]: from every step of a sampled solution they run $K=16$ Monte Carlo rollouts with the same base model and label the step with the fraction that reach the correct final answer, i.e. a soft estimate of reward-to-go. The PRM is then trained with binary cross-entropy against that soft target (written in the paper's Appendix D as $-(y\log\hat y+(1-y)\log(1-\hat y))$):

$$y(s_{1:t})=\frac1K\sum_{k=1}^{K}\mathbb 1\big[\text{rollout}_k\text{ from }s_{1:t}\text{ ends correct}\big],\qquad \mathcal L=-\big(y\log\hat v+(1-y)\log(1-\hat v)\big)$$

**Reading it like a sentence:**
- $y$ - "from this partial solution, how often does the model finish correctly?" A step on the right track has $y$ near 1; a step that already made an error has $y$ near the model's chance of recovering, often near 0.
- $\hat v$ - the PRM's prediction of $y$ from the text alone, without running rollouts.
- The loss is the usual cross-entropy, but with a soft target in $[0,1]$ instead of a 0/1 label (so the PRM learns probabilities).
- Without the rollouts you would need humans to label each step (the PRM800k dataset of [6]); the paper found that dataset easy to exploit with best-of-$N$ for their model, possibly because of distribution shift from GPT-4 samples to PaLM 2 samples [2].

**In numbers.** From some prefix, 12 of 16 rollouts end correct, so $y=12/16=0.75$. If the PRM predicts $\hat v=0.6$, the loss is $-(0.75\ln0.6+0.25\ln0.4)=0.75(0.5108)+0.25(0.9163)=0.6122$. If it predicted exactly $0.75$ the loss would be $0.5623$, the minimum (the entropy of the soft label). So training pushes the PRM toward the rollout success rate.

**Aggregating scores.** Two choices turn step scores into a final answer. *Step-wise:* the paper uses the PRM's prediction at the *last* step as the answer's score (rather than the product or minimum over steps, which they found worse in their setting; they suspect the soft labels change which aggregator is best [2]). *Across answers:* "best-of-$N$ weighted" sums the scores of all answers with the same final result:

$$\hat a=\arg\max_{a}\ \sum_{i:\ \text{ans}(y_i)=a}\ s(y_i)$$

**Reading it like a sentence:** each sample votes for its final answer with a weight equal to the verifier's score. It sits between a pure vote (all weights 1) and pure best-of-$N$ (only the top score counts).

**In numbers.** Four samples: answer A scored $0.8$ and $0.7$, answer B scored $0.9$, answer C scored $0.3$. Totals are A $=1.5$, B $=0.9$, C $=0.3$, so the weighted rule returns A. Plain best-of-$N$ would have returned B (highest single score $0.9$). Evidence from several samples agreeing outweighs one confident outlier.

### 5. Beam search and lookahead search against a PRM

Beam search with $N$ beams and beam width $M$ (the paper's description [2]): sample $N$ candidates for the first step; score them with the PRM; keep the best $N/M$; from each survivor sample $M$ proposals for the next step; repeat until the solutions end (at most 40 rounds in the paper), then pick with best-of-$N$ weighted. Lookahead search with $k$ steps scores a candidate step by the PRM's value at the end of a rollout of up to $k$ further steps taken at temperature 0 (beam search is $k=0$). The paper's cost accounting counts samples:

$$\text{cost}_{\text{beam}}=N,\qquad \text{cost}_{\text{lookahead}}=N\,(k+1)$$

**Reading it like a sentence:** a lookahead candidate costs itself plus $k$ extra steps' worth of generations. Lookahead is "better scoring at higher price", and the paper finds that, at equal generation budget, it generally underperforms the other methods (the extra compute is better spent elsewhere, and it exploits the PRM harder).

**In numbers.** $N=16$ with $k=3$ costs $16\times4=64$ generations, the same as best-of-64. By hand, with $N=4$, $M=2$: four first steps scored $0.9,0.7,0.4,0.1$; keep the top $N/M=2$ (scores 0.9 and 0.7); each gets $M=2$ continuations, giving four prefixes again, scored $0.95,0.5,0.8,0.2$; keep the best two (0.95 and 0.8). The two dead ends (0.4 and 0.1 at step one) were abandoned after a single step, which is where the savings over finishing every solution come from.

What the paper finds (its Figure 3 and surrounding text [2]): at small budgets beam search beats best-of-$N$ clearly, but as the budget grows the advantage shrinks and beam search can fall below best-of-$N$; on easy questions beam search degrades with budget (it over-exploits the PRM), on medium-hard questions it keeps beating best-of-$N$, and on the hardest bin nothing helps much. The script reproduces the *shape* of this story in a toy (4-step solutions, each step valid with probability $\pi=0.55$, noisy PRM): at budgets 4, 16, 64, 256 best-of-$N$ scores $0.26, 0.49, 0.75, 0.90$ and beam search $0.61, 0.94, 0.99, 1.00$, and if the PRM has a small blind spot, both curves bend down at large $N$. The toy is mine and says nothing about the paper's absolute numbers.

### 6. The compute-optimal strategy

Snell et al. write the target as an optimisation over test-time settings $\theta$ (Equation 1 of [2], simplified: the paper also carries the ground-truth answer in the subscript):

$$\theta^{*}_{q}(N)=\operatorname*{arg\,max}_{\theta}\ \mathbb E_{y\sim \mathrm{Target}(\theta,N,q)}\Big[\mathbb 1\big[y=y^{*}(q)\big]\Big]$$

**Reading it like a sentence:**
- $\theta$ - every dial you can turn: strategy, beam width, lookahead steps, how many answers go to revision chains vs parallel.
- $\mathrm{Target}(\theta,N,q)$ - the distribution over answers the system produces when prompt $q$ is processed with settings $\theta$ and budget $N$.
- $\mathbb E[\mathbb 1[\cdot]]$ - the probability of the right answer.
- Remove "for this $q$" and you are back to one global setting, which the paper beats by up to 4x in compute [2].

Because the answer key is unknown, the paper uses difficulty bins as a stand-in: $\theta$ is chosen per bin, and the bin is a function of the model's pass@1 (or the verifier's average score).

**In numbers (my toy, in the script).** 4000 synthetic questions with true pass@1 drawn from $\text{Beta}(0.6,1.0)$, binned into five quantiles using $p$ estimated from 2048 samples. Budget $N=16$, two strategies: plurality vote and best-of-16 with a noisy verifier ($\sigma=1$):

| bin (0 easiest) | mean pass@1 | single sample | majority | best-of-16 with verifier |
|---|---|---|---|---|
| 0 | 0.026 | 0.035 | 0.022 | **0.107** |
| 1 | 0.138 | 0.148 | 0.312 | **0.429** |
| 2 | 0.314 | 0.323 | **0.843** | 0.728 |
| 3 | 0.546 | 0.539 | **0.993** | 0.894 |
| 4 | 0.836 | 0.843 | **1.000** | 0.966 |

The best strategy differs by bin: the verifier wins on the hardest bins (the right answer is rare, voting cannot find it), the vote wins when the right answer is common (a noisy verifier only adds risk). Best single fixed strategy: majority, $0.634$ overall; best per bin: $0.675$ (slightly optimistic, because it is chosen on the same data; the paper cross-validates). Using verifier-predicted instead of oracle bins puts 91% of questions in the same bin. The paper reports that its compute-optimal allocation nearly outperformed (for PRM search) or outperformed (for revisions) the best-of-$N$ baseline with up to 4x less test-time compute, for example 16 versus 64 generations in the PRM search setting and 64 versus 256 for revisions [2], which means a 75% saving.

### 7. Sequential vs parallel, and the revision model

The revision model is fine-tuned on trajectories made of several incorrect answers followed by a correct one, with the incorrect answer chosen by character-level edit distance to be similar to the correct one [2]. At test time it produces a chain of revisions. The paper finds that for a fixed budget there is a best *ratio* of sequential to parallel compute: easy questions are best served by all-sequential, harder questions by a balance (for example $\sqrt N$ chains of $\sqrt N$ revisions, one of the settings they consider [2]). For $N=64$ that is $8$ chains of $8$ revisions.

**Reading it like a sentence:** parallel sampling is exploration (different approaches), sequential revision is exploitation (polish one approach). If the first attempt is nearly right, polish; if the approach is wrong, polishing cannot rescue it and a fresh start is needed.

### 8. Exchanging pretraining compute for test-time compute

Pretraining costs $X=6ND_{\text{pretrain}}$ FLOPs and inference costs $Y=2ND_{\text{inference}}$ (the paper's approximations [2]; $N$ here is the parameter count). If you scale parameters by a factor $M$, both $X$ and $Y$ scale by $M$. To match with the smaller model you may multiply its inference compute by a factor $k$ (the name is ours; the paper gives the expression without naming it):

$$X+kY=M(X+Y)\ \Longrightarrow\ k=M+3\,\frac{D_{\text{pretrain}}}{D_{\text{inference}}}\,(M-1)$$

**Derive it step by step.**

1. Match total FLOPs: $X+kY=MX+MY$.
2. Move terms: $kY=MY+(M-1)X$.
3. Divide by $Y$: $k=M+(M-1)X/Y$.
4. Substitute $X/Y=\dfrac{6ND_{\text{pre}}}{2ND_{\text{inf}}}=3\dfrac{D_{\text{pre}}}{D_{\text{inf}}}$. The result follows.

**Reading it like a sentence:**
- $M$ - the size ratio of the big model (the paper compares against about 14 times more parameters [2]).
- $D_{\text{pre}}/D_{\text{inf}}=1/R$ - how many training tokens exist per token you will ever generate in deployment. If you serve a lot ($R$ large), the big model's extra *inference* cost is big and the small model cannot spend much.
- The paper uses $R=0.16,\ 0.79,\ 22$ [2].

**In numbers.** With $M=14$: $R=0.16$ gives $k=14+3\times13/0.16=257.75$; $R=0.79$ gives $63.37$; $R=22$ gives $15.77$ (the script also checks $X+kY=M(X+Y)$ numerically). In words: if you will generate few tokens compared with the pretraining set ($R=0.16$), the small model may spend 258 times its single-pass inference cost and still match the 14x larger model's total FLOPs, which is a lot of room for search and revisions; in a high-traffic deployment ($R=22$) it may spend only about 16 times. The paper's finding: on easy and medium questions, or at low $R$, extra test-time compute with the small model can beat the 14x larger model; on the hardest questions, or at high $R$, pretraining is more effective [2].

### 9. s1: budget forcing and the three metrics

Budget forcing is an algorithm, not a formula: enforce a maximum by appending the end-of-thinking delimiter (and optionally "Final Answer:"); enforce a minimum by suppressing the delimiter and appending "Wait". Muennighoff et al. [1] then define three metrics over a set of runs $\mathcal A$ with different amounts of test-time compute (measured in thinking tokens), where $f(a)$ is accuracy at compute $a$ (a piecewise-linear function through the measured points):

$$\begin{aligned}
\text{Control}&=\frac{1}{|\mathcal A|}\sum_{a\in\mathcal A}\mathbb I\big(a_{\min}\le a\le a_{\max}\big)\\[4pt]
\text{Scaling}&=\frac{1}{\binom{|\mathcal A|}{2}}\sum_{\substack{a,b\in\mathcal A\\ b>a}}\frac{f(b)-f(a)}{b-a}\\[4pt]
\text{Performance}&=\max_{a\in\mathcal A}f(a)
\end{aligned}$$

**Reading it like a sentence:**
- Control - the fraction of runs whose compute stayed inside the allowed window: can I trust the dial? Budget forcing gets 100% by construction.
- Scaling - the average slope between every pair of measured points: accuracy gained per extra thinking token. Must be positive for the method to be useful.
- Performance - the best accuracy reached anywhere.
- Methods that rely on *asking* the model to think a given length (they call this token-, step- or class-conditional control) score lower on Control because the model cannot count tokens reliably.

**In numbers.** Three hypothetical runs: $(2000\text{ tokens},40\%)$, $(4000,48\%)$, $(8000,56\%)$. The three pairwise slopes, in percentage points per token, are $\tfrac{8}{2000}=0.004$, $\tfrac{16}{6000}=0.00267$ and $\tfrac{8}{4000}=0.002$; their mean is $0.002889$, i.e. $2.89$ percentage points per 1000 extra thinking tokens, and Performance is $56\%$. The paper's real numbers (AIME24, 30 problems): without budget forcing $50.0\%$, with "Wait" appended 4 times $56.7\%$ (its Table 5); in the main plot the rightmost point is $f(7320)=57\%$. Its Table 3 ablation lists, on AIME24, budget forcing at Control $100\%$, Scaling $15$, Performance $56.7$, versus token-conditional control at $40\%$, $-24$, $40.0$ and rejection sampling at $100\%$, $-35$, $40.0$ [1].

**Rejection sampling gives inverse scaling.** One baseline samples until the answer fits a length cap. The paper finds that a *looser* cap gives *lower* accuracy, and explains it with a correlation: short generations tend to be those where the model was on the right track from the start, long ones tend to be those where it made mistakes and backtracked [1]. The script's toy (wrong answers lognormally longer, accuracy 50% overall) shows exactly this: accuracy among accepted samples is $0.86$ for a cap of 3500 tokens, $0.75$ for 5000, $0.61$ for 8000, $0.51$ for 16000 (the last is almost the unconditional 50%).

**A statistics warning of our own.** The 30 AIME problems are few. With $p\approx0.5$ the standard error of a single accuracy is $\sqrt{0.25/30}=9.1$ percentage points, and the Wilson 95% interval for 15 of 30 correct is $(0.33,0.67)$, versus $(0.39,0.73)$ for 17 of 30 (the 50.0 vs 56.7 comparison is two extra problems). Chapter 41's paired tests are the right tool before reading a trend into such a gap. The *monotone trend across several settings* in the paper is more convincing than any one difference, and the paper itself reports that the gains flatten after about six forced "Wait"s and that long forcing can cause repetitive loops [1].

## A tiny worked example by hand

A question has three plausible answers: right answer A with probability $0.4$, wrong answers B and C with $0.3$ each. We sample $N=3$ answers.

- **Single sample:** correct with probability $0.4$.
- **Pass@3 with a perfect verifier:** $1-0.6^3=0.784$.
- **Plurality vote** (ties broken uniformly): enumerating the 27 outcomes gives $P(A\text{ wins})=0.424$, barely better than one sample, because with only 3 votes ties and flukes dominate.
- **Best-of-3 with a noisy verifier:** somewhere between $0.4$ and $0.784$, depending on the noise.
- **Weighted selection:** four samples, A scored $0.8$ and $0.7$, B $0.9$, C $0.3$: totals $1.5,0.9,0.3$, so A is returned, and A is right.

## What actually changed vs. before

| | Plain sampling (one answer) | Test-time compute (these papers) |
|---|---|---|
| Compute per question | fixed, small | chosen per question and budget |
| Selecting among candidates | none | vote, ORM, PRM-guided search |
| Using a candidate's mistakes | none | revision model reads previous attempts |
| Strategy | one for all | compute-optimal per difficulty bin |
| Model size vs compute | bigger model is the only lever | smaller model plus more inference can match a 14x bigger one on easy and medium questions (reported, FLOPs-matched) |
| Open recipe for thinking longer | not described (o1) | s1: SFT on 1,000 traces plus budget forcing |

Reported results (from the papers, not reproduced here): Snell et al. report that compute-optimal allocation improves test-time efficiency by more than 4x compared with a best-of-$N$ baseline, and that on problems where the smaller model has non-trivial success it can outperform a 14x larger model in a FLOPs-matched comparison [2]. Muennighoff et al. report that s1-32B exceeds o1-preview on MATH and AIME24 by up to 27%, and that budget forcing raises AIME24 from 50% to 57% (see Table 5 for the exact rows) [1].

**Real-world cost/benefit (our arithmetic).** Best-of-64 costs 64 generations. If the compute-optimal policy matches it with 16, you save 48 of 64, a 75% reduction in generation cost for the same accuracy. At 500 thinking tokens per answer, 64 generations is 32,000 sampled tokens per question; 16 is 8,000. Budget forcing's "Wait" is cheaper still to deploy: it needs only a counter in the decoder; the one-off training bill reported by s1 is about 6.9 GPU-hours.

## Run it yourself

`book/code/ch68_test_time_compute.py` has eight parts and runs in about 4 seconds: (1) pass@k and its estimator; (2) majority vote when $p>1/2$, $p<1/2$, and with many wrong answers; (3) best-of-$N$ with a noisy verifier plus the winner's-curse closed form checked by simulation; (4) a verifier blind spot, where accuracy falls with $N$; (5) a PRM search toy (best-of-$N$, beam, lookahead, with and without a blind spot); (6) difficulty bins and per-bin strategy choice; (7) the FLOPs exchange rate; (8) a budget-forcing decoder loop with the Control, Scaling and Performance metrics and the rejection-sampling inverse-scaling effect.

```bash
python book/code/ch68_test_time_compute.py
```

All "models" in the script are toys with parameters I chose; they reproduce the logic of the papers, not their benchmark numbers.

## Why it matters / what to remember

- **Compute can be spent after training.** For a fixed model, sampling, revising and searching change what it answers, and the best way to spend a budget depends on the prompt.
- **Best-of-$N$ is only as good as its selector.** With a perfect verifier it is pass@$N$; with a noisy one the winner's true quality is $\mu_N/\sqrt{1+s^2}$ and its score overstates it more and more as $N$ grows.
- **Difficulty is the routing variable.** Easy: refine (and do not over-optimise the verifier). Medium: search against a PRM. Very hard: more test-time compute barely helps, pretraining does.
- **Parallel and sequential are complementary.** Independent samples explore, revisions or longer thinking refine; the best mix depends on difficulty and budget.
- **Budget forcing is just a decoding rule.** Cut at a maximum, append "Wait" below a minimum. It gives perfect control and a positive slope, then flattens and runs into the context window.

## Common misunderstandings

- "More samples always help." Only with a good selector. A verifier with a blind spot, or a vote dominated by one popular wrong answer, gets worse as $N$ grows.
- "Majority vote needs $p>1/2$." For a plurality with many different wrong answers, a correct answer at $p=0.3$ can win easily; with one dominant wrong answer it can lose even at $p=0.4$.
- "Test-time compute replaces pretraining." Not on hard questions or with heavy inference load; the two are not one-for-one exchangeable.
- "s1 shows 1,000 examples are enough for reasoning." The authors hypothesise that the base model already has the ability from pretraining and SFT only activates it; they also note that r1-32B, trained on 800 times more samples, is stronger [1].
- "Budget forcing is free scaling." The paper reports it flattens after about six forced continuations, can cause loops, and is capped by the context window [1].

## Check your understanding

### Exercise 1 - Best-of-N with a perfect verifier

A model solves a question with probability $p=0.1$ per sample. How many samples give at least 95% success with a perfect verifier?

<details><summary>Show solution</summary>

Need $1-0.9^N\ge0.95$, i.e. $0.9^N\le0.05$, $N\ge\ln0.05/\ln0.9=28.4$. So $N=29$ (check: $1-0.9^{29}=0.9529$; $N=28$ gives $0.9477$).

</details>

### Exercise 2 - Weighted selection

Samples: answer X scored $0.6$, $0.5$, $0.5$; answer Y scored $0.95$; answer Z scored $0.2$, $0.2$. Which answer wins under (a) plain best-of-$N$, (b) best-of-$N$ weighted, (c) majority vote?

<details><summary>Show solution</summary>

(a) Y (highest single score $0.95$). (b) Totals X $1.6$, Y $0.95$, Z $0.4$, so X. (c) X has three votes, Z two, Y one, so X.

</details>

### Exercise 3 - Winner's curse numbers

With $q\sim N(0,1)$, noise standard deviation $s=2$, and the best of $N=64$ chosen by score ($\mu_{64}=2.34$), what are the expected winning score and the expected true quality of the winner?

<details><summary>Show solution</summary>

Score $=\sqrt{1+s^2}\,\mu_N=\sqrt5\times2.34=5.23$. True quality $=\mu_N/\sqrt{1+s^2}=2.34/2.236=1.05$. The script's simulation gives $5.23$ and $1.05$. The verifier overstates the winner by a factor of $5$.

</details>

### Exercise 4 - PRM target and loss

From a partial solution, 5 of 8 rollouts end correct. (a) What is the soft target $y$? (b) What is the cross-entropy loss if the PRM predicts $0.5$?

<details><summary>Show solution</summary>

(a) $y=5/8=0.625$. (b) $-(0.625\ln0.5+0.375\ln0.5)=-\ln0.5=0.6931$ (any $y$ gives $\ln2$ when the prediction is $0.5$). The minimum, at $\hat v=0.625$, is $-(0.625\ln0.625+0.375\ln0.375)=0.6616$.

</details>

### Exercise 5 - FLOPs exchange

You are deciding between a model with $M=10$ times more parameters and the small model with extra inference. Deployment is $R=D_{\text{inf}}/D_{\text{pre}}=0.5$. By what factor can the small model scale its inference compute and break even on total FLOPs?

<details><summary>Show solution</summary>

$k=M+3(M-1)/R=10+3\times9/0.5=10+54=64$. Check: $X+64Y=10(X+Y)$ requires $54Y=9X$, i.e. $X/Y=6$; with $R=0.5$, $X/Y=3/R=6$. Consistent.

</details>

### Exercise 6 - Budget forcing metrics

A method is run at 4 compute settings with accuracies $30\%,36\%,42\%,42\%$ at $1000,2000,3000,4000$ thinking tokens. Compute the Scaling metric and the Performance.

<details><summary>Show solution</summary>

Six pairs: $(1,2)$: $6/1000$; $(1,3)$: $12/2000=6/1000$; $(1,4)$: $12/3000=4/1000$; $(2,3)$: $6/1000$; $(2,4)$: $6/2000=3/1000$; $(3,4)$: $0$. Sum $=25/1000$ percentage points per token, mean $=25/6000=4.17\times10^{-3}$, i.e. $4.17$ percentage points per 1000 tokens. Performance $=42\%$. The flat last segment shows the flattening the paper describes.

</details>

## Source papers

- arXiv 2408.03314, *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*, Charlie Snell, Jaehoon Lee, Kelvin Xu, Aviral Kumar. Submitted 6 August 2024; I read version v1.
- arXiv 2501.19393, *s1: Simple test-time scaling*, Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candes, Tatsunori Hashimoto. Submitted 31 January 2025; I read version v3 (1 March 2025).

Read in this order: Snell et al. Sections 1-3 (the proposer/verifier view and Equation 1), then Section 5 (PRM search) and Section 6 (revisions), then Section 7 (the FLOPs exchange); then s1 Section 3 (budget forcing and the three metrics) and Section 5.2 (ablations). Not independently verified: all benchmark numbers quoted from either paper (reported by the authors, not reproduced); the exact definition of which questions go in which bin beyond the paper's text; everything computed in the script is a toy of mine.

## What's next

Chapter 27 gave the statistics of best-of-$N$; this chapter turned it into a design problem with verifiers, search and budgets. Next, Chapter 51 shows how R1 *trains* long chains of thought with reinforcement learning, and Chapter 41 gives the evaluation statistics (confidence intervals, paired tests) you need before believing a 30-problem benchmark gain.

## References

[1] Muennighoff, N., Yang, Z., Shi, W., Li, X. L., Fei-Fei, L., Hajishirzi, H., Zettlemoyer, L., Liang, P., Candes, E., Hashimoto, T. (2025). s1: Simple test-time scaling. arXiv preprint arXiv:2501.19393 (read: v3, 1 March 2025). <https://arxiv.org/abs/2501.19393>

[2] Snell, C., Lee, J., Xu, K., Kumar, A. (2024). Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters. arXiv preprint arXiv:2408.03314 (read: v1, 6 August 2024). <https://arxiv.org/abs/2408.03314>

[3] Qwen Team (2024). Qwen2.5 Technical Report. arXiv preprint arXiv:2412.15115. <https://arxiv.org/abs/2412.15115>

[4] Chen, M., Tworek, J., Jun, H., Yuan, Q., et al. (2021). Evaluating Large Language Models Trained on Code. arXiv preprint arXiv:2107.03374. <https://arxiv.org/abs/2107.03374>

[5] Wang, P., Li, L., Shao, Z., Xu, R. X., Dai, D., Li, Y., Chen, D., Wu, Y., Sui, Z. (2023). Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations. arXiv preprint arXiv:2312.08935. <https://arxiv.org/abs/2312.08935>

[6] Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., Cobbe, K. (2023). Let's Verify Step by Step. arXiv preprint arXiv:2305.20050. <https://arxiv.org/abs/2305.20050>
