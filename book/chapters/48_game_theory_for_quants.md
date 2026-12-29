# Chapter 48: Game Theory for Quant Interviews and AI

## The idea this chapter builds toward

Everything so far treated randomness as nature's: dice, noisy measurements, a market that does not care what you do. Game theory is the mathematics of the opposite case, where the "randomness" is another decision maker who is reacting to *you*. Markets are exactly this: a market maker quotes prices knowing that some customers know more, an auction bidder shades a bid knowing the rivals shade too, and a trader who always bluffs the same way gets exploited. Quant interviews love game theory for that reason, and modern AI has rediscovered it: GANs are two-player minimax games, self-play produced AlphaGo, and RLHF fails exactly when a model out-games its own reward signal. This chapter builds the standard toolkit with small numbers you can do in your head, and every figure is verified by the companion script.

> **Intuition, in one breath:** a good strategy is one you would not regret even if your opponent could read your mind - and in many games the only way to achieve that is to randomise in exactly the proportion that makes your opponent indifferent.

## Normal-form games, dominance and Nash equilibrium

A **normal-form game** lists the players, each player's strategies, and a payoff for every combination. The prisoner's dilemma [1] (payoffs to row, column; $C$ cooperate, $D$ defect):

| | $C$ | $D$ |
|---|---|---|
| $C$ | $(3,3)$ | $(0,5)$ |
| $D$ | $(5,0)$ | $(1,1)$ |

Whatever the column player does, row gets more from $D$ ($5>3$ and $1>0$): $D$ **strictly dominates** $C$. Both players reason identically, so the outcome is $(D,D)$ with payoff $1$ each, although $(C,C)$ would give $3$ each. Rational play need not be efficient.

A **Nash equilibrium** [2] is a profile of strategies in which nobody can gain by deviating alone:

$$u_i(s_i^*, s_{-i}^*) \;\ge\; u_i(s_i, s_{-i}^*)\qquad\text{for every player } i \text{ and every strategy } s_i.$$

**Reading it piece by piece:**
- **$s_{-i}^*$** - everybody except $i$ keeps playing their equilibrium strategy; this is what "alone" means.
- **$u_i(s_i^*,\cdot)\ge u_i(s_i,\cdot)$** - $i$'s equilibrium strategy is a *best response*: no other strategy does strictly better.
- **Every player at once** - an equilibrium is a mutual best response, a fixed point of everyone's reasoning.

Dominance can also be applied repeatedly (**iterated elimination**). In the game with row strategies $U,D$ and column strategies $L,M,R$ and payoffs $U:(1,0),(1,2),(0,1)$, $D:(0,3),(0,1),(2,0)$, column $M$ strictly dominates $R$ ($2>1$, $1>0$). With $R$ gone, row $U$ dominates $D$ ($1>0$ against both $L$ and $M$). Given $U$, the column prefers $M$ ($2$), so the unique outcome is $(U,M)$ with payoffs $(1,2)$. In interviews, *always look for dominated strategies first*; many "hard" games collapse immediately.

Games can have several pure equilibria. In the **battle of the sexes** with payoffs $(2,1),(0,0),(0,0),(1,2)$ both $(A,A)$ and $(B,B)$ are equilibria, and the script finds exactly those two. Which one is played is a coordination problem that the payoff matrix alone cannot answer.

## Mixed strategies and the indifference principle

Some games have no pure equilibrium (matching pennies, rock-paper-scissors), and even the battle of the sexes has a third equilibrium in which each player randomises. Nash proved that every finite game has an equilibrium once mixing is allowed [2, 3]. The practical recipe is the **indifference principle**: a player who mixes between two strategies must be indifferent between them, otherwise they would play the better one purely. So you choose *your* mixing probability to make the *opponent* indifferent.

In the battle of the sexes let row play $A$ with probability $p$. The column player's payoffs from $A$ and $B$ are $1\cdot p$ and $2(1-p)$. Setting them equal:

$$\begin{aligned}
p &= 2(1-p) \\
3p &= 2 \;\Longrightarrow\; p=\tfrac23 .
\end{aligned}$$

By symmetry of the argument, the column plays $A$ with probability $q=\tfrac13$ (row's payoffs $2q$ and $1-q$). The script confirms both players are indifferent at $\tfrac23$ and that each earns an expected $\tfrac23$ - worse for both than either pure equilibrium, the price of miscoordination. A second example, **chicken** (payoffs swerve/swerve $(0,0)$, swerve/drive $(-1,1)$, drive/swerve $(1,-1)$, drive/drive $(-10,-10)$): indifference gives $-(1-p)=p-10(1-p)$, so each player swerves with probability $p=0.9$ and earns $-0.1$.

A counter-intuitive consequence: in a mixed equilibrium **your own payoff does not depend on your own mixing**; it is pinned down by what you must do to keep the *other* side indifferent. That is why "make the opponent indifferent" is the correct reading of the instruction "find your mixing probability".

## Zero-sum games and the minimax theorem

When one player's gain is the other's loss ($u_1=-u_2$) the game is **zero-sum**, and the theory becomes beautifully clean. With payoff matrix $M$ to the row player, row picks a mixed strategy $x$ to maximise the worst case, column picks $y$ to minimise the best case, and von Neumann's **minimax theorem** [4, 5] says these meet:

$$\max_{x\in\Delta_m}\;\min_{y\in\Delta_n}\; x^\top M y \;=\; \min_{y\in\Delta_n}\;\max_{x\in\Delta_m}\; x^\top M y \;=\; v .$$

**Reading it piece by piece:**
- **$\Delta_m,\Delta_n$** - the sets of probability vectors (mixed strategies) over the rows and columns.
- **$\max\min$** - what row can *guarantee* whatever column does; moving first (committing to $x$) costs nothing.
- **$v$** - the value of the game: the common number both guarantees reach. Any equilibrium pair yields exactly $v$.

For a $2\times2$ game with entries $\begin{pmatrix}a&b\\c&d\end{pmatrix}$ and no saddle point, equalising the two column payoffs gives closed forms:

$$v=\frac{ad-bc}{a+d-b-c},\qquad p^*=\frac{d-c}{a+d-b-c}\ \ (\text{probability of row 1}).$$

For $M=\begin{pmatrix}3&-1\\-2&4\end{pmatrix}$: $v=\frac{12-2}{3+4+1+2}=1$ and $p^*=\frac{4+2}{10}=0.6$. Check: against column 1 the row earns $3(0.6)-2(0.4)=1.0$ and against column 2 it earns $-0.6+1.6=1.0$. Rock-paper-scissors has the uniform strategy and $v=0$.

For bigger matrices, the equalisation becomes a **linear program**. After shifting $M$ so every entry is positive, row solves

$$\begin{aligned}
&\min_{u\ge 0}\ \sum_i u_i \quad\text{subject to}\quad M^\top u \ge \mathbf 1,\\
&\text{then}\quad v=\frac1{\sum_i u_i},\qquad x=v\,u .
\end{aligned}$$

The script uses this with `scipy.optimize.linprog` and recovers $x=(0.6,0.4)$, $v=1$ for the matrix above. By LP duality the column's problem is the mirror image, which is exactly the minimax theorem. In practice this is how poker solvers and game-solving AIs compute their strategies.

## A toy poker game: bluffing at exactly the right frequency

The quantitative core of poker (and of many trading "show strength or not" problems) fits in one formula. On the last betting round the pot is $P$. A player either holds the nuts (always bets) or air (bluffs with some probability), and bets $B$; the opponent holds a medium hand that beats a bluff and loses to the nuts and can only call or fold.

- **Caller indifference fixes the bluff share.** Let a fraction $q$ of the betting range be bluffs. Calling wins $P+B$ against a bluff and loses $B$ against value, so indifference means $q(P+B)=(1-q)B$:

$$q=\frac{B}{P+2B}.$$

- **Bluffer indifference fixes the call frequency.** If the caller calls with probability $c$, a bluff earns $(1-c)P-cB$, which is zero when

$$c=\frac{P}{P+B}.$$

With a pot-sized bet ($P=B=100$) one third of the betting range should be bluffs, and the caller must call half the time; the script checks that both EVs are exactly $0$. With a half-pot bet ($P=100,B=50$) the bluff share drops to $\tfrac14$ and the caller must defend $\tfrac23$ of the time. Bigger bets require *more* bluffs and *fewer* calls: the pot odds are a price.

The classic full example is **Kuhn poker** [6]: three cards $J<Q<K$, one dealt to each player, each antes $1$, one bet of $1$. Each player has $2^6=64$ pure strategies, so the normal form is a $64\times64$ matrix. Solving the LP gives a game value of $-\tfrac1{18}=-0.0556$ per hand for the first player (the script prints $-0.05556$ and the second player's guarantee is the same). The equilibrium has the signature features of real poker: never bet a $Q$ as a bluff, bluff with $J$ with probability $\alpha\le\tfrac13$ and bet $K$ with probability $3\alpha$.

## Auctions

**Second-price (Vickrey) auction** [7]. The highest bidder wins and pays the second-highest bid. Bidding your true value $v$ is a dominant strategy: a lower bid can only lose auctions you would have profited from, a higher bid can only win ones where the price exceeds your value.

**First-price auction** [8]. You pay your own bid, so you *shade* it. With $n$ bidders whose values are iid $U(0,1)$, suppose the others bid $\beta(v)=\kappa v$. Bidding $b$ wins with probability $(b/\kappa)^{n-1}$, so

$$\begin{aligned}
\pi(b)&=(v-b)\Big(\frac b\kappa\Big)^{n-1},\\
\pi'(b)=0&\;\Longrightarrow\;-b^{\,n-1}+(n-1)(v-b)\,b^{\,n-2}=0 \;\Longrightarrow\; b=\frac{n-1}{n}\,v,
\end{aligned}$$

which is consistent with $\kappa=\frac{n-1}n$. For $n=3$ and $v=0.6$ the optimal bid is $0.4$; the script's expected profits for bids $0.3,0.4,0.5,0.6$ are $0.061,0.072,0.056,0.000$ (matching the formula $(1.5b)^2(0.6-b)$).

**Revenue equivalence** [9]. Both formats give the seller the same expected revenue, the expected second-highest value, which for $U(0,1)$ values is

$$\mathbb E[\text{revenue}]=\mathbb E\big[V_{(n-1)}\big]=\frac{n-1}{n+1}:\quad \tfrac13,\ \tfrac12,\ \tfrac23\ \text{for } n=2,3,5.$$

The simulation returns $0.3336/0.3338$, $0.4998/0.4998$ and $0.6668/0.6669$ for first versus second price. Intuitively, first-price bidders earn less per win but win at the same rates; shading exactly offsets paying one's own bid.

**Winner's curse** [10]. In a **common-value** auction (an oil tract, a block of stock, a company acquisition) the object is worth the same $V$ to everyone and each bidder has a noisy estimate. If signals are $V+\varepsilon$ with $\varepsilon\sim U(-1,1)$ and $10$ bidders bid their signals, the winner is the one with the largest error:

$$\mathbb E[\max_i \varepsilon_i]=\frac{n-1}{n+1}=\frac9{11}=0.818 .$$

The simulation gives $0.8179$: the naive winner overpays by $0.82$ on average, with more bidders making it worse. The cure is to bid as though conditional on *winning* - shade by roughly the expected size of the curse. This is the same selection effect as best-of-$N$ reward hacking in Chapter 27 (and overfitting to the best of many backtests).

## Sequential games: backward induction and subgame perfection

In a game tree with perfect information, solve from the leaves backward: at the last decision the mover picks the best option, the previous mover anticipates it, and so on. The result is a **subgame-perfect equilibrium**: a Nash equilibrium in every subtree, which removes **non-credible threats** [1].

In the **ultimatum game** a proposer offers a split of $10$ and the responder accepts or rejects (both get $0$). Backward induction says that a responder accepts any positive offer, so the proposer offers the minimum and keeps almost everything. Real humans reject low offers [11]; a threat to reject is not subgame-perfect but is behaviourally real, a reminder that equilibrium is a benchmark, not a prediction.

**Rubinstein bargaining** [12]. Two players alternate offers to split $1$, each period of delay multiplies the pie by $\delta<1$. The proposer must offer the responder exactly what the responder would get as the next proposer, $\delta s$, so the proposer's share satisfies $s=1-\delta s$:

$$s=\frac1{1+\delta},\qquad \text{responder gets }\frac{\delta}{1+\delta}.$$

For $\delta=0.9$ this is $0.5263$ (the script iterates the finite-horizon recursion backward and converges to $0.5263$; for $\delta=0.5$ it gives $\tfrac23$, for $\delta=0.99$ it gives $0.5025$). Being first matters, but the advantage vanishes as players become patient. Patience is bargaining power.

## Bayesian games and adverse selection: the Glosten-Milgrom spread

In a **Bayesian game** players have private information (types). The bridge to trading is the **Glosten-Milgrom** model [13] of why bid-ask spreads exist even for a risk-neutral, competitive market maker. An asset is worth $V\in\{0,100\}$ with equal probability. A fraction $\mu=0.2$ of arriving traders are informed (they know $V$ and trade accordingly); the rest buy or sell with probability $\tfrac12$ each, for liquidity reasons. A competitive market maker must quote prices equal to the expected value *conditional on the trade*:

$$\begin{aligned}
P(\text{buy}\mid V{=}100)&=\mu+\tfrac{1-\mu}2=0.6,\qquad P(\text{buy}\mid V{=}0)=\tfrac{1-\mu}2=0.4,\\
\text{ask}&=\mathbb E[V\mid\text{buy}]=100\cdot\frac{0.5(0.6)}{0.5(0.6)+0.5(0.4)}=60,\\
\text{bid}&=\mathbb E[V\mid\text{sell}]=100\cdot\frac{0.5(0.4)}{0.5(0.4)+0.5(0.6)}=40 .
\end{aligned}$$

**Reading it piece by piece:**
- **$P(\text{buy}\mid V)$** - informed traders buy only when $V=100$, liquidity traders always buy half the time.
- **Ask $=\mathbb E[V\mid\text{buy}]$** - a buy order is *evidence* that the value is high, so the quote already includes that.
- **Spread $=60-40=20=\mu\times100$** - the spread equals the informed fraction times the value range; no cost, risk aversion or profit is needed to explain it.

The market maker earns zero expected profit overall (the script gets $0.0000$): he loses $40$ to an informed buyer when $V=100$ and recoups it from the uninformed flow. Prices also move with the order flow. After one buy, the belief is $P(V{=}100)=0.6$ and the next ask rises to $100\cdot\frac{0.6\cdot0.6}{0.6\cdot0.6+0.4\cdot0.4}=69.23$. More informed traders widen the spread: with $\mu=0.5$ it is $50$ (Exercise 6). This is the same logic as the market-making exercise in Chapter 49.

## Repeated games and the folk theorem

One-shot prisoner's dilemmas end in defection, yet real firms and traders cooperate. Repetition changes incentives. Play the dilemma (temptation $T=5$, reward $R=3$, punishment $P=1$, sucker $S=0$) forever with discount factor $\delta$ and use a **grim trigger**: cooperate until anyone defects, then defect forever. Cooperating forever is worth $\frac R{1-\delta}$, a one-time deviation earns $T$ now and $P$ ever after:

$$\frac R{1-\delta}\;\ge\;T+\frac{\delta P}{1-\delta}\quad\Longleftrightarrow\quad \delta\;\ge\;\frac{T-R}{T-P}=\frac{5-3}{5-1}=\frac12 .$$

**Reading it piece by piece:**
- **$\frac R{1-\delta}$** - the geometric sum $R(1+\delta+\delta^2+\cdots)$ of cooperation payoffs.
- **$T+\delta P/(1-\delta)$** - a one-period gain followed by permanent punishment.
- **$\delta^*=\frac12$** - the future must be weighted at least half as much as today. At $\delta=0.4$ cooperating gives $5.0$ versus $5.67$ for deviating (defect); at $\delta=0.6$ it gives $7.5$ versus $6.5$ (cooperate).

The **folk theorem** [14] generalises this: in an infinitely repeated game with patient players, *any* feasible payoff vector that gives each player more than their one-shot minimax value can be sustained as an equilibrium. Repetition creates a huge set of equilibria, so the useful interview question becomes "what is the threshold on $\delta$?" Tit-for-tat, which copies the opponent's last move, scores $600$ against itself over $200$ rounds and loses by only $5$ ($199$ vs $204$) against a pure defector, which is why it did so well in Axelrod's tournaments [15].

## Evolutionary game theory and ESS

Replace rational players by populations and strategies by genes or habits, with payoff meaning growth rate. A strategy is an **evolutionarily stable strategy (ESS)** [16] if a population playing it cannot be invaded by a rare mutant. In **Hawk-Dove** the resource is worth $V=2$ and a hawk-hawk fight costs $C=4$: payoffs are hawk vs hawk $\frac{V-C}2=-1$, hawk vs dove $V=2$, dove vs hawk $0$, dove vs dove $\frac V2=1$. The ESS is a mixed population with hawk share $p^*=\frac VC=\tfrac12$, where both types earn exactly $0.5$. The **replicator dynamics** [17] $\dot p=p(1-p)(f_H-f_D)$ confirm it: started at $5\%$ hawks, the population converges to $0.5000$. The pattern - fitness equalisation across used strategies - is the indifference principle again, now enforced by selection instead of by thinking.

## Links to AI: GANs, self-play, RLHF

**GANs are minimax games** [18]. A generator $G$ and discriminator $D$ play

$$\min_G\max_D\ \ \mathbb E_{x\sim p_{\text{data}}}[\log D(x)]+\mathbb E_{x\sim p_G}[\log(1-D(x))]\;=\;-\log4+2\,\mathrm{JS}\big(p_{\text{data}}\,\|\,p_G\big).$$

For a fixed $G$ the best discriminator is $D^*=\frac{p_{\text{data}}}{p_{\text{data}}+p_G}$, which turns the game into a Jensen-Shannon divergence (Chapter 21). The equilibrium has $p_G=p_{\text{data}}$ and value $-\log4=-1.3863$. For two unit-variance Gaussians with means $0$ and $1$ the script finds $\text{JS}=0.1114$ and value $-1.1635$; with means $0$ and $3$, $-0.3327$. The trouble in practice is optimisation: simultaneous gradient descent-ascent on the bilinear game $\min_x\max_y xy$ spirals *outward* (distance from the equilibrium grows from $1.41$ to $17.0$ after $500$ steps), while the optimistic variant [19] (using $2g_t-g_{t-1}$) contracts it to $0.11$. Cycling is the ML version of rock-paper-scissors.

**Self-play and multi-agent RL.** Zero-sum games have a clean fixed point, so training against copies of yourself drives strategies toward equilibrium (AlphaGo [20], poker bots). In general-sum multi-agent RL there are many equilibria and opponents who adapt, so training is non-stationary, exactly the problem the folk theorem and evolutionary dynamics describe.

**RLHF and Goodhart's law.** A reward model is a proxy for human preference, and optimising against a proxy is a game between the policy and the proxy's errors [21]. In the script's best-of-$n$ experiment the true reward is $N(0,1)$ and the proxy adds noise. With Gaussian noise the true reward of the proxy's winner keeps rising ($0.75,1.23,1.66,2.00,2.29$ for $n=4,16,64,256,1024$), but with heavy-tailed noise it **plateaus at about $0.52$ for $n=4$ to $16$ and then decays to $0.26$ at $n=64$ and $0.05$ at $n=1024$**: stronger optimisation selects for the proxy's extreme errors, not for quality (compare the heavy-tailed-error analysis of [22]). This is the same selection-on-noise effect as the winner's curse above, and it motivates KL penalties, reward-model ensembles and early stopping. **Debate** proposals [23] frame alignment itself as a zero-sum game in which two models argue and a judge rewards the more truthful one, relying on the minimax logic that an honest argument is hardest to refute.

## Run it yourself

`book/code/ch48_game_theory_for_quants.py` reproduces every number in this chapter: dominance and pure/mixed equilibria, the zero-sum LP, the bluff-call frequencies, Kuhn poker ($-1/18$), the auction simulations, Rubinstein bargaining, the Glosten-Milgrom quotes, the repeated-dilemma threshold, Hawk-Dove dynamics, the GAN toy and the best-of-$n$ Goodhart experiment. It is headless, saves one figure to `/tmp` and finishes in a few seconds.

```bash
python book/code/ch48_game_theory_for_quants.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **GANs and adversarial training**: minimax structure explains both the elegant theory (JS divergence) and the unstable training dynamics.
- **Self-play and multi-agent RL**: equilibria, exploitability and non-stationarity are the central vocabulary of agents that learn against each other.
- **Alignment and evaluation**: reward hacking, benchmark gaming and debate are strategic games against whoever is optimising your metric (see Chapter 41 on evaluation).
- **Quant research**: market making, auctions (ad auctions, block trading, IPOs) and adverse selection are applied game theory.

**In everyday, non-AI life:**

- **Negotiation and pricing**: the Rubinstein result (patience equals power) and the idea of a credible threat apply to salaries, contracts and price wars.
- **Competition and cooperation**: the repeated-game threshold explains why trust needs a long horizon and why one-off interactions invite cheating.

## Check your understanding

- Why does a mixed equilibrium make the *opponent*, not yourself, indifferent?
- Why does iterated dominance remove strategies that are never best responses, and when can it fail to give a unique answer?
- Where does the Glosten-Milgrom spread come from if the market maker has no costs and is risk neutral?

## Exercises

### Exercise 1 - Mixed equilibrium of chicken
Payoffs: swerve/swerve $(0,0)$, swerve/drive $(-1,1)$, drive/swerve $(1,-1)$, drive/drive $(-10,-10)$. Find the symmetric mixed equilibrium.
<details><summary>Show solution</summary>

If the opponent swerves with probability $p$, swerving pays $-(1-p)$ and driving pays $p-10(1-p)$. Equating: $-1+p=11p-10$, so $p=0.9$, and the expected payoff is $-0.1$ (driving: $0.9-1=-0.1$).

</details>

### Exercise 2 - Zero-sum $2\times2$
Find the value and optimal row strategy for $M=\begin{pmatrix}2&-1\\-1&1\end{pmatrix}$.
<details><summary>Show solution</summary>

$v=\frac{ad-bc}{a+d-b-c}=\frac{2-1}{2+1+1+1}=\frac15$, $p^*=\frac{d-c}{5}=\frac{1+1}5=0.4$. Check: against column 1, $2(0.4)-0.6=0.2$; against column 2, $-0.4+0.6=0.2$.

</details>

### Exercise 3 - Auction revenue
Two bidders have iid $U(0,1)$ values. What is the expected revenue of a first-price and of a second-price auction?
<details><summary>Show solution</summary>

By revenue equivalence both equal the expected second-highest value: $\frac{n-1}{n+1}=\frac13$ (first price: bids are $v/2$, expected max $=\frac12\cdot\frac23=\frac13$).

</details>

### Exercise 4 - Bid shading
Four bidders have iid uniform values and you are in a first-price auction. Your value is $0.8$. What do you bid?
<details><summary>Show solution</summary>

$b=\frac{n-1}nv=\frac34\times0.8=0.6$.

</details>

### Exercise 5 - Patience in bargaining
In Rubinstein bargaining with $\delta=0.8$, what share does the first proposer get?
<details><summary>Show solution</summary>

$\frac1{1+\delta}=\frac1{1.8}=0.5556$; the responder gets $0.4444$.

</details>

### Exercise 6 - Informed traders and spreads
In the Glosten-Milgrom setting with $V\in\{0,100\}$ and informed share $\mu=0.5$, find bid, ask and spread.
<details><summary>Show solution</summary>

$P(\text{buy}\mid100)=0.5+0.25=0.75$, $P(\text{buy}\mid0)=0.25$, so ask $=100\cdot\frac{0.75}{1}=75$ and bid $=25$; spread $=50=\mu\times100$.

</details>

### Exercise 7 - Cooperation threshold
A repeated dilemma has $T=6,R=4,P=1,S=0$. What is the smallest discount factor sustaining cooperation under grim trigger?
<details><summary>Show solution</summary>

$\delta^*=\frac{T-R}{T-P}=\frac{2}{5}=0.4$.

</details>

### Exercise 8 - Bluff frequency
The pot is $60$ and you bet $30$ with a polarised range. What fraction of your bets should be bluffs, and how often must the opponent call?
<details><summary>Show solution</summary>

$q=\frac B{P+2B}=\frac{30}{120}=0.25$ and $c=\frac P{P+B}=\frac{60}{90}=\frac23$.

</details>

### Exercise 9 - Hawk-Dove
With $V=6$ and $C=10$, what share of hawks is evolutionarily stable?
<details><summary>Show solution</summary>

$p^*=\frac VC=0.6$ (valid because $V<C$; if $V\ge C$ hawk dominates).

</details>

### Exercise 10 - Guess two-thirds of the average
Each of many players picks a number in $[0,100]$; the winner is closest to $\frac23$ of the average. What is the Nash equilibrium, and what would "level-$k$" reasoning guess?
<details><summary>Show solution</summary>

Equilibrium: everyone picks $0$ (if all pick $x$, the target $\frac23x<x$ unless $x=0$); this is the guessing game studied experimentally in [24]. A level-0 player averages $50$, level-1 answers $\frac23\cdot50=33.3$, level-2 answers $22.2$, and so on towards $0$. Experimental winners usually sit near level 1-2, so beating the equilibrium requires modelling the crowd.

</details>

## What's next

Continue with Chapter 49, the **Expected Value Masterclass**, where the market-making and optimal-stopping ideas of this chapter become fifteen reusable patterns, then practise on the **[Probability Problem Bank](../problems.html)** (topics "Game Theory and Strategic Games" and "Market-Making and EV Games"). For the continuous-time side of trading return to Chapter 46.

## References

[1] Osborne, M. J., Rubinstein, A. (1994). *A Course in Game Theory*. MIT Press. <https://openlibrary.org/works/OL3465727W>

[2] Nash, J. F. (1950). Equilibrium points in n-person games. *Proceedings of the National Academy of Sciences*, 36(1), 48-49. <https://doi.org/10.1073/pnas.36.1.48>

[3] Nash, J. (1951). Non-Cooperative Games. *Annals of Mathematics*, 54(2), 286-295. <https://doi.org/10.2307/1969529>

[4] von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295-320. <https://doi.org/10.1007/BF01448847>

[5] von Neumann, J., Morgenstern, O. (1944). *Theory of Games and Economic Behavior*. Princeton University Press. <https://openlibrary.org/works/OL1204974W>

[6] Kuhn, H. W. (1950). A simplified two-person poker. In Kuhn, H. W., Tucker, A. W. (eds.), *Contributions to the Theory of Games, Volume I* (Annals of Mathematics Studies 24), pp. 97-103. Princeton University Press. <https://doi.org/10.1515/9781400881727-010>

[7] Vickrey, W. (1961). Counterspeculation, auctions, and competitive sealed tenders. *The Journal of Finance*, 16(1), 8-37. <https://doi.org/10.1111/j.1540-6261.1961.tb02789.x>

[8] Krishna, V. (2002). *Auction Theory*. Academic Press (Elsevier). <https://openlibrary.org/works/OL7940570W>

[9] Myerson, R. B. (1981). Optimal auction design. *Mathematics of Operations Research*, 6(1), 58-73. <https://doi.org/10.1287/moor.6.1.58>

[10] Capen, E. C., Clapp, R. V., Campbell, W. M. (1971). Competitive Bidding in High-Risk Situations. *Journal of Petroleum Technology*, 23(6), 641-653. <https://doi.org/10.2118/2993-PA>

[11] Güth, W., Schmittberger, R., Schwarze, B. (1982). An experimental analysis of ultimatum bargaining. *Journal of Economic Behavior & Organization*, 3(4), 367-388. <https://doi.org/10.1016/0167-2681(82)90011-7>

[12] Rubinstein, A. (1982). Perfect equilibrium in a bargaining model. *Econometrica*, 50(1), 97-109. <https://doi.org/10.2307/1912531>

[13] Glosten, L. R., Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71-100. <https://doi.org/10.1016/0304-405X(85)90044-3>

[14] Fudenberg, D., Maskin, E. (1986). The folk theorem in repeated games with discounting or with incomplete information. *Econometrica*, 54(3), 533-554. <https://doi.org/10.2307/1911307>

[15] Axelrod, R. (1980). Effective choice in the prisoner's dilemma. *Journal of Conflict Resolution*, 24(1), 3-25. <https://doi.org/10.1177/002200278002400101>

[16] Maynard Smith, J., Price, G. R. (1973). The logic of animal conflict. *Nature*, 246, 15-18. <https://doi.org/10.1038/246015a0>

[17] Taylor, P. D., Jonker, L. B. (1978). Evolutionary stable strategies and game dynamics. *Mathematical Biosciences*, 40(1-2), 145-156. <https://doi.org/10.1016/0025-5564(78)90077-9>

[18] Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., et al. (2014). Generative Adversarial Networks. *Advances in Neural Information Processing Systems 27 (NIPS 2014)*. <https://arxiv.org/abs/1406.2661>

[19] Daskalakis, C., Ilyas, A., Syrgkanis, V., Zeng, H. (2018). Training GANs with Optimism. *International Conference on Learning Representations (ICLR 2018)*. <https://arxiv.org/abs/1711.00141>

[20] Silver, D., Huang, A., Maddison, C. J., Guez, A., Sifre, L., van den Driessche, G., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529, 484-489. <https://doi.org/10.1038/nature16961>

[21] Gao, L., Schulman, J., Hilton, J. (2022). Scaling Laws for Reward Model Overoptimization. *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*. <https://arxiv.org/abs/2210.10760>

[22] Kwa, T., Thomas, D., Garriga-Alonso, A. (2024). Catastrophic Goodhart: regularizing RLHF with KL divergence does not mitigate heavy-tailed reward misspecification. arXiv preprint. <https://arxiv.org/abs/2407.14503>

[23] Irving, G., Christiano, P., Amodei, D. (2018). AI safety via debate. arXiv preprint. <https://arxiv.org/abs/1805.00899>

[24] Nagel, R. (1995). Unraveling in Guessing Games: An Experimental Study. *The American Economic Review*, 85(5), 1313-1326. <https://extranet.parisschoolofeconomics.eu/docs/guesnerie-roger/nagel95.pdf>
