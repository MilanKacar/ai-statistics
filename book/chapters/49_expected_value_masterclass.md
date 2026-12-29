# Chapter 49: Expected Value Masterclass for Quant Interviews

## The idea this chapter builds toward

If you had to keep one tool from this whole book for a trading job, it would be **expected value**. A market maker quotes a price so that the expected profit of a trade is just above zero, a trader sizes a bet by comparing edge with variance, and an interviewer's favourite opener is "I offer you this game - would you play, and what would you pay?" Chapter 47 gave you twelve general probability techniques; this chapter specialises in the expected-value side and organises it into **fifteen patterns**. Each pattern has one fully worked example that the companion script verifies, followed by mental-math habits, common mistakes and twenty mini-exercises. After that, go to the **[Probability Problem Bank](../problems.html)** and drill the topics "Expectation and Linearity", "Market-Making and EV Games" and "Betting, Kelly and Edge".

> **Intuition, in one breath:** expected value is just the fair price of a random payoff - once you can price a game, you can decide whether to play it, how much to charge for it, and how much it is worth to learn something about it.

## The fifteen patterns

### 1. Linearity with indicators

$$\mathbb E\Big[\sum_j I_j\Big]=\sum_j P(A_j).$$

**Reading it piece by piece:**
- **$I_j$** - a 0/1 variable that marks "event $j$ happened".
- **The sum** - needs no independence; dependence changes variances, never means.
- **$P(A_j)$** - usually a one-line probability, often the same for every $j$ by symmetry.

*Example: runs in a coin sequence.* In $n$ flips the number of runs is $1+\sum_{i=1}^{n-1}I_i$, where $I_i=1$ if flips $i$ and $i+1$ differ, with probability $\tfrac12$. So $\mathbb E[\text{runs}]=1+\frac{n-1}2$, which is $10.5$ for $n=20$ (simulation $10.510$).

### 2. Conditioning and first-step analysis

Write the unknown value as an average over the first outcome, with a state for each situation that matters. *Example: rolls until two consecutive sixes.* States: $E_0$ (last roll not a six) and $E_1$ (last roll a six):

$$\begin{aligned}
E_0&=1+\tfrac16E_1+\tfrac56E_0 \;\Longrightarrow\; E_0=6+E_1,\\
E_1&=1+\tfrac16\cdot 0+\tfrac56E_0 \;\Longrightarrow\; E_0=6+1+\tfrac56E_0,
\end{aligned}$$

so $\frac16E_0=7$ and $E_0=42$ (simulation $41.89$). Notice $42=6+6^2$: waiting for $k$ consecutive sixes takes $6+6^2+\dots+6^k$ rolls.

### 3. Optimal stopping by backward induction

If you may stop at any of several rolls, the value of continuing is a number you compare against the roll in hand. Let $V_k$ be the expected final payoff with $k$ rolls left and no obligation: $V_1=3.5$ and $V_k=\mathbb E[\max(X,V_{k-1})]$.

$$V_2=\frac{4+5+6+3\times3.5}{6}=\frac{17}4=4.25,\qquad V_3=\frac{5+6+4\times4.25}{6}=\frac{14}3=4.667,\qquad V_4=4.944,\quad V_5=5.130 .$$

**Reading it piece by piece:**
- **$\max(X,V_{k-1})$** - after seeing roll $X$ you either keep it or throw it away and get the continuation value.
- **Threshold rule** - with two rolls left keep a first roll of $4,5,6$ (it beats $V_1=3.5$); with three left keep only $5$ or $6$ (they beat $V_2=4.25$).
- **Dynamic programming** - the same idea prices American options [1] and solves the secretary problem [2].

### 4. Indifference pricing for market making

A market maker quotes a bid and ask around fair value $F$. A **customer who is informed** trades only when it pays; the right half-spread $s$ makes the market maker indifferent overall. *Example:* the contract pays the **sum of two dice** (fair value $7$). A fraction $\mu$ of customers has already seen the first die $d$ and buys if $d+3.5>7+s$ or sells if $d+3.5<7-s$, otherwise passes. The informed customer's expected gain is $g(s)=\mathbb E[\max(|d-3.5|-s,0)]$:

The script gives $g(0)=1.5$, $g(0.8)=0.8$, $g(1)=0.6667$, $g(2)=0.1667$ and $g(2.5)=0$.

Uninformed customers trade at random, so on average each pays the market maker the half-spread $s$, and the market maker breaks even when $(1-\mu)s=\mu\,g(s)$. For $\mu=\tfrac12$ the equation is $s=g(s)$, solved by $s=0.8$ exactly; for $\mu=\tfrac14$ it is $s\approx0.375$. The more informed the flow, the wider the quote - the Glosten-Milgrom logic [3] of Chapter 48 in dice form.

### 5. The expected value of information

The value of information in a decision problem was formalised by Howard [4]. Value of a signal = (best expected payoff **with** the signal) $-$ (best expected payoff **without** it). *Example:* you receive $X-3$ for a die roll $X$ but may decline (payoff $0$). Without looking, $\mathbb E[X-3]=0.5>0$, so you play and earn $0.5$. If you may peek at the roll first, you play only when it is positive:

$$\mathbb E[\max(X-3,0)]=\frac{1+2+3}6=1 \;\Longrightarrow\; \text{value of peeking}=1-0.5=0.5 .$$

Information is worth at most the gain from changing a decision; if the decision would not change, the information is worth zero. This is also the logic behind paying for data in trading.

### 6. Edge, spreads and fees

A strategy wins with probability $p$ on an even-money bet. The edge per unit is $2p-1$, and costs subtract from it directly: with $p=0.52$ and a fee of $0.03$ per bet,

$$\text{net edge}=2(0.52)-1-0.03=0.01,\qquad p_{\text{break-even}}=\frac{1+0.03}2=0.515 .$$

An edge is only visible against noise: after $n$ bets the mean profit is $0.01n$ and the standard deviation is about $\sqrt n$, so $P(\text{profit}>0)\approx\Phi(0.01\sqrt n)$, which is $0.54$ at $n=100$, $0.84$ at $n=10{,}000$ and $0.9992$ at $n=100{,}000$. Costs of one percentage point of win rate can erase an entire strategy, and a thin edge needs enormous samples to confirm (Chapter 12, including its multiple-testing warnings).

### 7. Kelly versus maximising expected value

Maximising $\mathbb E[\text{wealth}]$ says "bet everything on any positive edge"; maximising $\mathbb E[\log\text{wealth}]$ says "bet the Kelly fraction" [5, 6]. For an even-money bet with win probability $p$:

$$g(f)=p\ln(1+f)+(1-p)\ln(1-f),\qquad g'(f)=0\;\Longrightarrow\; f^*=2p-1 .$$

**Reading it piece by piece:**
- **$f$** - the fraction of wealth wagered each round.
- **$g(f)$** - the long-run growth rate of the *typical* (median) path.
- **$f^*=2p-1$** - edge divided by variance, here $0.2$ for $p=0.6$.

With $p=0.6$ the growth rates are $0.0150$ ($f=0.1$), **$0.0201$** ($f=0.2$), $0.0147$ ($f=0.3$) and $-0.0340$ ($f=0.5$). After $100$ bets the Kelly bettor has median wealth $e^{2.013}=7.49$ and mean $1.04^{100}=50.5$ (simulation $7.49$ and $49.8$), while the all-in bettor has an expected wealth of $1.2^{100}=8.3\times10^{7}$ but survives with probability $0.6^{100}=6.5\times10^{-23}$. A huge mean and a typical outcome of zero: the mean is dominated by a vanishingly rare path.

<div class="lab" data-lab="kelly"></div>

### 8. St. Petersburg and utility

A fair coin is flipped until the first head; if it falls on flip $n$ you receive $2^n$ (the St. Petersburg game, analysed by Daniel Bernoulli [7]). Each term contributes $2^{-n}2^n=1$, so $\mathbb E=\infty$. But nobody pays much, for two reasons. First, a payer's bankroll is finite: if the bank can pay at most $2^k$, the expected value is only $k+1$ ($11$ for $2^{10}$, $21$ for about a million, $31$ for a billion). Second, with log utility:

$$\sum_{n\ge1}2^{-n}\ln(2^n)=2\ln2=1.3863,\qquad\text{certainty equivalent}=e^{1.3863}=\$4 .$$

The lesson for interviews: when an expectation is huge but made of rare events, state the caps and the risk preference.

### 9. Expected maximum and minimum

For a variable on $\{1,\dots,m\}$, $\mathbb E[\max_n]=m-\sum_{k=1}^{m-1}\big(\tfrac km\big)^n$, because $P(\max\le k)=(k/m)^n$. For three dice:

$$\mathbb E[\max]=6-\frac{1+8+27+64+125}{216}=6-\frac{225}{216}=\frac{119}{24}=4.9583,\qquad \mathbb E[\min]=\frac{49}{24}=2.0417 .$$

(The two always sum to $7=2\times3.5$ by the symmetry $x\mapsto7-x$.) For two dice $\mathbb E[\max]=\frac{161}{36}=4.4722$, and for $n$ uniforms on $(0,1)$, $\mathbb E[\max]=\frac n{n+1}$ (e.g. $\frac56=0.8333$ for $n=5$).

### 10. Order-book queue EV

A limit order at the bid earns the half-spread if filled, but a fill is bad news: someone sold into you, so the price tends to drop. Suppose the half-spread is $0.5$ tick and after a fill the mid moves $-1$ w.p. $0.6$ and $+1$ w.p. $0.4$. Then

$$\text{EV per fill}=0.5+(0.4-0.6)\times1=0.3\ \text{ticks}.$$

Fills depend on queue position [8]. If sell market orders arrive as Poisson with mean $5$ during your horizon and $k$ orders are ahead of you, then $P(\text{fill})=P(N\ge k+1)$:

With $0$, $3$ and $9$ orders ahead the fill probabilities are $0.9933$, $0.7350$ and $0.0318$, so the EV per posted order is $0.298$, $0.221$ and $0.0095$ ticks.

The front of the queue is worth about $30$ times the back, which is why traders fight for queue priority. (The edge is positive only because the spread outweighs adverse selection: if a fill is followed by a down-move with probability $0.8$, EV per fill is $0.5-0.6=-0.1$.)

### 11. Option payoffs as expectations

A European option is just an expected payoff. Let $S_T=100+10(\xi_1+\xi_2)$ with fair $\pm1$ steps $\xi$, so $S_T\in\{80,100,100,120\}$ equally likely. Then

$$\mathbb E[(S_T-100)^+]=\frac{20}4=5,\qquad \mathbb E[(100-S_T)^+]=5,\qquad \mathbb E|S_T-100|=10 ,$$

so call $=$ put $=5$ (put-call parity at the money) and the straddle is worth $10$. For a continuous version, $S\sim U(80,120)$ gives $\mathbb E[(S-100)^+]=\frac1{40}\cdot\frac{20^2}2=5$, and a standard normal gives $\mathbb E[Z^+]=\frac1{\sqrt{2\pi}}=0.3989$ (the "$0.4\sigma$" rule of thumb: an at-the-money option on a volatile asset is worth about $0.4\,\sigma\sqrt T\,S$).

### 12. Sampling without replacement

Means are unchanged by dependence, variances shrink by the **finite-population correction** [9]. In five cards from a deck the number of hearts has

$$\mathbb E=5\cdot\tfrac14=1.25,\qquad \operatorname{Var}=5\cdot\tfrac14\cdot\tfrac34\cdot\frac{52-5}{52-1}=0.8640 .$$

A second classic: an urn has $r=5$ red and $5$ blue balls drawn without replacement; the expected position of the first red is $\frac{n+1}{r+1}=\frac{11}6=1.8333$ [10] (the five reds cut the five blues into six exchangeable gaps; simulation $1.8332$).

### 13. The tower property and the law of total variance

$\mathbb E[X]=\mathbb E[\mathbb E[X\mid Y]]$ lets you condition on whatever makes the inner problem trivial [9]. Roll a die to get $N$, then flip $N$ fair coins; $H$ is the number of heads:

$$\mathbb E[H]=\mathbb E\Big[\frac N2\Big]=1.75,\qquad \operatorname{Var}(H)=\underbrace{\mathbb E\Big[\frac N4\Big]}_{0.875}+\underbrace{\operatorname{Var}\Big(\frac N2\Big)}_{0.7292}=1.6042 .$$

The simulation gives $1.7509$ and $1.5995$. 

### 14. EV of a strategy versus the value of a state

Price states, then compare strategies. In a push-your-luck game you roll a die and add it to your turn total; a $1$ ends the turn with $0$, otherwise you may bank the total. The value of a state with turn total $t$ below your threshold $T$ is $V(t)=\frac16\big[0+\sum_{k=2}^6V(t+k)\big]$, and $V(t)=t$ when you bank. Solving backward gives the expected turn score of "hold at $T$":

The EV per turn is $6.874$ for $T=10$, $7.848$ for $15$, $8.125$ for $19$, **$8.142$ for $20$ and $21$**, and $7.997$ for $25$.

The optimum is the famous "hold at $20$" rule for this game, known as Pig [11] (holding at $20$ or $21$ ties): at $t=20$, rolling again risks $20$ with probability $\frac16$ and gains an average of $4$ with probability $\frac56$, a net of $\frac{5\cdot4-20}{6}=0$. **Marginal analysis** - compare the gain and loss of *one more step* - finds the threshold without solving the whole DP.

### 15. Risk-neutral versus real-world expectation

Prices are not expectations under the real-world probability. One period: $S_0=100$ moves to $120$ or $90$, the risk-free rate is $5\%$, and a call with strike $100$ pays $20$ or $0$. The no-arbitrage price uses the **risk-neutral** probability $q$ that makes the stock itself fairly priced [12, 13]:

$$q=\frac{(1+r)-d}{u-d}=\frac{1.05-0.9}{1.2-0.9}=0.5,\qquad C=\frac{q\cdot20+(1-q)\cdot0}{1.05}=9.5238 .$$

**Reading it piece by piece:**
- **$q$** - not a belief about the market; it is the weight that reproduces today's prices (equivalently, the replicating portfolio of $\frac23$ shares financed by borrowing $57.14$ costs exactly $9.5238$).
- **Real-world $p$** - if you believe $p=0.7$ the discounted expected payoff is $\frac{14}{1.05}=13.33$, but that is *not* the price; trading at $9.52$ against that belief is a bet, not arbitrage.
- **Why it matters** - quants price with $q$ and manage risk and expectations with $p$.

## Mental-math habits and sanity checks

- **Memorise the anchors**: a die has mean $3.5$, variance $\frac{35}{12}\approx2.92$, $\mathbb E[X^2]=\frac{91}6=15.17$; two dice sum to $7$ and $\mathbb E[\max]=4.47$.
- **Check signs and scale**: an expectation lies between the minimum and maximum payoff, and a fee should lower the value.

## Common mistakes

- **Multiplying expectations of dependent variables**: $\mathbb E[XY]\ne\mathbb E[X]\mathbb E[Y]$ unless uncorrelated. (The product of two dice is $12.25=3.5^2$ only because they are independent.)
- **Averaging ratios**: $\mathbb E[1/X]\ne1/\mathbb E[X]$; $\mathbb E[\max(X,c)]\ne\max(\mathbb E[X],c)$ (Jensen again; pattern 5 is exactly this gap).
- **Ignoring adverse selection**: if the other side chooses *whether* to trade, the conditional EV differs from the unconditional EV (patterns 4 and 10).

## Run it yourself

`book/code/ch49_expected_value_masterclass.py` computes one verified example per pattern (exact fractions where possible, simulation to cross-check) and prints the answers to the twenty exercises. It is headless, saves a figure to `/tmp` and finishes in under ten seconds.

```bash
python book/code/ch49_expected_value_masterclass.py
```

## Why This Matters - In AI and In Everyday Life

**In AI / machine learning:**

- **Loss functions are expectations**: training minimises an empirical average and the tower property explains why minibatches are unbiased (Chapter 7).
- **Decisions and RL**: value functions are the price of a state (pattern 14), and bandits, optimal stopping of training runs and the value of extra labels are the same EV-of-information calculation (Chapter 42).

**In everyday, non-AI life:**

- **Fees, insurance and small edges**: a "small" cost of one percentage point decides whether an investment strategy wins or loses.

## Check your understanding

- Why does the Kelly bettor beat the expected-value maximiser in the long run even though the latter has the higher mean?

## Exercises - 20 mini exercises

### Exercise 1 - Squared die
You win the square of a fair die roll. What is the fair price?
<details><summary>Show solution</summary>

$\frac{1+4+9+16+25+36}6=\frac{91}6=15.167$.
</details>

### Exercise 2 - Waiting for a head
A coin has $P(H)=\frac13$. Expected flips until the first head?
<details><summary>Show solution</summary>

Geometric: $\frac1p=3$.
</details>

### Exercise 3 - Heads before the tail
Expected number of heads before the first tail with a fair coin?
<details><summary>Show solution</summary>

The number of heads is geometric starting at $0$ with mean $\frac{1-p}p=1$ (or: first-step $E=\frac12(1+E)$, so $E=1$).
</details>

### Exercise 4 - Product of dice
Expected product of two independent fair dice?
<details><summary>Show solution</summary>

Independence gives $3.5\times3.5=12.25$.
</details>

### Exercise 5 - Rolls before a six
Roll a die until a $6$ appears. What is the expected sum of the non-six rolls?
<details><summary>Show solution</summary>

Expected number of non-six rolls $=5$ (geometric with $p=\frac16$ has mean $6$ rolls, one of them the six), each averaging $3$ given it is not a six. Total $15$.
</details>

### Exercise 6 - Maximum of uniforms
Expected maximum of four independent $U(0,1)$?
<details><summary>Show solution</summary>

$\frac n{n+1}=\frac45=0.8$.
</details>

### Exercise 7 - Both faces
Expected number of flips of a fair coin until both a head and a tail have appeared?
<details><summary>Show solution</summary>

The first flip is free; then the wait for the other face is geometric with mean $2$: total $3$.
</details>

### Exercise 8 - Break-even odds
A bet wins $2$ if you are right and loses $1$ if wrong. What probability makes it fair?
<details><summary>Show solution</summary>

$2p-(1-p)=0\Rightarrow p=\frac13$.
</details>

### Exercise 9 - Taking an offer
You believe fair value is $100.4$. The ask is $101$. What is the EV of buying one lot?
<details><summary>Show solution</summary>

$100.4-101=-0.6$ per unit: do not buy. You need a fair value above the ask, plus fees.
</details>

### Exercise 10 - Kelly fraction
An even-money bet wins with probability $0.55$. Kelly fraction and the growth rate per bet?
<details><summary>Show solution</summary>

$f^*=2p-1=0.1$; growth $0.55\ln1.1+0.45\ln0.9=0.00501$ per bet.
</details>

### Exercise 11 - Minimum of two dice
Expected minimum of two fair dice?
<details><summary>Show solution</summary>

$\mathbb E[\min]=7-\mathbb E[\max]=7-\frac{161}{36}=\frac{91}{36}=2.528$.
</details>

### Exercise 12 - Three heads
Expected number of fair flips to collect three heads (not necessarily consecutive)?
<details><summary>Show solution</summary>

Each head takes a geometric wait of mean $2$; by linearity $3\times2=6$.
</details>

### Exercise 13 - Empty bins
Ten balls are thrown into ten bins uniformly. Expected number of empty bins?
<details><summary>Show solution</summary>

Indicator per bin, $P(\text{empty})=(0.9)^{10}$, so $10\times0.3487=3.487$.
</details>

### Exercise 14 - Floor at one half
For $U\sim U(0,1)$ find $\mathbb E[\max(U,\tfrac12)]$.
<details><summary>Show solution</summary>

With probability $\frac12$ it is $0.5$; otherwise the average of $U\mid U>\frac12$ is $0.75$: $0.25+0.375=0.625$.
</details>

### Exercise 15 - Capped St. Petersburg
The bank can pay at most $2^{10}=1024$. What is the fair price?
<details><summary>Show solution</summary>

Each of the first $10$ outcomes contributes $1$, and the remaining probability $2^{-10}$ pays $1024$ (contributing $1$ more): $11$.
</details>

### Exercise 16 - Half-normal
For $Z\sim N(0,1)$ find $\mathbb E[\max(Z,0)]$.
<details><summary>Show solution</summary>

$\int_0^\infty z\,\varphi(z)\,dz=\varphi(0)=\frac1{\sqrt{2\pi}}=0.3989$.
</details>

### Exercise 17 - At-the-money call on a uniform
$S\sim U(80,120)$. Value of the payoff $(S-100)^+$?
<details><summary>Show solution</summary>

$P(S>100)=\frac12$ and the average gain given that is $10$: $\frac12\times10=5$.
</details>

### Exercise 18 - Aces in two cards
Two cards are drawn from a deck. Expected number of aces?
<details><summary>Show solution</summary>

Indicators: $2\times\frac4{52}=0.1538$ (dependence is irrelevant).
</details>

### Exercise 19 - Roulette
A \$1 bet on red in American roulette (18 red, 20 other pockets of 38) wins \$1 or loses \$1. Expected profit?
<details><summary>Show solution</summary>

$\frac{18}{38}-\frac{20}{38}=-\frac2{38}=-0.0526$ per dollar (a $5.26\%$ house edge).
</details>

### Exercise 20 - Distance between two dice
Expected $|X-Y|$ for two fair dice?
<details><summary>Show solution</summary>

Count by difference: $2\cdot\frac{5\cdot1+4\cdot2+3\cdot3+2\cdot4+1\cdot5}{36}=\frac{70}{36}=\frac{35}{18}=1.944$.
</details>

## What's next

You now have both the toolkit (Chapter 47) and the EV patterns. Combine them with game theory (Chapter 48) and keep drilling in the **[Probability Problem Bank](../problems.html)**: filter by "Market-Making and EV Games", use the hint ladder before looking at the answer, and say the pattern name out loud first.

## References

[1] Shreve, S. E. (2004). *Stochastic Calculus for Finance I: The Binomial Asset Pricing Model*. Springer Finance. Springer. <https://openlibrary.org/works/OL6037042W>

[2] Ferguson, T. S. (1989). Who Solved the Secretary Problem? *Statistical Science*, 4(3), 282-289. <https://doi.org/10.1214/ss/1177012493>

[3] Glosten, L. R., Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71-100. <https://doi.org/10.1016/0304-405X(85)90044-3>

[4] Howard, R. A. (1966). Information Value Theory. *IEEE Transactions on Systems Science and Cybernetics*, 2(1), 22-26. <https://doi.org/10.1109/TSSC.1966.300074>

[5] Kelly, J. L. (1956). A New Interpretation of Information Rate. *Bell System Technical Journal*, 35(4), 917-926. <https://doi.org/10.1002/j.1538-7305.1956.tb03809.x>

[6] Thorp, E. O. (2008). The Kelly criterion in blackjack, sports betting, and the stock market. In Zenios, S. A., Ziemba, W. T. (eds.), *Handbook of Asset and Liability Management, Volume 1*, pp. 385-428. North-Holland (Elsevier). <https://doi.org/10.1016/B978-044453248-0.50015-0>

[7] Bernoulli, D. (1954). Exposition of a new theory on the measurement of risk (translated by L. Sommer from the 1738 Latin original). *Econometrica*, 22(1), 23-36. <https://doi.org/10.2307/1909829>

[8] Cont, R., Stoikov, S., Talreja, R. (2010). A Stochastic Model for Order Book Dynamics. *Operations Research*, 58(3), 549-563. <https://doi.org/10.1287/opre.1090.0780>

[9] Blitzstein, J. K., Hwang, J. (2019). *Introduction to Probability*, 2nd ed. Chapman and Hall/CRC (Taylor & Francis). <https://openlibrary.org/works/OL21641468W>

[10] Mosteller, F. (1965). *Fifty Challenging Problems in Probability with Solutions*. Addison-Wesley (reprinted by Dover, 1987). <https://openlibrary.org/works/OL1248541W>

[11] Neller, T. W., Presser, C. G. M. (2004). Optimal Play of the Dice Game Pig. *The UMAP Journal*, 25(1), 25-47. <https://cs.gettysburg.edu/projects/pig/piglinks.html>

[12] Cox, J. C., Ross, S. A., Rubinstein, M. (1979). Option pricing: A simplified approach. *Journal of Financial Economics*, 7(3), 229-263. <https://doi.org/10.1016/0304-405X(79)90015-1>

[13] Harrison, J. M., Kreps, D. M. (1979). Martingales and arbitrage in multiperiod securities markets. *Journal of Economic Theory*, 20(3), 381-408. <https://doi.org/10.1016/0022-0531(79)90043-7>
