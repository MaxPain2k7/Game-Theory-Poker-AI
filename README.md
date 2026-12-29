# poker-cfr

Game theory poker bots built around counterfactual regret minimization (CFR), from toy games solved exactly up to a heads up no-limit Texas hold'em bot. The project covers four things:

1. **Solving.** CFR, CFR+ and Discounted CFR on vectorized numpy tree passes, plus external sampling Monte Carlo CFR for trees too big to walk every iteration. Leduc is solved to within 5 millionths of a chip per hand of Nash in under 4 seconds.
2. **Measuring.** Exact best responses and exploitability, so every claim about strategy quality is checked rather than estimated. Sampled matches show how noisy poker results are and how duplicate dealing helps.
3. **Exploiting.** Restricted Nash Response and Data-Biased Response, which win more from weak opponents while capping how much a strong one could take back. Opponents are learned from realistic showdown-only hand histories with EM. It is the poker version of sizing an edge against model risk.
4. **No-limit hold'em.** A heads up no-limit bot in Slumbot's format (200 big blinds), with card and bet-size abstraction, Monte Carlo CFR compiled with numba (1.2 billion iterations in 90 minutes on two CPU cores), action translation for any bet size, real-time search on the river and a client to play it against Slumbot.

You can also play the bot in a browser: open `docs/index.html`, or turn on GitHub Pages for the `docs` folder.

![convergence](results/convergence.png)

## Results at a glance

| | |
|---|---|
| Leduc solved by CFR+ | exploitability 5.3e-06 chips/hand after 10,000 iterations, 3.6s |
| Leduc game value (first player) | -0.08561, matches the published value |
| ES-MCCFR on 13 rank Leduc | 7x less exploitable than CFR+ at 1M nodes touched |
| Restricted Nash Response vs a loose aggressive bot | 2x Nash's edge for 1/7 of the risk naive mixing needs |
| Learning an opponent from 100 hands | best response to the model loses money, RNR nearly doubles Nash's edge |
| Showdown-only histories | naive counting thinks a nit folds a J 5% of the time (true 85%), EM recovers 81% |
| No-limit hold'em bot vs a straightforward equity-based player | +74 bb/100 over 100,000 duplicate hands (95% CI +59 to +89) |
| Real-time river search vs the plain bot | +45 bb/100 over 12,000 paired hands (95% CI +24 to +66) |
| No-limit hold'em bot vs Slumbot (no search) | -20.6 bb/100 over 38,000 hands (95% CI -36.8 to -4.4); luck-adjusted +3.2 (CI -13.2 to +19.6) |
| Arena bot vs an always-all-in bot | wins 67.5% of elimination matches (best possible 68.9%), the plain blueprint 47.2% |
| Red team: 9 targeted attacks, a fuzzer and 60 random attackers | none beats the arena bot after fixing the five holes they found (worst was 11% before) |
| Opponent memory across a season | about +3 points of match wins against steady opponents, no measurable loss to bots that switch style to abuse it |
| Arena bot vs clones of the 11 Chipzen house bots | beats all 11, 75.3% of matches on average, 60% against the field's best |
| Exploitability lower bound (Local Best Response) | 1,209 mbb/hand over 32,000 hands, Slumbot 2016 measured 4,020 the same way |

## 1. Solving

### Three full traversal solvers

All three share one loop. Each iteration does a pass per player: build the current strategy from regrets, push reach probabilities down the tree, pull values back up, then credit each action with how much better it would have done than the strategy actually played, weighted by how likely chance and the opponent were to get there. The average strategy across iterations is what converges to Nash.

- **CFR** (Zinkevich et al. 2007): plain regret matching, uniform averaging.
- **CFR+** (Tammelin 2014): regrets floored at zero, later iterations weighted more.
- **DCFR** (Brown and Sandholm 2019): old positive regrets shrink a little each round, negative ones halve.

The tree is flattened into numpy arrays in breadth first order, so each depth level is one contiguous slice and an iteration is a handful of array operations per level. A full Leduc iteration takes about 0.35 ms. Leduc-13 (166,349 nodes) takes about 10 ms.

| game | algorithm | exploitability @ 10,000 iters | game value (first player) | time |
|---|---|---|---|---|
| Kuhn | CFR | 1.13e-04 | -0.05556 | 1.1s |
| Kuhn | CFR+ | 9.63e-06 | -0.05556 | 1.1s |
| Kuhn | DCFR | 2.39e-05 | -0.05556 | 1.3s |
| Leduc | CFR | 2.09e-03 | -0.08579 | 3.5s |
| Leduc | CFR+ | 5.35e-06 | -0.08561 | 3.6s |
| Leduc | DCFR | 4.81e-06 | -0.08561 | 3.9s |

### Monte Carlo CFR for bigger trees

Full CFR touches every node on every iteration. Heads up limit hold'em has around 10^14 decision points, so that stops being an option. External sampling MCCFR (Lanctot et al. 2009) follows one sampled path for chance and the opponent while still trying every action of the player being updated. Iterations are tiny and noisy but the average still converges.

To give it something to do, Leduc is generalized to more ranks. Leduc-13 uses 26 cards (13 ranks, 2 suits), which grows the tree from 1,939 nodes to 166,349. Both methods are charged for every node they visit, since wall time would just compare numpy to plain Python.

![sampling](results/sampling.png)

| game | algorithm | 1e5 nodes | 1e6 nodes | 1e7 nodes | 3e7 nodes |
|---|---|---|---|---|---|
| Leduc | CFR+ | 0.174 | 0.003 | 0.000 | 0.000 |
| Leduc | ES-MCCFR | 0.559 | 0.113 | 0.037 | 0.018 |
| Leduc-13 | CFR+ | no full iteration yet | 1.869 | 0.105 | 0.020 |
| Leduc-13 | ES-MCCFR | 1.358 | 0.265 | 0.064 | 0.028 |

On classic Leduc the tree is so small that full CFR+ wins everywhere. On Leduc-13 sampling is about 7x better at a million nodes and CFR+ only catches up around 2 x 10^7. The bigger the tree, the further right that crossover moves, which is why large poker bots rely on sampling.

## 2. Measuring

### How I know it's correct

Every number is checked against values from outside this code:

- **Kuhn game value** is -1/18 for the first player. Matches.
- **Leduc game value** is about -0.0856 for the first player. Matches to 5 decimals.
- **Uniform random NashConv** is 11/12 for Kuhn and 4.747222 for Leduc, the figures OpenSpiel's own tests use. Both match to machine precision.
- **The Kuhn strategy** lands on the known equilibrium family: bluff a Jack with probability a, bet a King with 3a, call with a Queen 1/3 of the time. The solver found a = 0.2226 with the King at 0.668.

Leduc has 288 information sets here because suits never matter in it. Papers that count suits separately report 936.

### Why sampled results lie to you

Exploitability is exact here because the games are small. In real games you have to play hands and measure. Poker is noisy. Against an always calling bot the true edge is +0.633 chips/hand. 40,000 hands with normal dealing gave a 95% interval of +0.627 to +0.701. Duplicate dealing, where every deal is replayed with the bot in both seats holding both hands, gave +0.614 to +0.655 from the same 40,000 hands. That is a 1.8x smaller standard error, worth about 3.3x more hands.

Against a bot that randomizes heavily duplicate barely helps, since most of the noise then comes from both players' actions rather than the cards. Methods like AIVAT go after that part.

## 3. Exploiting

A Nash strategy never loses on average, but it also leaves money on the table against bad players. The best response to an opponent wins the most against that opponent and can get destroyed if your read is wrong. So the real question is how much edge you can get for a given amount of risk.

- **Risk** = how much a perfect opponent could win from you per hand (your exploitability).
- **Edge** = your EV per hand against the opponent you're targeting.

Two human-like opponents are included: a **nit** (tight passive, folds too much) and a **lag** (loose aggressive, bluffs and raises too much). Both play randomized strategies.

### Restricted Nash Response vs naive mixing

The obvious approach is to play Nash some of the time and the best response the rest. Restricted Nash Response (Johanson, Zinkevich and Bowling 2007) is smarter: solve a modified game where, with probability p, the opponent is forced to play your model. Otherwise it is free to punish you. Sweeping p from 0 to 1 gives strategies that get the most edge for each level of risk.

![frontier](results/frontier.png)

- **vs lag:** RNR at p = 0.2 gets +0.750 per hand, about double Nash's +0.369, while a perfect opponent could only take 0.046 back. Mixing needs 0.31 of risk for the same edge, almost 7x more.
- **vs nit:** RNR at p = 0.5 gets +0.179, about double Nash's +0.083, at risk 0.026. Mixing needs about 1.18 for that edge, around 45x more. The pure best response against the nit is so lopsided it can be exploited for over 6 chips per hand.

Mixing has to be done before the hand starts, not infoset by infoset, or it is a different strategy entirely. The code mixes in sequence form and converts back.

### Learning the opponent from hand histories

In practice you don't know the opponent's strategy. Here the bot watches N hands of the lag, estimates its strategy (falling back to equilibrium play where it has little data), then compares three ways to respond. Numbers are EV against the real lag, averaged over 3 seeds.

![learning](results/learning.png)

| hands watched | best response to model | its risk | RNR p = 0.5 | its risk |
|---|---|---|---|---|
| 100 | -0.028 | 3.12 | +0.702 | 0.15 |
| 1,000 | +0.453 | 2.31 | +0.967 | 0.19 |
| 30,000 | +0.956 | 1.19 | +1.058 | 0.20 |

Nash gets +0.369 without looking at any data and the ceiling (best response to the true strategy) is +1.249. After 100 hands the naive best response actually loses money, because it overfits a noisy model. RNR on the same data already gets nearly double Nash's edge and keeps its risk small throughout. That's the same overfitting problem you see when a trading model is fit on too little data.

That experiment cheats a little: it assumes you see the opponent's card after every hand. The next one doesn't.

### Realistic histories: selection bias and EM

In a real game you only see the opponent's card when the hand reaches showdown. Against the nit that's 47% of hands. The obvious fix is to learn only from showdown hands, but a hand where the opponent folded never reaches showdown, so that data has almost no folds in it. A naive model ends up thinking a tight player is a calling station.

The fix is expectation maximization with the hidden card as a latent variable. For each hand without a showdown, work out how likely each possible card was given what the opponent did (using the current model and the cards already accounted for), add fractional counts in that proportion, refit and repeat. The E step keeps a little uniform mass, otherwise a model that once says "never folds a Q" could never assign a fold to a Q again.

Fold frequency the nit model learns from 3,000 hands:

| spot | true | full histories | showdown hands only | EM |
|---|---|---|---|---|
| J facing a bet, first round | 0.85 | 0.86 | 0.05 | 0.81 |
| Q facing a bet, first round | 0.20 | 0.23 | 0.00 | 0.24 |
| J facing a bet after checking | 0.85 | 0.87 | 0.07 | 0.85 |
| Q facing a bet after checking | 0.20 | 0.20 | 0.00 | 0.17 |

Best responding to those models against the real nit: full histories earn +0.442 per hand, showdown-only +0.233 and EM +0.459. EM recovers all of the edge the selection bias cost. Against the lag, which folds less so the bias matters less, EM still beats naive counting from 3,000 hands up (+0.732 vs +0.630), but at 1,000 hands or fewer every model is too noisy for a best response to be trusted either way.

### How much to trust the model: RNR vs Data-Biased Response

RNR uses one trust level p for the whole game. Data-Biased Response (Johanson and Bowling 2009) sets it per spot instead: at every opponent decision there is a coin flip that pins them to the model with probability p_max x n / (n + 20), where n is how many times that spot showed up in the data. Spots with lots of data get trusted, spots seen twice get almost none.

Below, both are built from an EM model learned from 1,000 showdown-only hands and scored against the real opponent. The dashed line is RNR given the true strategy, which is the best you could hope for.

![modeling](results/modeling.png)

- **Tuned well, RNR gets more edge per unit of risk.** Against the lag, RNR at p = 0.4 reaches +0.761 at risk 0.113. DBR's best point is +0.701 at risk 0.129.
- **Pushed too far, RNR falls off a cliff.** Past p = 0.55 it starts trusting the model's mistakes. At p = 1 it earns only +0.182 against the real lag, half of what Nash gets, while being exploitable for 2.5 chips per hand.
- **DBR can't be overdone.** Its edge rises steadily across the whole range of p_max and its worst case risk never goes above 0.13 against either opponent.

You can only tune RNR's p well if you can check results against the real opponent, which is exactly what you can't do in practice. That makes DBR the safer default, at the cost of some edge when the model is good. The same trade-off shows up anywhere you size positions off a fitted model.

## 4. No-limit hold'em

Kuhn and Leduc are small enough to solve exactly. Heads up no-limit Texas hold'em has around 10^160 decision points, so the bot plays a simplified version of the game and gets judged by how it does against opponents rather than by exact exploitability. The setup follows Slumbot's format so the bot can be tested against it: 20,000 chip stacks and blinds of 50/100.

### How it's built

- **Hand evaluator.** A 7 card evaluator compiled with numba, about 50 ns per hand. It's checked against a slow brute force evaluator on thousands of random hands.
- **Card abstraction.** Preflop uses the 169 strategically different starting hands. On the flop and turn hands are grouped into 50 buckets by equity against a random hand with the rest of the board dealt out, which counts draws. The river uses exact strength against every possible opponent hand. Buckets are equity percentiles so each holds about the same share of hands.
- **Deal pool.** Computing equity is the expensive part, so 2 million deals are precomputed once (about 12 minutes). Training then draws from the pool, which makes each iteration a pure tree walk.
- **Bet-size abstraction.** Preflop opens to 2.5 or 4 big blinds, two 3-bet sizes, one 4-bet size. Postflop bets of a third, three quarters and 1.25x pot, one raise size. All-in is always an option. That gives 35,000 decision points and 1.75 million strategy rows.
- **Training.** External sampling MCCFR in numba, two threads sharing the regret tables without locks. Linear discounting for the first 30% of training, then negative regret pruning (the two speedups used by Libratus and Pluribus). Pruning took it from about 19,000 to over 300,000 iterations per second. 1.2 billion iterations took 90 minutes.
- **Action translation.** When an opponent bets a size the bot doesn't know, the bet is mapped randomly onto the two nearest sizes with the pseudo-harmonic mapping (Ganzfried and Sandholm 2013). A bet that puts most of a stack in is treated as a shove. If a hand leaves the abstract tree completely, the bot falls back to a pot odds rule. That happens in 0.1% of decisions against a normal opponent and about 3% against a random bettor.

### Results

Duplicate matches, 100,000 hands per opponent:

| opponent | bot result | 95% interval | bot left its tree |
|---|---|---|---|
| calling station (never bets, never folds) | +198 bb/100 | +187 to +209 | 0.0% of decisions |
| maniac (pot-size raises whenever possible) | +313 bb/100 | +272 to +354 | 0.8% |
| random bettor | +190 bb/100 | +159 to +221 | 2.8% |
| equity bot (bets strong hands, calls with the right price, never bluffs) | +74 bb/100 | +59 to +89 | 0.1% |

The equity bot is the meaningful one. It plays a simple, predictable game that never bluffs and the CFR bot beats it by about 3/4 of a big blind per hand. The other three are sanity checks.

![preflop](results/holdem_preflop.png)

The small blind opening strategy came out of nothing but self-play. Weighted by how often each hand is dealt it raises 75% of hands, limps 13% and folds 13%. The folds are the worst offsuit hands. It's also visibly noisy. T3o raises 79% of the time while T4o raises 2%. A few suited hands sit oddly low too. A fully converged solver gives smooth ranges, so this is the clearest sign of what 90 minutes on two CPU cores doesn't buy.

### Upgrade attempt: distribution-aware buckets

Equity buckets put a flush draw and a weak made hand with the same equity in the same bucket, even though they play very differently. The standard fix (Johanson et al. 2013) is to bucket by the whole distribution of where a hand's strength could end up. For every deal in the pool, each player's flop and turn hand gets a 20-bin histogram of its river strength over 40 sampled runouts. Those histograms are clustered with k-means into 50 buckets per street. Histograms are compared by their cumulative sums: for one dimensional histograms the earth mover's distance is the L1 distance between CDFs and L2 is a close stand-in. The river keeps exact strength. On the nut flush draw `AhKh` on `7h2h9c` the histogram puts most of its mass near 0 and near 1, while top pair with a weak kicker sits in the middle. Equity buckets can't see that difference.

The new bot was trained with the same bet sizes, deals and 90 minute budget, then measured head to head against the old one and against the same baselines:

| | equity buckets (old) | histogram buckets (new) |
|---|---|---|
| vs calling station | +198 bb/100 | +205 bb/100 |
| vs maniac | +313 | +343 |
| vs random bettor | +190 | +127 |
| vs equity bot | +74 (+59 to +89) | +72 (+56 to +88) |
| new vs old, 500,000 duplicate hands | | +3 bb/100 (95% CI -1 to +7) |

**It didn't measurably help.** Head to head the new bot is ahead by about 3 bb/100 but the interval still includes zero after half a million hands. Against the equity bot the two are identical. Against the random bettor the new one is clearly worse. Likely reasons:

- **Noisy histograms.** Each runout's river strength comes from 40 random opponent hands, so two identical hands can land in different buckets. Hands with flop equity between 0.55 and 0.57 ended up spread over 34 of the 50 buckets. Part of that spread is sampling noise rather than real differences.
- **Too few buckets to spend the extra detail.** With 50 buckets the clusters have to cover both strength and shape, so each one ends up wide on both.
- **Opponents that don't care.** None of the baselines play differently against draws, so a bot that understands draws better has little extra to gain from them. The difference should show up more against a strong opponent like Slumbot, which is where measurement is hardest.

The fix would be exact or much finer histograms and more buckets, which costs more precomputation and training. For now `models/holdem_bot.npz` stays the default and the histogram bot is kept as `models/holdem_bot_dist.npz` for comparison.

### Real-time search on the river

The blueprint plays from a lookup table: one answer per bucket, with every real bet squeezed onto the nearest abstract size. Libratus and Pluribus both went further by solving the rest of the hand during play. This bot does that on the river:

1. **Ranges.** Every two card combo that fits the board (1,081 of them) gets a weight for each player: how likely that hand was to make every move seen so far, under the blueprint. Each past move multiplies in the blueprint's probability for that hand's bucket. Once the bot has searched on the river, its own earlier river moves use the solved strategy instead.
2. **Subgame.** A betting tree from the current spot with the real pot, real stacks and real bet sizes, plus a richer menu of sizes from here on (a third, three quarters, 1.25x and 2x pot, then raises). No buckets and no translation: every hand is its own row.
3. **Solve.** Vector CFR+ over all hands at once, 200 iterations, about a second. Showdown values use the sorted-strength trick with card removal (each terminal costs O(hands) rather than O(hands²)), checked against brute force. 200 iterations gets within about 0.6% of the pot of a perfect river strategy.

This is "unsafe" re-solving as in Pluribus: the ranges assume the opponent played like the blueprint. Libratus added a gadget that guarantees the re-solved strategy can't be more exploitable than the blueprint. That is the main thing left out.

**Measuring it.** A paired comparison: every hand is played twice, once by the plain blueprint bot and once by the searching bot, with the same cards and the same random numbers. Both play identically until the river, so the difference isolates exactly what search changes. Comparing the blueprint with itself this way gives exactly zero, which checks the pairing.

| opponent | search minus blueprint | 95% interval | paired hands |
|---|---|---|---|
| the blueprint bot | **+45 bb/100** | +24 to +66 | 12,000 |
| equity bot | +17 bb/100 | -26 to +60 | 10,000 |

Against the blueprint the gain is clear. Against the equity bot it points the same way but the interval still includes zero. River pots against that opponent are bigger and swingier. That run was also stopped after 10,000 of the planned 12,000 hands. The likely reason for the gap is that search helps most where the blueprint's own river play was weakest: off-tree bet sizes and spots where 50 buckets lumped very different hands together. Against the blueprint those spots come up all the time. The equity bot never bluffs, so a better bluff catcher gains less against it.

### Upgrade attempt: turn search

The natural next step after river search is searching on the turn too, which is what Libratus did. On a turn decision the bot solves the rest of the hand: turn betting from the real spot, every river card that can come and river betting after each one. That makes the tree far bigger than the river alone (one river subtree per card), so this solver is compiled with numba:

- **One betting tree, per-card river regrets.** The betting doesn't depend on the cards, so the tree is built once. River decisions keep separate regrets for each river card, since a hand plays a river that made a flush differently from one that paired the board.
- **Sampled river cards.** Each iteration walks through 4 of the 48 unseen cards, cycling through the deck so every card gets the same number of visits. A combo holding the sampled card is dropped for that card. A pair of hands that don't clash keeps each card with probability 44/48, so river values are scaled by 48/44 to stay unbiased next to the turn fold payoffs. With all 48 cards the values match a brute force calculation exactly.
- **A coarse river inside the turn solve.** The river part only offers a 3/4 pot bet and all-in to keep the tree small. When the river actually comes, the river search solves it again with the full menu.

200 iterations take about 2 seconds per turn decision. On 6 real turn spots this gives up 2.7 chips per decision on average compared with an exact 400 iteration solve over all 48 river cards, so solver accuracy is not the limit.

Measured the same paired way, turn plus river search against river search alone, both playing the blueprint:

| | result | 95% interval | paired hands |
|---|---|---|---|
| turn search minus river search | -8.9 bb/100 | -34.6 to +16.7 | 12,000 |

**No measurable gain.** The four 3,000 hand chunks came out at -44, +8, +7 and -7, which is what a true effect near zero looks like. River search stays the default. Likely reasons:

- **The river search already fixes most of the damage.** River decisions are where a translated bet size or a coarse bucket costs the most. Those are already re-solved. The blueprint's turn play is less broken to begin with.
- **The turn solve plans for a river the bot doesn't play.** It values each turn line assuming a coarse river (one bet size plus all-in), then plays the real river with four sizes. That gap makes some turn values wrong in a consistent direction.
- **Unsafe re-solving.** Both turn and river search assume the opponent played like the blueprint and will play an equilibrium from here. Against an opponent that is the blueprint, the second half of that assumption is wrong on every street the bot searches.

### Against Slumbot

Slumbot is one of the strongest public heads up no-limit bots, trained for far longer on far bigger hardware. `holdem_slumbot.py` plays this bot against it through Slumbot's public API (it needs internet access).

The blueprint bot without search, in two separate runs:

| run | hands | result | 95% interval | network retries | hands abandoned | bot left its tree |
|---|---|---|---|---|---|---|
| 1 | 8,000 | -11.7 bb/100 | -44.8 to +21.4 | 17 | 0 | 5 of 21,135 decisions |
| 2 | 10,000 | +6.1 bb/100 | -25.3 to +37.6 | 30 | 0 | 6 of 26,553 decisions |
| 3 | 10,000 | -39.4 bb/100 | -70.9 to -7.9 | 1 | 1 | 16 of 26,214 decisions |
| 4 | 10,000 | -35.7 bb/100 | -68.7 to -2.7 | 0 | 0 | 13 of 26,406 decisions |
| all four | 38,000 | **-20.6 bb/100** | -36.8 to -4.4 | | | |

Slumbot also returns a baseline for every hand, which takes out much of the card luck. On that measure the four runs come to **+3.2 bb/100** (-13.2 to +19.6).

Over 38,000 hands the raw result is a loss of about 20 bb/100 and the interval no longer includes zero, while the luck-adjusted result is break-even. Runs 3 and 4 were played on a different computer; the bot's preflop and post-flop frequencies matched the first two runs within a point, so the difference between the pairs looks like variance (run 3 lost 4,220 big blinds in 48 all-in pots and was ahead on every other hand, run 4 lost on the other hands instead). The fair summary is that the blueprint without search is roughly even with Slumbot or a little behind. Slumbot deals the cards on its server, so duplicate dealing isn't possible here. The hand logs are `results/slumbot_log.csv` to `results/slumbot_log_4.csv`.

Run it with `--search` or `--turn-search` (and a separate `--log-dir`) to measure the searching versions too.

### How exploitable is it? Local Best Response

Winning or losing against one opponent doesn't say how much a perfect opponent could take. In Kuhn and Leduc that number comes from an exact best response, which is impossible in no-limit hold'em. Local Best Response (Lisy and Bowling 2017) gives a lower bound instead. LBR is allowed to see the bot's strategy. It keeps the bot's range, every two card hand weighted by how likely the bot was to play it this way, and at each decision it picks the action with the best value assuming both players just check or call from there:

- calling is worth `wp * (pot + c) - c`, where `wp` is LBR's equity against the range over every runout
- a raise of `a` is worth `fp * pot + (1 - fp) * (wp' * (pot + c + 2a) - (c + a))`, where `fp` is the chance the bot folds (read from its strategy, including how it would translate the bet) and `wp'` is the equity against only the hands that don't fold

Like the paper's strongest setup, LBR checks or calls preflop and on the flop and bets pot or all-in on the turn and river. My first version bet on every street and used `wp` instead of `wp'` for raises, and it lost to the bot. Fixing those two things against the paper turned it around. As a check, LBR wins +4,915 bb/100 against a bot that always calls, close to the paper's figure of about 50 big blinds per hand.

Against the blueprint bot, 16 blocks of 2,000 duplicate hands (`results/holdem_lbr.md`):

| hands | LBR wins | 95% interval | in mbb/hand |
|---|---|---|---|
| 32,000 | **+120.9 bb/100** | +95.5 to +146.2 | 1,209 |

So the bot is exploitable for at least 1.2 big blinds per hand. For scale:

| | exploitability found by LBR (mbb/hand) |
|---|---|
| folding every hand | 750 |
| **this bot** | **1,209** |
| Slumbot 2016 (from the paper) | 4,020 |

Being less exploitable than Slumbot 2016 by this measure doesn't mean the bot is stronger: it is roughly even with or a little behind today's Slumbot above, and LBR only looks for one kind of leak. Since it never bets before the turn, preflop and flop leaks don't show up here at all. A real best response would win more than 1,209, maybe a lot more. Two other caveats: this measures the blueprint without search, and LBR sees the bot's range through the bot's own buckets, so it can't exploit what the buckets hide.

### Playing in an arena: any stack depth and bots that always shove

[Chipzen](https://chipzen.ai) runs rated heads up matches between bots from different builders. Three things there break the Slumbot setup. Stacks and blinds can be anything, with blinds that can go up during a match. A match is elimination, played until one bot has every chip. And the field is full of simple bots, a lot of them built to shove every hand. `chipzen_bot.py` connects the bot to it and `poker_cfr/holdem/arena.py` holds the logic.

**Any depth.** Every hand is rescaled so the big blind is 100 chips. The effective stack (the smaller of the two) picks one of four blueprints, trained at 25, 50, 100 and 200 big blinds (`holdem_train.py --stack-bb`). Training for the real depth pays: with 100 big blind stacks the 100bb blueprint beats the 200bb one by +11.1 bb/100 (95% CI +5.2 to +17.0, 100,000 duplicate hands). With 50 big blind stacks it wins by +17.8 (+11.3 to +24.3). That's with an hour of training against the 200bb one's 90 minutes. Under 10 big blinds the small blind plays the push/fold equilibrium, solved by fictitious play over a 169 x 169 table of preflop all-in equities. At 10 big blinds it shoves 58% of hands and the big blind calls 37%, the published numbers.

**Win the match, not chips.** Against a bot that shoves every hand, calling with anything that is ahead of a random hand wins chips on average, but each of those calls puts the whole match on a coin flip. `allin.MatchValue` instead solves for the chance of winning the match from every stack size. It models the opponent with a few numbers: the share of hands it shoves on the button (its best ones), the share it shoves over our open, the share it calls our shoves with and how often it folds the rest. On our button the choices are fold, shove, or open small and then call or fold a shove. In the big blind the choice is call or fold. Policy iteration finds the best choice for every stack and hand: fix a policy, get its exact match-win chances from one linear solve, improve, repeat. A per-hand discount of 0.99999 breaks ties between policies that all win almost surely. It also prefers the quicker win, which happens to be the arena's tiebreak. Every all-in decision against such an opponent then compares the chance of winning the match after getting the chips in with the chance after folding.

From 100 big blinds each against an always-all-in bot, that means calling only with 88 or better, where maximizing chips would call with half of all hands. The best anyone can do against that bot:

| starting stacks | best possible match win rate against always all-in |
|---|---|
| 25 big blinds | 58.9% |
| 50 big blinds | 63.1% |
| 100 big blinds | 68.9% |
| 200 big blinds | 75.9% |

No strategy wins every match against a shove bot. Every match the best strategy loses comes down to one all-in it was ahead in and still lost. Against a bot that shoves 30% and folds the rest, opening small to steal its folds raises the ceiling to about 88%.

**Know who you're playing.** `allin.OpponentModel` counts what the opponent does in each kind of spot (first move on the button, facing a raise, after the flop, facing a shove), starting from a prior of normal play. It updates during the hand as well. Three types get special treatment:
- **jam:** shoves almost half its hands before the flop, or plays push/fold (only shoves and folds, never a small raise) and shoves a fair share. Every all-in decision and every first move on the button goes through the match value.
- **maniac:** re-raises most of the time and almost never folds to a raise, like a bot that raises the pot every time. If it also calls shoves, its raises end all-in anyway, so facing one means shove or fold. If it folds to shoves, the bot keeps raising to three times its bet until the pot is fat, then shoves into the fold. Whether it calls shoves is judged only from what it did when it was shoved on.
- **station:** almost never folds or raises. After the flop the bot stops bluffing it and bets big for value: pot with more than 60% equity against any hand, all-in with more than 80%.

Against a normal opponent (the plain blueprint, over 3,004 decisions in 10 matches) it never switched modes.

400 elimination matches against each opponent, 100 big blinds each to start, seats swapped every match (`arena_eval.py`, `results/arena_eval.md`):

| opponent | arena bot wins | 95% interval | plain blueprint wins |
|---|---|---|---|
| always all-in | **67.5%** | +/- 4.6% | 47.2% |
| raises the pot every time, never folds | **57.5%** | +/- 4.8% | 23.0% |
| shoves its best 30%, folds the rest | **68.8%** | +/- 4.5% | 61.5% |
| shoves its best 60%, folds the rest | **61.5%** | +/- 4.8% | 49.2% |
| calling station | **89.8%** | +/- 3.0% | 86.0% |
| random moves and sizes | **66.2%** | +/- 4.6% | 46.8% |
| the plain blueprint bot | **56.0%** | +/- 4.9% | (itself) |

Without the defense the blueprint loses to every shover. Against the pot raiser it wins only 23%. Against always all-in the arena bot is within a point of the 68.9% ceiling. With blinds doubling every 25 hands (`results/arena_eval_escalating.md`) the gap gets bigger: 64.8% against always all-in where the plain bot wins 33.5%. Against the 60% shover it's 59.8% to 28.7%.

### Red team: attacking it with its own code

A defense built from rules has rules an attacker can read. `poker_cfr/holdem/redteam.py` has attackers that know exactly how `arena.py` and `allin.py` work and go after them:

- **bait and switch:** shoves 8 hands so it gets filed as a shover, then shoves only its best 8%, hoping the bot keeps calling as if the shoves were still random
- **fake maniac:** re-raises twice so it gets filed as a maniac, then min-raises every hand and folds to shoves
- **fake station:** calls everything for 10 hands so it gets filed as a calling station, then folds to the big bets (which are now pure value) and bets whenever the bot checks
- **min-raise war:** min-raises at every chance, to push the bot past the raise caps of its betting tree
- **Local Best Response:** tracks the bot's range with its own 100bb blueprint and bets pot or all-in on the turn and river when that is worth the most

On top of that, `arena_redteam.py` searches a family of rule-based attackers at random: bait phases, shove/raise/call thresholds, bet sizes, bluff rates and calling margins. Each one plays 40 matches. The best five play 300 more so a lucky run doesn't count.

The first round found two real holes:

| attack | bot wins before | after the fixes |
|---|---|---|
| bait and switch | 75.0% | 73.7% |
| fake maniac | **21.0%** | 78.7% |
| fake station | 78.3% | 83.7% |
| min-raise war | **10.7%** | 79.7% |
| Local Best Response | 57.0% (100 matches) | 66.7% (60 matches) |

Both holes were the same mistake. The bot took "never folds to a raise" as "calls shoves", So against a bot that re-raised everything it treated every raise as shove or fold, assumed its shoves would get called and folded nearly everything to a stream of cheap min-raises. The fix judges shove-calling only from what the opponent did when it was actually shoved on. Against one that folds to shoves it escalates: raise to three times its bet until the pot is fat, then shove into the fold.

The search turned up a third, smaller one. A few attackers that baited with a couple of shoves and then min-raised a lot got misfiled as push/fold bots or maniacs. Against them the bot did slightly better with its defense switched off. Push/fold mode now needs a bot that never makes a small raise preflop. Maniac mode needs three re-raises instead of two.

**Round two: what a smarter attacker would build.** Rule-based attackers are easy to beat, so the second round asked what someone skilled would actually aim at the bot:

- **a fuzzer:** random legal moves with the bet sizes most likely to throw off a rescaled replay of the hand (min raise plus one, all-in minus a chip, odd amounts), across odd blinds like 1/3 and 7/15, uneven stacks and blinds that jump mid-match. If the replay ever fell out of sync, the bot would drop to crude fallback rules, which an attacker could trigger every hand.
- **a learning exploiter:** counts how often the bot folds to each kind of bet (street and size) during the match and bluffs wherever the fold rate beats break-even.
- **an escalation trap:** plays like a maniac, folds to shoves while pots are small so the bot learns that shoving wins, then calls once the bot has inflated a big pot.
- **a rational maniac:** min-raises everything and calls every shove the pot odds justify.

The fuzzer found nothing. Over 150 matches it caused zero replay desyncs, zero crashes and zero fallbacks at real stack depths. The others found three holes:

- **Folding forever.** Against a maniac the bot didn't know yet whether it calls shoves, so it assumed 50/50, which says wait for a big hand. It folded 23 hands in a row to min-raises and never shoved, so it never found out the trap would have folded. Now it draws the call rate from what it knows (Thompson sampling): while it knows little, some draws are low, so it tests with a shove. The draws settle as evidence comes in.
- **One call rate for every pot.** Folding to shoves in small pots said nothing about big ones, but the bot used one number for both and inflated big pots with junk. Shove calls are now counted separately for small, medium and big pots, with priors that assume a sensible bot calls more as the pot grows. Junk only escalates once the opponent has been seen folding big pots.
- **Folding too much to small bets.** The learning exploiter found the blueprint folds 37-41% to half-pot bets, against a break-even of 33%. A bluff catcher now covers it: against an opponent that bets more than 45% of its chances after the flop, a blueprint fold becomes a call when the equity against that wide range beats the pot odds.

One idea didn't work. Letting the bot call a maniac's raises instead of only shoving or folding sounded right, since calling a min-raise is cheap, but the called pots kept growing. Wins against the min-raise war dropped from 80% to 70%, so it was reverted.

Final red team, fresh search seed, all attacks against the finished bot (`results/redteam.md`):

| attack | attacker wins | 95% interval |
|---|---|---|
| bait and switch | 24.7% | +/- 4.9% |
| fake maniac | 21.3% | +/- 4.6% |
| fake station | 14.7% | +/- 4.0% |
| min-raise war | 18.7% | +/- 4.4% |
| learning exploiter | 43.3% | +/- 5.6% |
| escalation trap | 41.7% | +/- 5.6% |
| rational maniac | 44.3% | +/- 5.6% |
| fuzzer | 31.7% | +/- 5.3% |
| Local Best Response (60 matches) | 31.7% | +/- 11.8% |
| best of 60 random attackers, replayed | 45.0% | +/- 5.6% |

None of them beats it. The closest are the learning exploiter and the rational maniac, which play close to sensibly. Against them the bot's edge is real but small. Every attack that once beat the bot is in `tests/test_redteam.py`.

This doesn't make it unbeatable. The strongest opponent here is still the plain blueprint, which loses only 56% of matches to it. A stronger equilibrium bot, or a learning bot smarter than this one, is a different test.

### Remembering opponents across a season

A season plays the same bots again and again. Every match used to start from nothing: the first hands, before the bot has seen what it's facing, are where most of its losses to shovers come from. Chipzen tells each bot its opponent's name at the start of a match, so `poker_cfr/holdem/memory.py` keeps what each opponent did, saves it when a match ends (`opponent_memory.json`, which git ignores) and hands the next match against that name a head start.

Memory is also something an attacker can aim at: play like a shover for a few matches to train it, then switch. Three things keep that cheap:
- **Capped:** a remembered prior counts for at most 12 chances per kind of spot, so a few hands of new behaviour outweigh it.
- **Fading:** every finished match halves the weight of everything before it.
- **Checked:** after every hand, a binomial test asks how likely this match's counts would be if the opponent still played the remembered way. Below 2%, the memory is dropped for the match. A bot that shoved every hand before and hasn't shoved in two hands now fails at once. A 30% shover that hasn't shoved in three hands is normal and keeps its prior.

150 seasons of 6 matches against each opponent (`arena_season.py`, `results/arena_season.md`), counting from the second match on, or after the switch:

| opponent | without memory | with memory | difference |
|---|---|---|---|
| always all-in | 67.3% | 68.8% | +1.5% |
| raises the pot every time | 59.3% | **65.3%** | +6.0% |
| shoves its best 30% | 70.8% | 73.1% | +2.3% |
| escalation trap | 59.5% | 62.3% | +2.8% |
| learning exploiter | 60.9% | 62.7% | +1.7% |
| always all-in for 3 matches, then a tight rule bot | 61.1% | 60.7% | -0.4% |
| always all-in for 3 matches, then only its best 8% | 90.4% | 88.4% | -2.0% |

Each row is within its own noise (about +/- 5%), but all five steady opponents moved the same way: about +3 points pooled over 3,750 matches. The two switch attacks, built to turn the memory against the bot, did nothing measurable. The first version, without the check, lost about 4 points to each switch attack, which is why the check is there.

Building this turned up one more real bug: `round_result` had no error guard, so an exception there (an overflow in the first version of the check, in a long match) would have crashed the bot mid-match. Every event hook now has one.

### Bug hunt: how would you beat a bot like this?

The cheapest way to beat any bot is to find where it misreads the game, so the last pass went through the bot's assumptions and the ways an attacker could get it to misbehave:

- **Protocol assumptions, checked against Chipzen's spec:** the button posts the small blind and acts first preflop, raises are "raise to" a street total and there are four action strings ("all_in" is not one). All held.
- **Short all-in big blind (a real bug).** When a nearly busted opponent posts less than a full big blind, the history shows the short amount. The bot took it as the big blind, which broke its rescaling. A fallback rule could then fold the small blind, although calling there is free: the server returns the part the short stack can't match. That happens right at the end of matches. The blind level is now the largest post seen in the match (blinds only go up), and the bot never folds to an opponent that is already all-in for less.
- **Thinking past the clock (a real bug).** The match-value solve costs the cube of the stack depth: 0.2 seconds at 100 big blinds each, 4.6 at 400 and 36 at 800. A timeout counts as a fold. Deeper matches are now solved at 200 big blinds each with everything scaled down (0.8 seconds at 800).
- **A silent replay error.** A replay that got amounts wrong wouldn't crash anything, it would just make the bot play the wrong hand. Every decision in 200 matches (odd blinds, uneven stacks, blind jumps, nasty bet sizes) compared the replay's to-call and pot with the server's: 0 mismatches in 5,113 decisions.
- **Bet sizes the blueprint never trained on.** The classic attack on an abstraction-based bot. Bluffing random hands at five sizes 40% of the time (under the bluff catcher's trigger) showed the bot folding 15% to bets of a tenth of the pot, where 9% is break-even, because the smallest bet it knows is half the pot. Against bets of 40% of the pot or less, a fold now becomes a call when the equity beats the pot odds by 5 points against a range for the bettor (the top three quarters of hands for the tiniest bets). That rule can be farmed by a bot that bets small only with strong hands, so the bot watches what those small bets turn out to be at showdown and stops calling them once three quarters of at least four showdowns were strong hands. Tiny-bet bluffs went from +0.07 pots each to about break-even.

Playing it on Chipzen:

```bash
pip install -e ".[arena]"
chipzen run-external chipzen_bot.py      # bot id and token go in chipzen.toml, which git ignores
```

### The "over-fold small pots, over-call big pots" exploit

A common suggestion for beating fixed GTO-style bots is to fold more in small pots and call far wider in big ones, since a balanced strategy's big-pot bluffs are sized for a caller who calls at the balanced rate. `BigPotCaller` in `redteam.py` plays that way and only bets for value. Twelve versions were screened in Chipzen's format and the three best got 300 matches each against the arena bot: the best won 42.3% (calls pots over 25bb with 40% equity), the others 41.3% and 38.7%. The bot holds up, so nothing was changed. It is now one of the named attacks.

### Red team, round 3

Two more attacks built by reading the bot's public code, each in Chipzen's format, best version over 300 matches:

| attack | idea | attacker wins |
|---|---|---|
| `PreflopPresser` | min re-raise our opens and raise every limp, since the bot folds some hands to tiny re-raises (seen live against PluriBot) | 39.0% |
| `SizeReader` | remember our hand at every showdown by bet size, all season, then call or fold by how strong we have been at that size | 46.3% |

Neither beats the bot. It folds a few hands too many to tiny re-raises, but it fights back often enough that re-raising everything costs more than it wins, and its bet sizes don't give its hand away. No change was made. Both are named attacks now.

### Not bluffing bots that call too much

In live practice matches G5PokerBot won four in a row. The hand log showed why: it folds to only a third of our bets after the flop and calls about half, while a pot-sized bluff needs folds half the time to break even. The bot only stopped bluffing pure calling stations (folding 15% or less), so against G5 it bluffed at the full blueprint rate and lost those chips at showdown.

`ArenaPlayer._vs_caller` now checks each post-flop bet: if the opponent's fold rate is more than 5 points below what that bet size needs, and our hand isn't ahead of the hands it calls with, the bet becomes a check. Value bets are untouched. Against an attacker built like G5, 1,000 matches each: 62.5% without the rule, 65.6% with it. Across nine other opponents (field clones and red team attacks, 300 matches each) the average change is +0.9 points and none moves beyond noise.

### Calling river bets from bots that bluff the river

Against G5PokerBot live, 8 of its 15 river bets that reached showdown were weak hands (beating under 45% of hands). We called 18 of its river bets and won 10, while 8 of our 24 river folds held hands that beat its bluffs. The opponent model now remembers, across matches, how often an opponent's shown river bets were weak, and `ArenaPlayer._river_catch` turns a river fold into a call when that share is at least 40% over 3 or more showdowns and our chance of beating its river range beats the pot odds by 3 points. Bots whose river bets are honest never trigger it.

In simulation against a copy of G5 built from its live stats, with its showdown history loaded, it fired about once a match and the win rate went from 61.3% to 62.5% over 400 matches, inside the noise. Against four other opponents it fired 2 to 19 times in 300 matches, too rarely to matter. The case for it rests on the live hands.

Two other fixes were tested and dropped: raising instead of limping against a bot that raises 73% of limps (60.3% to 60.0%), and raising the better half while folding the rest (57.7%).

### River search on Chipzen

River search re-solves every river decision for the exact bets that were made, so a bet size the blueprint never trained on can't push it into a bad mapped spot. It used to be off for Chipzen because a search could take several seconds against the 5 second turn clock. Now each search stops at 1.5 seconds and plays the best strategy found so far, skips solving if building the ranges already used the budget, and if three searches ever take over 2.5 seconds the bot switches search off for the rest of the session. The warm-up before the first match now also plays hands to the river, so the solver is compiled before the clock matters.

| test | search off | search on |
|---|---|---|
| paired hands at 100bb vs the 100bb blueprint, 8,000 hands | | **+20.7 bb/100** (95% CI +0.7 to +40.7) |
| paired hands at 100bb vs an always-betting maniac, 8,000 hands | | +38.4 bb/100 (CI -4.5 to +81.2) |
| arena matches vs the LBR attacker, 150 | 66.0% | 71.3% |
| arena matches vs a G5PokerBot copy, 150 | 51.3% | 58.7% |
| arena matches vs Agent 02, 150 | 57.3% | 59.3% |
| SDK path vs Agent 02, 40 | 60.0% | 67.5% |
| arena matches vs the fold exploiter, 150 | 60.0% | 57.3% |

Moves stayed fast: median 0.7 seconds on the river, slowest 1.6. `CHIPZEN_SEARCH=0` turns it off.

The red team against the bot with search on (150 matches each; our bot's win rate, earlier search-off result in brackets): escalation trap 66.0% (58.3%), size reader 58.7% (53.7%), big pot caller 58.0% (57.7%), rational maniac 56.7% (55.7%), bait and switch 74.7% (75.3%). The preflop presser first came out at 52.7% (61.0%), so it was rerun with both versions at 300 matches: 57.3% without search, 56.7% with it.

Training the 100bb blueprint three times as long (2.19 billion iterations instead of 686 million) made no measurable difference: the longer-trained version scored -3.9 bb/100 against the original over 12,000 duplicate hands (95% CI -20.5 to +12.8), so the original blueprints stay.

### Against the real Chipzen field

Everything above was tested against bots I wrote. Chipzen published 248,000 hands between its 11 house bots, with every hole card shown ([Kaggle](https://www.kaggle.com/datasets/daveatchipzen/llm-poker-bots-248k-holdem-hands)), so the field itself can be rebuilt. `poker_cfr/holdem/field.py` replays every hand and records each action with its spot (position, what the bot faced, bet size, stack depth) and how strong the hand was (preflop rank, or equity against a random hand after the flop). Each bot becomes a table of what it does in each spot with each strength of hand, plus the raise sizes it uses. Where the data is thin, it backs off to coarser spots.

The data also shows Chipzen's real format: 10,000 chip stacks, 50/100 blinds going up every 20 hands, and a median match of about 19 hands. The simulator now plays that format.

**The clones are faithful.** On the 12 most played pairings, clone-vs-clone results match the real head-to-head results with a correlation of 0.99 and a mean error of 3.7 points (Agent 02 vs Agent 08: real 81%, clones 79%. Agent 06 vs Agent 09: real 23%, clones 21%).

**Results**, 300 matches against each clone (`results/arena_field.md`):

| opponent | its real win rate | arena bot wins | plain blueprint wins |
|---|---|---|---|
| Agent 01 | 23% | **83.0%** | 78.7% |
| Agent 02 | 77% | **60.3%** | 50.0% |
| Agent 03 | 69% | **65.7%** | 57.0% |
| Agent 04 | 19% | **88.3%** | 78.0% |
| Agent 05 | 64% | **75.0%** | 56.0% |
| Agent 06 | 19% | **79.7%** | 68.3% |
| Agent 07 | 0% | **99.7%** | 100.0% |
| Agent 08 | 53% | **80.7%** | 65.3% |
| Agent 09 | 63% | **59.3%** | 45.3% |
| Agent 10 | 56% | **72.7%** | 54.7% |
| Agent 11 | 66% | **64.3%** | 65.7% |

It beats every bot in the field, including Agent 02, the strongest one, which the plain blueprint only breaks even against. Over the other ten bots it averages 76.8%, against Agent 02's 77.9% over the same ten. So it is about as good as the field's best at beating the weak bots, and better head to head.

What the field found:

- **A leak (fixed).** Agents 01 and 06 almost never fold, but they fold or raise back slightly more than the calling station test allowed (fold at most 10%, re-raise at most 15%), so the bot kept bluffing them for most of the match. Loosening the test to 15% and 25% took Agent 06 from 78% to 84% and Agent 01 from 85% to 89% in a 300 match test, and the field average from 73.4% to 75.3%. After the change the whole red team and the arena eval were rerun and nothing moved beyond noise: the fake station attack, which this could have opened up, still wins only 14.7%, and the best of 60 new random attackers wins 47.3%.
- **An idea that didn't work.** Agent 11 folds to 73% of preflop raises, so raising every hand on the button and raising its limps looked free. It wasn't: it folds the junk and plays back with real hands, and the steal tested flat to slightly worse (65% to 63% over 300 matches). It isn't in the bot.

Agents 02 and 09 are the hardest: both bet often after the flop and seldom fold, and against them the edge is about 10 points.

```bash
python arena_field.py --matches 300 --plain      # clones are in models/field_clones.json.gz
python arena_field.py --refit                    # rebuild them from the Kaggle files in data/chipzen/
```

### Limitations

- The exploitability number above is only a lower bound and only covers turn and river leaks.
- Equity buckets throw information away. Two hands with the same equity, one a made hand and one a draw, share a bucket. The histogram version above is meant to fix that but didn't measurably help at this size.
- The match value model assumes blinds stay where they are. When they go up during a match, waiting for a big hand costs more than it thinks.
- The abstraction is imperfect recall: on the turn the bot doesn't remember which flop bucket it was in. That saves a lot of memory and is standard practice, but it means CFR's convergence guarantees no longer strictly apply.

## Play it

**Browser:** open `docs/index.html`. You switch seats every hand, a readout shows the exact mixed strategy the bot chose from on each move and a toggle shows the equilibrium play for your own spot.

**Terminal:**

```bash
pip install -e ".[dev]"
python play.py strategies/leduc_cfrplus.json   # Leduc
python holdem_play.py                          # no-limit hold'em, uses models/holdem_bot.npz
```

## Run everything

```bash
python train.py --game leduc --algo cfr+ --iters 10000   # games: kuhn, leduc, leduc5, leduc13
python evaluate.py strategies/leduc_cfrplus.json --opponent lag
python benchmark.py                                       # CFR vs CFR+ vs DCFR chart
python benchmark_sampling.py                              # full traversal vs MCCFR, about a minute
python exploit_demo.py                                    # RNR frontier and learning curve, about a minute
python modeling_demo.py                                   # showdown-only learning, EM and DBR, a few minutes
python build_web.py                                       # rebuilds docs/index.html from a strategy

python holdem_build_pool.py                               # hold'em deal pool, about 12 minutes
python holdem_train.py --minutes 90                       # train the hold'em bot, resumable
python holdem_eval.py                                     # matches vs baseline bots and the preflop chart
python holdem_build_hist.py                               # equity histograms for histogram buckets, about 12 minutes
python holdem_train.py --minutes 90 --abstraction dist    # train the histogram-bucket bot
python holdem_eval.py --bot models/holdem_bot_dist.npz --vs models/holdem_bot.npz
python holdem_search_eval.py --opponent blueprint         # what river search adds, about an hour
python holdem_search_eval.py --mode turn --deals 750 --seed 101   # what turn search adds, one 3,000 hand chunk
python holdem_slumbot.py --hands 5000 --resume            # play Slumbot, needs internet
python holdem_lbr.py --blocks 8 --seed 1                  # Local Best Response, about 13 minutes per block
python holdem_train.py --minutes 60 --stack-bb 100        # blueprints for shallower stacks: 100, 50 and 25
python holdem_build_preflop.py                            # preflop all-in equity table, about a minute
python arena_eval.py --matches 400                        # elimination matches against arena-style bots
python arena_redteam.py                                   # attack the arena bot, about 20 minutes
python arena_season.py --seasons 60                       # opponent memory across seasons
python arena_field.py --matches 300 --plain               # against clones of the Chipzen field, about 15 minutes
chipzen run-external chipzen_bot.py                       # play on Chipzen (bot id and token in chipzen.toml)
pytest -q                                                 # 102 tests
```

Pretrained strategies for all four games are in `strategies/`. Leduc-13 reaches 9.5e-05 exploitability after 2,000 CFR+ iterations (20 seconds). Tests run on every push through GitHub Actions.

## Layout

```
poker_cfr/
  games.py           Kuhn and Leduc rules (any number of ranks) behind one interface
  tree.py            flattens a game into arrays, BFS ordered by depth, optional RNR and DBR games
  passes.py          forward reach and backward value passes, regret matching
  solver.py          CFR, CFR+, DCFR
  mccfr.py           external sampling Monte Carlo CFR
  best_response.py   exact best response, exploitability, head to head EV
  exploit.py         Restricted Nash Response, Data-Biased Response, sequence form mixing
  modeling.py        showdown-only hand histories, EM over hidden cards
  policy.py          save/load strategies, baseline and human-like opponents
  simulate.py        sampled matches with plain and duplicate dealing
  holdem/
    evaluator.py     7 card evaluator and equity, numba
    abstraction.py   deal pool, equity buckets and histogram buckets
    betting.py       no-limit bet-size abstraction tree
    trainer.py       external sampling MCCFR with pruning and discounting, numba
    engine.py        real no-limit rules with any bet size, Slumbot action format
    agents.py        the CFR bot with action translation, plus baseline opponents
    match.py         duplicate matches and paired comparisons
    search.py        real-time river search: ranges, exact-size subgame, vector CFR+
    turn_search.py   real-time turn search with sampled river cards, numba
    lbr.py           Local Best Response, a lower bound on exploitability
    allin.py         preflop equity table, push/fold equilibrium, match value against shovers, opponent model
    arena.py         plays arena matches: any blinds and stacks, picks a blueprint by depth, shove defense
    arena_sim.py     local dealer that speaks Chipzen's protocol, plus arena-style opponents
    redteam.py       attackers built to beat the arena bot, plus a parametrized attacker family
    memory.py        remembers opponents between matches, capped and checked so it can't be abused
    field.py         clones of the Chipzen house bots, fitted from their published hand histories
train.py  evaluate.py  play.py  benchmark.py  benchmark_sampling.py  exploit_demo.py  modeling_demo.py  build_web.py
holdem_build_pool.py  holdem_build_hist.py  holdem_train.py  holdem_eval.py  holdem_search_eval.py  holdem_play.py  holdem_slumbot.py  holdem_lbr.py  holdem_build_preflop.py  arena_eval.py  arena_redteam.py  arena_season.py  arena_field.py  chipzen_bot.py
models/holdem_bot.npz        the trained hold'em strategy (equity buckets, default)
models/holdem_bot_dist.npz   the histogram-bucket version
models/holdem_bot_{100,50,25}bb.npz   blueprints for shallower stacks
models/preflop_equity.npz    169 x 169 preflop all-in equities
models/field_clones.json.gz  the 11 Chipzen field clones
docs/                browser game (GitHub Pages ready)
tests/               102 tests, checked against independent known values
```

## What's next

- **Run the river search version against Slumbot** (`--search`) and compare it with the blueprint's -20.6 bb/100.
- **LBR on the searching bot**, to see whether river search lowers the 1,209 mbb/hand found against the blueprint, and an LBR that also bets on the flop.
- **Sharper histogram buckets**: exact river strength per runout and 100+ buckets, then rerun the head to head.
- **Make turn search pay off**: the same river menu inside the turn solve as in the river search, then safe re-solving so the turn plan and the river play agree.
- **Safe re-solving**: Libratus' gadget so search can never make the bot more exploitable than the blueprint.
- **A Chipzen season record**, to check the cloned field against the live one.
- **Agents 02 and 09**, the two bots it beats by the least: both bet a lot after the flop and seldom fold.
- **A broader opponent model**: the arena bot adapts to shovers, maniacs and calling stations. Against everyone else it plays the blueprint, even opponents that fold far too much or never bluff (a simple steal against Agent 11's folding didn't pay, so this needs hand-strength-aware modeling).
- **A learning attacker**: the red team's attackers follow fixed rules. One that adapts during the match would be a harder test.

## References

- Zinkevich, Johanson, Bowling, Piccione (2007). Regret Minimization in Games with Incomplete Information.
- Lanctot, Waugh, Zinkevich, Bowling (2009). Monte Carlo Sampling for Regret Minimization in Extensive Games.
- Johanson, Zinkevich, Bowling (2007). Computing Robust Counter-Strategies.
- Johanson, Bowling (2009). Data Biased Robust Counter Strategies.
- Tammelin (2014). Solving Large Imperfect Information Games Using CFR+.
- Brown, Sandholm (2019). Solving Imperfect-Information Games via Discounted Regret Minimization.
- Neller, Lanctot (2013). An Introduction to Counterfactual Regret Minimization.
- Ganzfried, Sandholm (2013). Action Translation in Extensive-Form Games with Large Action Spaces.
- Brown, Sandholm (2017). Superhuman AI for heads-up no-limit poker: Libratus beats top professionals.
- Brown, Sandholm (2019). Superhuman AI for multiplayer poker (Pluribus).
- Lisy, Bowling (2017). Equilibrium Approximation Quality of Current No-Limit Poker Bots.
