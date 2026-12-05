# Is there one best move? The formal results

## Setup

Sevens is a finite extensive-form game with chance (the deal), imperfect information and perfect recall.
Each player's payoff is 1 if they go out first and 0 otherwise.
The play-if-able rule means that, when all cards are dealt, some player always has a legal card. So every game ends with exactly one winner, and payoffs always sum to 1 (the game is *constant-sum*).

Notation:

- σ = (σ_1, …, σ_n) is a profile of behavioural strategies.
- For an infoset I of player i, π_i^σ(I) is player i's own contribution to the probability of reaching I. Under perfect recall this is the same for every history in I.
- π_{-i}^σ(I) is the contribution from chance and the other players, summed over the histories in I.
- Q*_{σ_{-i}}(I, a) is player i's expected payoff, counterfactually weighted by π_{-i}^σ, from playing a at I and then best-responding to σ_{-i}. These are the values the solver's `stats` command records (QBR).

**Definition.** Action a is *clearly best at I under σ* if π_{-i}^σ(I) > 0 and a is the unique maximiser of Q*_{σ_{-i}}(I, ·).

**Lemma 0 (best responses play best moves where they can arrive).** Let σ_i be a best response to σ_{-i}, and let π_i^σ(I) · π_{-i}^σ(I) > 0. Then σ_i(I) puts all its probability on argmax_a Q*_{σ_{-i}}(I, a).

*Proof.* Suppose σ_i puts mass on a non-maximising action. Change σ_i at I and below to the best-response continuation. Player i's payoff rises by π_i^σ(I) times the difference between max_a Q* and the current counterfactual value at I. That difference is positive, so σ_i was not a best response. ∎

## Theorem 1: with two players, imperfect information never creates ambiguity

**Theorem 1.** In a finite two-player constant-sum game with perfect recall, let σ and σ' be Nash equilibria. Suppose a is clearly best at an infoset I of player i under σ, and π_i^{σ'}(I) > 0. Then σ'_i plays a at I with probability 1.

So if a clearly best move exists in one equilibrium, every equilibrium that can arrive at that infoset plays it. Different equilibria can never have different clearly-best moves there.

*Proof.*

1. In a two-player constant-sum game, every equilibrium strategy is a maxmin strategy. So equilibria are interchangeable, and (σ'_i, σ_{-i}) is also a Nash equilibrium.
2. Under (σ'_i, σ_{-i}), the reach probability of I factorises by perfect recall into π_i^{σ'}(I) · π_{-i}^σ(I). Both factors are positive.
3. By Lemma 0, σ'_i(I) is supported on argmax Q*_{σ_{-i}}(I, ·), which is {a}. ∎

**What this means.** Hidden cards alone, with any amount of uncertainty, cannot make "the best move" depend on which equilibrium is played. Whenever multiplicity shows up, it comes from there being more than two players.

## Theorem 2: with four players, the strict claim is false

**Theorem 2.** The 4-player, 12-card Sevens game (3 ranks per suit) has two Nash equilibria E0 and E1, and an infoset where they have different clearly-best moves.

*Proof (computer-verified).*

1. Both profiles were checked with an exact best-response computation over every possible deal. No approximation or sampling was involved.
2. Every player's best-response gain is exactly 0: computed by the solver, then confirmed in exact rational arithmetic by an independent engine (`experiments/exact_verify.py`). So both are equilibria.
3. The values differ: E0 gives 0.667489 0.202229 0.110022 0.020260, and E1 gives 0.657294 0.207251 0.115195 0.020260.
4. At seat 1's first decision holding [8H 6D 7D] after 7H, the two profiles have different unique maximisers of Q*. Clearly-best conflicts make up about 2% of decision mass.

∎

At 16 cards the main DCFR solve reaches an exploitability of 4.4e-5 (see the README). For this comparison there are two profiles, each within 1.5e-4 of equilibrium (exact NashConv), with different clearly-best moves on 0.9% of decision mass at a margin of at least 1 point. The 1-point margin is about 60 times the exploitability.

## Proposition 3: where multiplicity comes from with three or more players

There are two different mechanisms. Each appears in a minimal constant-sum example.

**(a) Kingmaking: a player who can't win picks the winner.**

The game:

- P1 chooses Safe or Risky.
- Safe: chance makes P1 win with probability ½; otherwise P2 wins.
- Risky: P3, who cannot win, chooses whether P1 or P2 wins.

P3 is indifferent, so any rule P3 uses is an equilibrium (subgame perfect, too):

- If P3 favours P1, Risky is clearly best for P1 (1 against ½).
- If P3 favours P2, Safe is clearly best (½ against 0).

So two equilibria have strictly different best moves for a player who *can* win, decided entirely by a tie-break of a player who can't. This is the mechanism behind Theorem 2: the 16-card conflict profile was built only by flipping such ties, and 93% of its conflicts fall on players in a close race.

**(b) Ganging up: contenders coordinate against a third player.**

The game:

- P1 and P2 each choose L or R at the same time.
- If they match, each wins with probability ½.
- If they mismatch, P3 wins.

(L, L) and (R, R) are both strict equilibria, and no player is ever indifferent. Each player's clearly-best move depends on the equilibrium.

**What this means.** The claim "the best move is unique except where a player who can't win picks the winner" cannot be proved from general game theory. Example (b) shows multiplicity can come from contenders alone. Proving it for Sevens would need a Sevens-specific argument that rules out ganging up. We have no such argument. Our experiments flipped only kingmaker ties, so they do not test for ganging-up equilibria either.

## Corollary: two-contender situations

If a situation is in effect a two-player game, Theorem 1 applies. That is: two players compete, the other seats cannot win in any state, and their play is held fixed (treated as chance). The clearly-best moves of the two contenders are then the same in every equilibrium.

The catch for real Sevens is that "cannot win" depends on the state. A seat can be dead in some deals that fit the infoset and alive in others. So the corollary covers only endgames where that holds for every state that fits the infoset.

## Status of the thesis

| Claim | Status |
|---|---|
| Imperfect information alone never makes the best move ambiguous (two players) | **Proved** (Theorem 1) |
| In 4-player Sevens the best move is always unique | **False** (Theorem 2, exact counterexample) |
| Kingmaking is enough to break uniqueness, and it does in Sevens | **Proved** (Prop. 3a, Theorem 2) |
| Outside kingmaking spots the best move is unique | **Open**. Not provable in general (Prop. 3b). Evidence for it: with every indifferent player's play pinned, all 8 restarts on 12 cards returned to the same equilibrium. On 16 cards, a broad push on 14% of play snapped back too (clear-move conflicts 0.03% against 0.9% from kingmaking). |
