# Seven of Hearts

Equilibrium computation and self-play for four-player **Sevens** (also called Fan Tan), an imperfect-information card game.

Each player holds a hidden hand. The holder of the 7♥ opens; after that a player must play a 7 or a card next to a run already on the table, and passes only if no card is playable. The first player to empty their hand wins.

The project has three parts:

1. **An exact solver** (C) that computes four-player Nash equilibria on reduced decks and measures their exploitability exactly.
2. **A theory result**: with two players the best move is the same in every equilibrium; with four players it is not.
3. **Full-deck self-play** (PyTorch) that trains near-unexploitable agents on the real 52-card game.

---

## 1. Exact equilibria on reduced decks

`experiments/eqsolve.c` is a multithreaded (pthreads) C solver implementing **CFR, CFR+ and DCFR**, with an exact best-response pass that enumerates every deal. Exploitability is reported as NashConv: the sum of the four seats' exact best-response gains.

A reduced deck keeps 4 suits and K ranks around the 7.

| Deck | Deals | Information sets | Result |
|---|---|---|---|
| 12 cards (K=3) | 92,400 | 305,516 | Two **exact** Nash equilibria, E0 and E1. Every seat's best-response gain is exactly 0, verified in rational arithmetic by an independent Python engine (`experiments/exact_verify.py`). |
| 16 cards (K=4) | 15.8M | 76,368,183 (with suit symmetry) | DCFR, 1,000 iterations: exploitability **4.4 × 10⁻⁵**. |

Equilibrium values (first-out win probability by seat, seat 0 opens):

| | Seat 0 | Seat 1 | Seat 2 | Seat 3 |
|---|---|---|---|---|
| E0 (12 cards) | 0.667489 | 0.202229 | 0.110022 | 0.020260 |
| E1 (12 cards) | 0.657294 | 0.207251 | 0.115195 | 0.020260 |
| DCFR (16 cards) | 0.494554 | 0.226818 | 0.168941 | 0.109688 |

### Suit symmetry: from ~40 GB to 7 GB

The three non-heart suits are interchangeable, so the solver stores one information set per relabelling class and traverses one deal per class, weighted by class size. Best responses to a symmetric profile are attained by symmetric strategies, so exploitability measured this way is exact for the real game.

| 16-card game | Without symmetry | With symmetry |
|---|---|---|
| Information sets | ~460M (HyperLogLog count) | 76,368,183 |
| Nodes per pass | 15.5B | 2.6B |
| Memory | ~40 GB (estimated) | 7 GB |

With symmetry the 16-card game solves on a **16 GB MacBook Air**: 84 s to build the game tree, ~20 s per DCFR iteration and ~40 s per exact exploitability pass.

The symmetric mode is checked against brute force on the 12-card game: it finds 51,514 classes, equal to the brute-force orbit count, and a symmetric strategy expanded back to the full game gives identical values and best-response gains.

## 2. With four players, the best move is not unique

Full statements and proofs are in [`EQUILIBRIUM_PROOFS.md`](EQUILIBRIUM_PROOFS.md).

- **Two players (Theorem 1, proved):** in any finite two-player constant-sum game with perfect recall, a move that is strictly best at an information set in one equilibrium is played there by every equilibrium that reaches it. Hidden information alone never makes the best move ambiguous.
- **Four players (Theorem 2, computer-verified):** E0 and E1 strictly disagree on **54 information sets, 2.1% of decisions**. Example: seat 1 holding 8♥ 6♦ 7♦ after the 7♥ should keep hearts (8♥) under E0 and open diamonds (7♦) under E1.
- **Why (Proposition 3):** players who cannot win are indifferent between their moves, and the way they break those ties decides which move is best for the players still in contention (*kingmaking*). A second mechanism, contenders coordinating against a third player, is shown with a minimal example.
- **16 cards:** two profiles, each within 1.5 × 10⁻⁴ of equilibrium, disagree on 0.9% of decision mass by margins of at least 1 point of win probability, about 60 times their exploitability.

## 3. Full-deck self-play

`experiments/selfplay.py` trains agents with **PPO** on the full 52-card game: four copies of one network play each other, rewarded for going out first. The network shares weights across suits and both sides of each 7, so it is equivariant to the game's symmetries. Each actor sees only its own information; a critic that sees every hand is used in training only.

Four agents trained from different seeds:

| Measure | Result |
|---|---|
| Win rate against three heuristic players (25% is even) | 29.55% – 30.30% (the heuristic itself: 23.45%) |
| One agent's seat among three copies of another | 24.97% – 25.46% in all 16 pairings ([`results/selfplay_swap.txt`](results/selfplay_swap.txt)) |
| Same move chosen, agents from different seeds | **91.0%**, against 94.4% for an agent and its own checkpoint 100 iterations earlier ([`results/selfplay_moves_summary.txt`](results/selfplay_moves_summary.txt)) |
| Win probability lost where seeds disagree | 0.10 points (the heuristic's choices cost 1.8 points) |
| Exploiters: one learning seat against three frozen copies, ~3.2M training games each | 24.87% ± 0.31 and 24.71% ± 0.30 over 20,000 games: **no measurable advantage** |

## 4. Heuristic tuning on a cluster

`tune_eval.py` searches the heuristic player's parameters, evaluating 500 candidates over 1,000 deals each. It is containerised with Apptainer (`tune.def`) and runs on a 128-core SLURM node (`submit.sh`).

---

## Running

```sh
pip install -r requirements.txt torch

# exact solver
cc -O3 -march=native -o eqsolve experiments/eqsolve.c -lpthread
./eqsolve 3 solve k3.strat --method dcfr --iters 1000 --threads 8      # 12-card game
./eqsolve 3 br k3.strat                                                # exact best-response gain per seat
SYM=1 ./eqsolve 4 solve k4.strat --method dcfr --iters 1000 --every 100 --threads 7   # 16-card game, suit-symmetric
KEEP_HIST=1 ./eqsolve 3 dump k3.dump                                  # infoset table with histories
pypy3 experiments/exact_verify.py 3 k3.dump k3.strat 0                 # rational-arithmetic check of seat 0

# self-play
python experiments/selfplay.py train s1.pt --seed 1 --hours 3
python experiments/selfplay.py train exploit_s1.pt --frozen s1.pt --hours 2   # exploiter against s1
```

## Layout

| Path | Contents |
|---|---|
| `experiments/eqsolve.c` | CFR / CFR+ / DCFR solver, exact best response, suit symmetry |
| `experiments/exact_verify.py` | Independent rational-arithmetic verifier |
| `experiments/selfplay*.py` | PPO self-play, exploiters and agent comparisons |
| `seven_hearts.py`, `best_response.py` | Game engine, heuristic player, exact best response against fixed opponents |
| `tune_eval.py`, `tune.def`, `submit.sh` | Parameter tuning, container definition and SLURM job |
| `EQUILIBRIUM_PROOFS.md` | Theorems and proofs |
| `results/` | Self-play comparison tables |
