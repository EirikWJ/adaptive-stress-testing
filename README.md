# Adaptive stress testing of ship collision avoidance with evolutionary reinforcement learning

Code for my specialisation project (TDT4501, NTNU, autumn 2026). It uses *adaptive stress testing* (AST; Lee, Ritchie et al., "Adaptive Stress Testing: Finding Likely Failure Events with Reinforcement Learning") to find likely collisions between an autonomous ship and another vessel. It compares the classic AST solvers (MCTS, and random search as a baseline) with deep reinforcement learning (SAC), *evolutionary reinforcement learning* (ERL; Khadka and Tumer 2018) and a *surrogate-assisted* ERL in which SAC's critic stands in for some of the simulations (Wang et al. 2022).

## The problem

The system under test is the **own ship**. It follows a fixed route and evades other ships with MAR-AST's collision avoidance (SBMPC). The solver steers an **adversary ship**, and looks for action sequences that make the two ships collide. Each action turns the adversary's commanded heading by up to ±30° and holds it for 120 s. Small turns are more likely than large ones: an action's probability is p = exp(−turn²/2σ²) with σ = 15°. The reward of an episode is

- the sum of log p over its actions, plus
- 10 at a collision (the ships come within 50 m of each other), or −(closest distance)/100 m otherwise.

So the solver looks for collisions that are both reachable and likely. The solver only steers the adversary. It never sees the own ship's controller, and the own ship's behaviour comes entirely from the simulator.

![A collision found by ERL + surrogate on L1](figs/l1_collision_path.png?raw=true "Collision on L1")

A collision found by ERL + surrogate on L1. The own ship (blue) follows its route through the fjord and evades twice, as its speed drops show. The adversary (red) starts at the end of the own ship's route and, instead of following it, cuts straight across the fjord to meet the own ship at the route's northern turn. Thin lines join the ships' positions at the same time.

## Simulators and levels

| Name | Option | Description |
|---|---|---|
| Brage's simulator | `--sim brage` | A simple 2D world of 100 × 100 units: a boat going straight, and a steerable boat that tries to hit it. Fast; used as a sanity check |
| L0 open water | `--level L0` | MAR-AST, 10 × 10 km of open water. Brage's world scaled to real ships, with the own ship crossing it and SBMPC |
| L1 Stangvik local | `--level L1` | MAR-AST on the local Stangvik map (21 × 12 km), own route through the fjord, ships meeting head-on |
| L2 Stangvik full | `--level L2` | MAR-AST on the full Stangvik map (37 × 17 km) |
| L0 Laursen | `--level L0_laursen` | Laursen's EA-MAST setup, see below |

The MAR-AST simulator ([Ship in Transit](https://github.com/AndreasKing-Goks/MAR-AST)) is a submodule in `external/MAR-AST`. Each level's settings, such as map, route, start, reward and MCTS settings, are in `levels/<level>.json`. Every value there is commented. By default the adversary starts at a fixed position, and wind, waves and current are off, so an action sequence always replays to the same outcome. `--random-start each` gives a new random start every episode, and `--swimmers N` adds swimmers on random paths.

![A collision path in Brage's simulator](figs/crashPath.png?raw=true "Brage's simulator")

A collision path found by MCTS in Brage's simulator. The steerable boat starts at x = 17, y = 0. Connected dots are positions at the same time step, and the colours show the distance between the boats.

## Solvers

| Solver | Option | Description |
|---|---|---|
| MCTS | `--solver mcts` | Monte Carlo tree search with progressive widening, as in Lee et al. Settings in `parameters.json` (`L0_laursen` has its own, in the level's `"mcts"` block) |
| Random search | `--solver random` | Random actions, as a baseline |
| SAC | `--solver sac` | Soft actor-critic (Stable-Baselines3). Settings in `parameters_sac.json` |
| ERL | `--solver erl` | A genetic algorithm (GA) evolves a population of SAC-sized policies, while SAC learns from all of their transitions and is copied into the population. Settings in `parameters_erl.json` |
| GA only | `--solver erl --erl use_sac=false` | ERL without SAC: neuroevolution, as a baseline |
| ERL + surrogate | `--solver erl --erl surrogate=generation` | Only every `real_every`-th generation (default 2) is simulated; the others are ranked by SAC's critic |

The policies observe both ships' positions, headings and speeds, the closest distance so far and the adversary's commanded heading. They don't observe the map. The design and the deviations from the papers are documented in `papers/erl-ast-spec.md`.

## Installing

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.11.
```
git clone --recurse-submodules https://github.com/EirikWJ/SimpleAST.git
cd SimpleAST
uv sync
```
After a `git pull`, also run `git submodule update --init`.

## Running

Every run goes through `run()` in `run.py`. From the terminal:
```
uv run python main.py --solver erl --level L1 --n 2000                           # ERL, 2000 episodes
uv run python main.py --solver erl --level L1 --n 2000 --erl surrogate=generation   # ERL + surrogate
uv run python main.py --solver erl --erl surrogate=generation --erl real_every=3    # Replace any setting of parameters_erl.json
uv run python main.py --solver mcts --level L2 --mcts exploration_coefficient=32    # Replace an MCTS setting
uv run python main.py --sim brage --solver sac --n 2000                          # Brage's simulator
uv run python main.py --replay                                                   # Replay the best result of the latest run
uv run python main.py --help                                                     # All options
```
`--solver-seed` seeds the solver's randomness: network weights, exploration, the GA and the random actions. The scenario itself stays the same, so runs with different seeds repeat the same search problem. `--no-plots` only saves the plots without showing them.

Each run gets a folder in `results/runs/`. It holds:
- `summary.json`: the first and most likely collision, the number of collisions, the diversity of the collisions, the outcomes, the runtime and the settings;
- `episodes.csv`: one row per episode;
- `paths.jsonl`: the adversary's path relative to the own ship, per episode;
- for ERL, `generations.csv`: fitness, the critic's ranking of the population (Spearman ρ) and diversity per generation;
- the plots, and the trained models.

## Analysing results

```
uv run python experiments/compare_solvers.py            # Every job-array run in results/runs/
uv run python experiments/compare_solvers.py "L1_*"     # Only matching folders
uv run python aggregate.py "L1_stangvik_local_erl_seed*_job<id>"   # One table over the seeds of one job
```
`compare_solvers.py` groups the runs by level and solver over all seeds, then compares the groups in families: the solvers, the surrogate's `real_every`, and the MCTS settings. For each level and family it writes to `results/comparison/`:
- a summary table;
- tests: Fisher's exact test on how many runs found a collision, and Mann–Whitney U with Vargha–Delaney A₁₂ on collisions, first collision, log-likelihood and diversity. The p-values are Holm-corrected within the family;
- plots of cumulative collisions and of how well the critic ranks the population.

Diversity is measured as in `diversity.py`, on the adversary's path relative to the own ship. *Distinct scenarios* counts collision paths more than 200 m from every earlier one. *Path spread* is the mean distance between collision paths.

### Figures

----

![Solver comparison on L1](figs/l1_solver_comparison.png?raw=true "Solver comparison on L1")

The solvers on L1, 20 seeds each with 2000 episodes. Left: cumulative collision episodes (median, with quartiles shaded). Right: the share of runs that have found at least one collision. ERL + surrogate is the only solver that found a collision in every run.

----

![Distinct collision scenarios over a run](figs/l1_diversity.png?raw=true "Diversity over generations")

Diversity in one ERL + surrogate run on L1. Top: the mean distance between the population's paths each generation. Bottom: distinct collision scenarios found so far. The population keeps finding new ways to collide throughout the run.

----

![How well SAC's critic ranks the population](figs/l1_critic_ranking.png?raw=true "Critic ranking")

How well SAC's critic ranks the ERL population against the real fitness (Spearman ρ, median over the seeds). The critic ranks badly for the first few generations and then reaches ρ ≈ 0.85. That is what lets the surrogate replace every other generation's simulations.

----

![MCTS settings on L2](figs/l2_mcts_settings.png?raw=true "MCTS settings on L2")

MCTS with different settings on L2:
- With c = 1 it exploits: it finds the most collisions, but they are nearly the same collision repeated (2 m spread).
- With c = 32 or Laursen's settings it hardly reuses the tree. With Laursen's settings it finds its first collision in the same episode as random search on every seed.

## Running on IDUN

The experiments ran as Slurm job arrays on NTNU's IDUN cluster, one solver seed per array task. [`idun/README.md`](idun/README.md) describes the setup, the exact commands for every experiment, how to follow the jobs, and how to get the results back.

## Laursen's EA-MAST

A replication, as close as the simulator allows, of the evolutionary AST of T. S. Laursen (MS thesis, NTNU 2024; Laursen and Mengshoel, GECCO '25 Companion): a genetic algorithm whose fitness is a full MCTS run.

- **The level `L0_laursen`** (`levels/L0_laursen.json`): his MAST setup on MAR-AST. With every action, the solver's seed draws a desired speed and heading for the adversary from normal distributions (his *disturbance rules*), and p is their density. The reward is 10 000 at a collision, and otherwise minus the distance between the ships at the end. It uses his MCTS settings (k = 10, α = 0.7, c = 1).
- **The GA** (`ea/`, settings in `parameters_ea_laursen.json`) has his three genotypes:
  - *d*: the disturbance rules;
  - *s*: the start;
  - *z*: both.

  It uses population 10, 20 generations, tournament k = 3, uniform crossover, Gaussian mutation (rate 0.1) and generational replacement. The fitness is the sum of the 10 best episode rewards of an MCTS run with 1000 episodes.

Every value in both files is marked as his, scaled from his, or ours. Some things cannot be copied:
- his ferry and Zeabuz's collision avoidance (MAR-AST's SBMPC is used instead, which is close to his MPC case);
- reversing;
- his collision region.

```
uv run python main.py --evolve d                                         # The GA, genotype d (also s or z)
uv run python main.py --evolve z --population 4 --generations 2 --n 20   # A quick test
uv run python main.py --resume <run folder>                              # Continue a stopped GA
```

## Repository layout

```
main.py, run.py              entry point and command-line options; run(), replay(), evolve()
levels/                      the MAR-AST levels
parameters*.json             solver settings (MCTS, SAC, ERL, Laursen's GA) and Brage's simulator
sim/                         simulator interfaces: Brage's (simInterface.py) and MAR-AST (marastInterface.py, marast/)
mcts/, randomsearch/, sac/   the AST solvers
erl/                         ERL, the GA operators and the surrogate-assisted controller
ea/                          Laursen's EA-MAST
diversity.py, runLog.py      diversity measures and the per-run log
experiments/                 analysis scripts (compare_solvers.py)
aggregate.py                 one table over several runs
tests/test_erl.py            checks of ERL and the surrogate (uv run python tests/test_erl.py)
idun/                        Slurm script and IDUN guide
papers/erl-ast-spec.md       design of the ERL solver
```

## Acknowledgements

- Brage's simulator (`sim/simpleBoatController.py`) comes from the proof-of-concept project this repository started from.
- MAR-AST is by Andreas King-Goks and colleagues.
- The experiments used NTNU's IDUN cluster: M. Själander, M. Jahre, G. Tufte and N. Reissmann, "EPIC: An Energy-Efficient, High-Performance GPGPU Computing Research Infrastructure", 2019, arXiv:1912.05848.
