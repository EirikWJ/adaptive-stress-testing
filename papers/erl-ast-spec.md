# ERL as an AST solver — implementation spec

Add Evolutionary Reinforcement Learning (ERL) as a fourth solver next to `mcts`, `sac` and
`random`: `--solver erl`. Later steps add PDERL operators and the surrogate-assisted controller.

References in `papers/`:
- `1805.07917v2.pdf`: Khadka & Tumer, *Evolution-Guided Policy Gradient in
  Reinforcement Learning*, NeurIPS 2018 (arXiv 1805.07917). Algorithm 1 is the core of steps 1–5.
- `1906.09807v4.pdf`: Bodnar et al., *Proximal Distilled Evolutionary Reinforcement
  Learning*, AAAI 2020 (arXiv 1906.09807). Operators for step 6.
- `2201.00129v2.pdf`: Wang et al., *A Surrogate-Assisted Controller for Expensive Evolutionary
  Reinforcement Learning*, 2022 (arXiv 2201.00129). Step 7.

Read the relevant paper before each step. Where this spec and a paper disagree, follow the spec
(it is adapted to this repo) and mention the difference. The differences found so far, and what
was chosen, are listed under "Deviations" below.

## What ERL does here

The AST problem is unchanged: same simulator, same action (one seed per action period), same
reward (log p per action, then the collision reward or −miss distance). Only the solver changes.

- A **population** of `pop_size` deterministic adversary policies (actor networks mapping
  `sim.get_observation()` to an action in [−1, 1], with the same architecture as the SAC actor).
- Every **generation**:
  1. Each actor runs its episode(s). Fitness = episode return G. Every transition goes into the
     SAC agent's replay buffer.
  2. GA step: keep the `elites` fittest unchanged, fill the rest by tournament selection,
     crossover and mutation.
  3. The SAC agent runs `sac_episodes_per_gen` exploring episode(s) of its own and trains on the
     shared buffer.
  4. Every `sync_period` generations, the SAC actor's weights are copied into the population,
     replacing the weakest actor.
- Every episode, from population and SAC alike, counts towards the budget `n` and is reported to
  `onEpisodeEnd`, so `episodes.csv` and `summary.json` are directly comparable with the other solvers.

## Fit with the existing code

- New package `erl/` with `erlController.py`, following the interface of `SACController` and
  `RandomSearchController`: `__init__(simFactory, seed, resultsDir, onEpisodeEnd)`, `loop(n)`
  (stops when n episodes have been run in total), `crashStates`, `bestState`, `bestStartSeed`,
  `bestReward`, `stats()`, and `run_policy()` / `evaluate()` like SAC for the best actor.
- Register it in `run.py`: add `"erl"` to `SOLVERS`, a branch in `solve()`, and the same level
  check as SAC: **not on `L0_laursen`**, whose seed→random-generator mapping gives a policy
  nothing to learn from. Allowed with `--random-start off/once/each`.
- Settings in `parameters_erl.json` (same style as `parameters_sac.json`, all with `_comments`).
- `idun/run.slurm` and `aggregate.py` should work unchanged with `--solver erl`.
- Reuse `sac/astEnv.py` (`AstEnv`) for the SAC part and for action ↔ seed conversion.

### SAC part (stable-baselines3)

Keep the SB3 `SAC` model so the SAC part matches `--solver sac`:
- Population transitions: `model.replay_buffer.add(obs, next_obs, action, reward, done, infos)`
  with a batch dimension of 1 (`obs` shape `(1, obs_dim)`, action `(1, 1)`, `done` `(1,)`,
  `infos=[{}]`). The action space is already [−1, 1], so stored actions need no rescaling.
- SAC's own episodes: `model.learn(..., callback=StopTrainingOnMaxEpisodes(k), reset_num_timesteps=False)`.
- ERL trains the critic on all experience. Add an option `extra_gradient_steps`: after each
  generation call `model.train(gradient_steps=<population steps that generation>, batch_size=...)`
  (only after the first `learn()` call, which sets up SB3's logger).
- `learning_starts` counts only SAC's own steps; check it behaves sensibly when the buffer is
  already filled by the population.

### Population actors

- Each actor: a copy of `model.actor` (SB3 `Actor` module), acting with
  `actor(obs_tensor, deterministic=True)`. This makes the SAC → population sync a plain
  `load_state_dict`. Population actors are never trained by gradients.
- Initialise them randomly (independent of SAC's initial weights), seeded from `solver_seed`.

## GA operators (ERL defaults, all configurable)

| Setting | Default |
|---|---|
| `pop_size` | 10 |
| `elites` | 1 (ERL used ~10 % of population) |
| selection | tournament, `tournament_size` 3 |
| crossover | ERL's: for each layer, swap randomly chosen whole neurons (rows of the weight matrix plus bias) between two parents |
| mutation | with prob. `mutation_probability` 0.9 per non-elite actor; then each weight tensor: perturb `mutation_fraction` 0.1 of its entries with N(0, (`mutation_strength` 0.1 · |w|)²); with prob. 0.05 per entry a super-mutation (std `super_mutation_strength` 10 · |w|, see Deviations A), with prob. 0.05 a reset to N(0, 1) |
| `sync_period` | 1 (ERL: every generation; increase if SAC dominates the population too early) |
| `episodes_per_eval` | 1 with a fixed start (sim is deterministic, so fitness is exact); with `--random-start each`, m episodes on the same m start seeds for every actor in a generation, fitness = mean G |
| `sac_episodes_per_gen` | 1 |

## Deviations

Differences between this spec and the papers, found when planning (2026-12-01), and the choice made:

| | Topic | Spec (before) | Paper | Chosen |
|---|---|---|---|---|
| A | Super-mutation | × 10 strength (std 1·\|w\|) | ERL Alg. 3: N(0, 100·mut_strength), std 10·\|w\| | The paper's, configurable (`super_mutation_strength`) |
| B | Mutation probability per actor | not given (every non-elite) | ERL: `mutprob` 0.9 per non-elite actor | The paper's, `mutation_probability` 0.9 |
| C | Crossover partner | not given | ERL: an elite and a tournament-selected actor | The paper's |
| D | Surrogate fitness | Q(s₀, actor(s₀)) at the start | Wang: mean Q(s, actor(s)) over the latest states in the buffer (evaluation memory) | Both: `surrogate_states` "memory" (default) or "start". "start" was the plan, but Q(s₀, a) only judges the first action, since the critic assumes SAC's policy after it. Memory: the latest `surrogate_memory` (5000) states |
| E | Generation-based control | every `real_every`-th generation real | real with probability λ per generation | The spec's (reproducible) |
| F | Individual-based control | every offspring gets a surrogate fitness, only the top `real_evals` real | extra candidates (noise on the RL actor), the surrogate keeps the best N−1, plus the elite; all N evaluated for real | The paper's: the spec's version would leave surrogate-only fitnesses in the population. Wang's candidate count is ambiguous (a control factor of 1): `candidate_extra` 10 extra candidates, as many as the population, noise std `candidate_noise` 0.01 on every weight and bias. The GA's elites always stay; the surrogate picks among the other actors and the extras. No preselection before SAC has trained once. `candidate_source` "sac" (Wang's default: noisy copies of SAC's actor) or "best" (Wang's appendix A: of the best actor so far). On Brage, "sac" filled 7.7 of 9 places with SAC copies and the critic ranked them worse than chance (Spearman −0.25): the critic, trained on SAC's policy, seems to overrate actors like it |
| G | Critic | — | Wang uses DDPG's critic (plain return) | SB3's SAC critic is a soft Q (includes the entropy bonus). Its scale differs, the ranking should not; Spearman measures the ranking |
| H | Crossover unit | whole neurons (weight row plus bias) | ERL's code crosses weight rows and biases separately | The spec's: a neuron stays whole |
| I | What is mutated | "each weight tensor" | ERL Alg. 3: the weight matrices | The weight matrices, not the biases. The SB3 actor's `log_std` layer is never crossed or mutated: deterministic actions do not use it |
| J | SAC's `learning_starts` | check it behaves sensibly | ERL's RL agent learns from the first generation | `sac_learning_starts` 0 in parameters_erl.json replaces parameters_sac.json's 500, which counts only SAC's own steps and would keep SAC acting at random for ~15 generations although the buffer is full of population transitions. The extra gradient steps start once the buffer holds one batch |
| K | Sync slot | the weakest actor | ERL's code: the slot of the generation's weakest actor, which the GA has just refilled | The last place of the new population, always a new child, never an elite |
| L | Elite protection (generation-based) | the elite always has a real fitness | Wang: the recorded elite stays in the population after a GA step on predicted fitness | The actor with the best real fitness so far takes the place of the first child after a surrogate generation, if the GA left it out. The fitness plot and the best actor use real generations only |
| M | Sync with a surrogate | — | Wang: sync only after a real evaluation | The same: no SAC actor is injected after a surrogate generation |
| N | Surrogate accuracy | Spearman whenever both are known | Wang: Spearman per generation | Logged for every real generation once SAC has trained, also with `surrogate` "off" (the critic's ranking is computed but not used), so ERL runs show whether a surrogate could work |

Also found when checking SB3 2.9.0: `model.train()` needs the logger that the first `learn()`
sets up; `learning_starts` counts only SAC's own steps, not transitions added by the population;
and SB3 keeps its last observation between `learn()` calls, so SAC gets its own sim instance.

## Outputs (in the run folder, besides the usual files)

- `generations.csv`: per generation: best / mean / worst fitness, collisions in the
  population, whether the SAC actor was injected, whether the best actor is a former SAC actor
  (track lineage), seconds.
- `diversity`: per generation, the number of distinct collision scenarios found so far and a
  behavioural diversity measure (e.g. mean pairwise distance between the actors' adversary
  position traces, resampled to the same length). This is the main claim to test.
- Plots: fitness over generations, diversity over generations, and the best actor's episode via
  `sim.plot()`.
- Save the best actor and the SAC model.

## Order of work

1. Population + GA only (no SAC; set `sync_period` to off). Smoke test on Brage's simulator
   (`--sim brage`), where episodes are cheap. Check fitness improves.
2. Add the SAC part, shared buffer and sync. Smoke test on Brage's simulator, then on L0 with a
   small `n`.
3. Measure seconds per MAR-AST episode on L0 and L1 and report it, so the budget for real runs
   can be chosen.
4. `--random-start each` support with shared start seeds per generation.
5. Outputs, diversity measure, plots.
6. (Later) PDERL operators as options: distillation crossover and proximal (safe) mutation,
   using states from the replay buffer.
7. Surrogate-assisted control (Wang et al.), option `surrogate`, off by default (done, see Deviations D–F, L–N):
   - Surrogate fitness of an actor: SAC's critic, Q(s₀, actor(s₀)) at the start observation s₀
     (mean over the start seeds with `--random-start each`). Use the minimum over SB3's twin critics.
   - `surrogate: "generation"` (their generation-based control): only every `real_every`-th
     generation is evaluated with real episodes, the others with the surrogate.
   - `surrogate: "individual"` (their individual-based control): every offspring gets a surrogate
     fitness, and only the top `real_evals` are evaluated with real episodes.
   - Elite protection: the elite always has a real fitness, never a surrogate one.
   - Surrogate-evaluated actors run no episodes, so they add nothing to the replay buffer and
     do not count towards `n`. Log which fitnesses were real and which surrogate, and how well
     the surrogate ranked actors whenever both are known (e.g. Spearman correlation).

## Experiment to aim for

Same budget `n` (total episodes), 10 solver seeds each on Idun, on L0 and L1 with a fixed start:
`random`, `mcts`, `sac`, `erl`. Compare: episodes to first collision, number of collision
episodes, log-likelihood of the most likely collision, number of distinct collision scenarios,
and the diversity measure.

## Tests / acceptance

- Same `--solver-seed` gives the same `episodes.csv` (single process).
- Crossover and mutation keep tensor shapes; elites survive unchanged.
- After a sync, the injected actor gives the same actions as the SAC actor (deterministic).
- Replaying the best trace (`--replay`) reproduces its outcome.
- `--solver mcts/sac/random` give the same results as before.
