''' Checks of ERL steps 2-5 and 7 (papers/erl-ast-spec.md): SAC with the shared buffer and sync,
    random starts, the diversity measures and the surrogate-assisted controller. A plain script
    (no pytest), run from the repo root:

        uv run python tests/test_erl.py           (Brage's simulator, about a minute)
        uv run python tests/test_erl.py --slow    (also ERL on MAR-AST L0 with random starts, a few minutes more)

    Prints PASS or FAIL per check and exits with 1 if any failed. The runs it makes through
    main.py are in results/runs/test_erl_*.
'''
import contextlib, copy, csv, io, json, subprocess, sys, tempfile

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib; matplotlib.use("Agg")
import numpy as np

import diversity, plotOutput

from erl import operators
from erl.erlController import ERLController
from sim.simInterface import SimInterface

plotOutput.configure(None, False)
failures = []


def check(name, ok, detail = "") -> None:
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def make_controller(seed = 0, **overrides) -> ERLController:  # ERL on Brage's simulator with parameters_erl.json changed by overrides
    params = json.loads((REPO_ROOT / "parameters_erl.json").read_text())
    params.update(overrides)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(params, f)
    controller = ERLController(parameterFile=f.name, seed=seed, onEpisodeEnd=lambda sim, G: actions.append(len(sim.get_state())))
    controller.stats = lambda runTime: None  # No plots or printing
    Path(f.name).unlink()
    return controller


def run_quiet(controller, n) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        controller.loop(n)


def main_py(*args) -> Path:  # A run through main.py on Brage's simulator, returns its folder
    name = args[args.index("--name") + 1]
    subprocess.run([sys.executable, "main.py", "--no-plots", *args], cwd=REPO_ROOT, check=True, capture_output=True)
    return REPO_ROOT / "results" / "runs" / name


def read_csv(path) -> list:
    with open(path) as f:
        return list(csv.DictReader(f))


print("--- Step 2: SAC, the shared replay buffer and sync")
actions = []  # Actions of every episode, in order, from onEpisodeEnd
c = make_controller(seed=1)
run_quiet(c, 55)  # 5 generations of 10 population episodes + 1 SAC episode
popSize, sacEpisodes = c.params["pop_size"], c.params["sac_episodes_per_gen"]
rows = c.generationRows
check("every generation is pop_size population episodes + SAC's own episodes",
      [row["episodes"] for row in rows] == [(g + 1)*(popSize + sacEpisodes) for g in range(len(rows))],
      f'episodes after each generation: {[row["episodes"] for row in rows]}')
check("the replay buffer holds every transition, from the population and SAC",
      c.model.replay_buffer.size() == sum(actions), f"buffer {c.model.replay_buffer.size()}, transitions {sum(actions)}")
check("SAC's own transitions in the buffer equal its steps (the rest are the population's)",
      c.model.num_timesteps == sum(actions[g*(popSize + sacEpisodes) + popSize] for g in range(len(rows))),
      f"SAC steps {c.model.num_timesteps}")
extra = sum(row["gradient_steps"] for row in rows)
batchSize = c.sacParams["batch_size"]
expected = [sum(actions[g*(popSize + sacEpisodes):g*(popSize + sacEpisodes) + popSize]) if row["buffer_size"] >= batchSize else 0
            for g, row in enumerate(rows)]
check("extra gradient steps = the generation's population steps (none while the buffer is smaller than a batch)",
      [row["gradient_steps"] for row in rows] == expected, f'{[row["gradient_steps"] for row in rows]}, expected {expected}')
check("all gradient steps = SAC's own steps + the extra ones", c.model._n_updates == c.model.num_timesteps + extra,
      f"updates {c.model._n_updates} = {c.model.num_timesteps} + {extra}")
injected = c.population[-1]
observations = np.random.default_rng(0).normal(size=(50, len(c.env.get_observation()))).astype(np.float32)
check("the injected actor acts exactly as SAC's deterministic policy (50 observations)",
      np.allclose([c._get_action(injected, o) for o in observations],
                  [c.model.predict(o, deterministic=True)[0] for o in observations], atol=1e-6))
check("the injected actor is a copy, not SAC's own actor", injected is not c.model.actor)
check("sync every generation (sync_period 1): no injected actor in generation 0, then one in every generation",
      [row["sac_injected"] for row in rows] == [False] + [True]*(len(rows) - 1), str([row["sac_injected"] for row in rows]))
check("SAC's return is logged every generation", all(row["sac_return"] is not None for row in rows))

actions = []
c = make_controller(seed=1, sync_period=2)
run_quiet(c, 55)
check("sync_period 2: an injected actor every second generation",
      [row["sac_injected"] for row in c.generationRows] == [False, False, True, False, True],
      str([row["sac_injected"] for row in c.generationRows]))

actions = []
c = make_controller(seed=1, sync_period=None)
run_quiet(c, 55)
check("sync_period null: never an injected actor", not any(row["sac_injected"] for row in c.generationRows))

actions = []
c = make_controller(seed=1, extra_gradient_steps=False)
run_quiet(c, 55)
check("extra_gradient_steps false: SAC trains only on its own steps",
      c.model._n_updates == c.model.num_timesteps and all(row["gradient_steps"] == 0 for row in c.generationRows),
      f"updates {c.model._n_updates}, SAC steps {c.model.num_timesteps}")

actions = []
c = make_controller(seed=1, use_sac=False)
run_quiet(c, 50)
check("use_sac false (GA alone): pop_size episodes per generation, no buffer, no training, no SAC",
      [row["episodes"] for row in c.generationRows] == [10, 20, 30, 40, 50] and c.model.replay_buffer.size() == 0
      and c.model._n_updates == 0 and all(row["sac_return"] is None and not row["sac_injected"] for row in c.generationRows))

actions = []
c = make_controller(seed=1)
run_quiet(c, 25)
check("loop(n) runs exactly n episodes, also when n ends inside a generation", len(c.Gs) == 25 and len(c.generationRows) == 2,
      f"{len(c.Gs)} episodes, {len(c.generationRows)} full generations")

runs = []
for seed in (3, 3, 4):
    actions = []
    c = make_controller(seed=seed)
    run_quiet(c, 110)
    runs.append(c.Gs)
check("the same seed gives the same run", runs[0] == runs[1])
check("another seed gives another run", runs[0] != runs[2])


print("--- Step 4: random starts")
actions = []
c = make_controller(seed=0, episodes_per_eval=2)
c.simInterface.randomise_start, c.simInterface.nextStartSeed = True, 5  # As MarAstSimInterface with random_start "each"
check("every actor of a generation gets the same episodes_per_eval new start seeds",
      [c._get_generation_starts(), c._get_generation_starts()] == [[5, 6], [7, 8]])
c.simInterface.randomise_start = False
check("a fixed start gives the sim's own start (None)", c._get_generation_starts() == [None, None])


print("--- Step 5: diversity measures (diversity.py)")
path = [(0, 0), (100, 0), (100, 100)]
resampled = diversity.resample(path)
check("resample gives PATH_POINTS points and keeps the ends",
      resampled.shape == (diversity.PATH_POINTS, 2) and np.allclose(resampled[0], (0, 0)) and np.allclose(resampled[-1], (100, 100)))
check("resample of a single point repeats it", np.allclose(diversity.resample([(3, 4)]), np.tile((3, 4), (diversity.PATH_POINTS, 1))))
shifted = resampled + (150, 0)
check("path_distance: 0 to itself, 150 to the path moved 150 m",
      diversity.path_distance(resampled, resampled) == 0 and np.isclose(diversity.path_distance(resampled, shifted), 150))
check("mean_pairwise_distance: None below two paths, 150 for two paths 150 m apart",
      diversity.mean_pairwise_distance([resampled]) is None and np.isclose(diversity.mean_pairwise_distance([resampled, shifted]), 150))
counter = diversity.ScenarioCounter(threshold=200)
added = [counter.add(resampled), counter.add(resampled + (150, 0)), counter.add(resampled + (250, 0)), counter.add(resampled + (400, 0))]
check("ScenarioCounter: new scenario only at least 200 m from every earlier one",
      added == [True, False, True, False] and counter.count() == 2, f"added {added}")

sim = SimInterface()
while not sim.is_terminal():
    sim.step(0.5)
relative = sim.get_relative_path()
start = (np.subtract(sim.positionTrace[0][0], sim.positionTrace[0][1])*100)
check("SimInterface.get_relative_path: one point per step plus the start, the adversary relative to the own ship in m",
      len(relative) == len(sim.get_state()) + 1 and np.allclose(relative[0], start))
sim.reset_sim()
check("reset_sim clears the path", len(sim.get_relative_path()) == 1)

folder = main_py("--sim", "brage", "--solver", "erl", "--n", "550", "--solver-seed", "0", "--name", "test_erl_outputs")
episodes = read_csv(folder / "episodes.csv")
paths = [json.loads(line) for line in open(folder / "paths.jsonl")]
summary = json.loads((folder / "summary.json").read_text())
generations = read_csv(folder / "generations.csv")
check("paths.jsonl has one path per episode, with the same collision flags as episodes.csv",
      len(paths) == len(episodes) and [p["collision"] for p in paths] == [r["collision"] == "True" for r in episodes]
      and all(len(p["path"]) == diversity.PATH_POINTS for p in paths))
collisionPaths = [np.array(p["path"]) for p in paths if p["collision"]]
counter = diversity.ScenarioCounter()
for p in collisionPaths:
    counter.add(p)
d = summary["diversity"]
check("summary.json's diversity agrees with paths.jsonl", d["distinct_collision_scenarios"] == counter.count()
      and (d["collision_path_diversity_m"] is None) == (len(collisionPaths) < 2), f'{len(collisionPaths)} collisions, {d}')
check("generations.csv: the last generation's distinct_scenarios equals the summary's (no SAC episode after the last generation)",
      int(generations[-1]["distinct_scenarios"]) == d["distinct_collision_scenarios"], f'{generations[-1]["distinct_scenarios"]}')
populationCollisions = sum(r["collision"] == "True" for k, r in enumerate(episodes[:int(generations[-1]["episodes"])]) if k % 11 < 10)
check("generations.csv: the collisions per generation (the population's, not SAC's own episodes) add up to the run's",
      sum(int(g["collisions"]) for g in generations) == populationCollisions, f"population collisions {populationCollisions}")
check("the run's folder has the plots, the best actor and the SAC model",
      all((folder / f).exists() for f in ("01_ship_paths.png", "02_fitness_over_generations.png", "03_diversity_over_generations.png",
                                          "04_reward_over_episodes.png", "bestActor.pt", "sacModel.zip", "crashStates.json")))
folder = main_py("--sim", "brage", "--solver", "random", "--n", "30", "--name", "test_erl_random")
check("the other solvers also write paths.jsonl and the diversity summary (random, 30 episodes)",
      len(open(folder / "paths.jsonl").readlines()) == 30 and "diversity" in json.loads((folder / "summary.json").read_text()))


print("--- Step 7: the surrogate-assisted controller")
actions = []
runs = {}
for states in ("memory", "start"):
    c = make_controller(seed=2, surrogate_states=states)
    run_quiet(c, 110)
    runs[states] = c.Gs
check("surrogate off: computing the critic's ranking (either surrogate_states) does not change the run", runs["memory"] == runs["start"])
check("surrogate off: Spearman is logged for the real generations once SAC has trained",
      c.generationRows[0]["surrogate_spearman"] is None and any(row["surrogate_spearman"] is not None for row in c.generationRows[1:]))

c = make_controller(seed=2)
run_quiet(c, 30)
buffer = c.model.replay_buffer
check("evaluation memory: the latest states of the replay buffer, newest first",
      np.allclose(c._get_surrogate_states()[0], buffer.observations[buffer.pos - 1, 0])
      and len(c._get_surrogate_states()) == min(c.params["surrogate_memory"], buffer.size()))
check("identical actors get the same surrogate fitness", len(set(c._get_surrogate_fitnesses([c.population[0], copy.deepcopy(c.population[0])]))) == 1)

for overrides, message in (({"surrogate": "generation", "use_sac": False}, "a surrogate without SAC"),
                           ({"surrogate": "generation", "real_every": 1}, "real_every 1"),
                           ({"surrogate": "sometimes"}, "an unknown surrogate"),
                           ({"candidate_source": "elsewhere"}, "an unknown candidate_source")):
    try:
        make_controller(**overrides)
        check(f"refuses {message}", False)
    except ValueError:
        check(f"refuses {message}", True)

actions = []
c = make_controller(seed=2, surrogate="generation", real_every=3)
protected = []
originalProtect = c._protect_elite
def protect_and_check():
    originalProtect()
    protected.append(c.bestActorId in c.actorIds)
c._protect_elite = protect_and_check
run_quiet(c, 200)
rows = c.generationRows
check("generation control: every real_every-th generation real, from generation 0",
      [row["evaluation"] for row in rows] == ["real" if g % 3 == 0 else "surrogate" for g in range(len(rows))])
episodesPerGeneration = np.diff([0] + [row["episodes"] for row in rows]).tolist()
check("generation control: surrogate generations run only SAC's own episode",
      all(e == (11 if row["evaluation"] == "real" else 1) for e, row in zip(episodesPerGeneration, rows)), str(episodesPerGeneration))
check("generation control: the best real actor is in the population after every surrogate generation (elite protection)",
      len(protected) > 0 and all(protected), f"{len(protected)} surrogate generations")
check("generation control: SAC's actor is injected only after real generations",
      all(not row["sac_injected"] for g, row in enumerate(rows) if g == 0 or rows[g - 1]["evaluation"] != "real"))
check("generation control: the best actor is chosen on real fitness only",
      round(c.bestActorFitness, 4) == max(row["best_fitness"] for row in rows if row["evaluation"] == "real"))
check("generation control: no Spearman in surrogate generations (no real fitness)",
      all(row["surrogate_spearman"] is None for row in rows if row["evaluation"] == "surrogate"))
check("generation control: more generations than ERL for the same episodes", len(rows) > 200 // 11, f"{len(rows)} generations")
first = c.Gs
c = make_controller(seed=2, surrogate="generation", real_every=3)
run_quiet(c, 200)
check("generation control: the same seed gives the same run", c.Gs == first)

actions = []
c = make_controller(seed=2, surrogate="individual")
elitesKept = []
originalPreselect = c._preselect
def preselect_and_check(startSeeds):
    before = [id(actor) for actor in c.population[:c.params["elites"]]]
    extras = originalPreselect(startSeeds)
    elitesKept.append(before == [id(actor) for actor in c.population[:c.params["elites"]]] and len(c.population) == c.params["pop_size"]
                      and len(c.actorIds) == len(c.fromSac) == c.params["pop_size"])
    return extras
c._preselect = preselect_and_check
run_quiet(c, 110)
rows = c.generationRows
check("individual control: every generation real, pop_size + SAC's episodes each",
      all(row["evaluation"] == "real" for row in rows) and [row["episodes"] for row in rows] == [11*(g + 1) for g in range(len(rows))])
check("individual control: preselection keeps the elites and the population size", len(elitesKept) == len(rows) - 1 and all(elitesKept))
places = c.params["pop_size"] - c.params["elites"]
check("individual control: no preselection before SAC has trained, then 0 to pop_size - elites extra candidates",
      rows[0]["preselected_extras"] is None and all(0 <= row["preselected_extras"] <= places for row in rows[1:]),
      str([row["preselected_extras"] for row in rows]))

actions = []
c = make_controller(seed=2, surrogate="individual", candidate_source="best")
parents = []
originalNoisyCopy = c._get_noisy_copy
def noisy_copy_and_check(parent):
    parents.append(parent is c.bestActor)
    child = originalNoisyCopy(parent)
    difference = max(float((a - b).detach().abs().max()) for (a, _), (b, _) in zip(operators.get_neuron_layers(child), operators.get_neuron_layers(parent)))
    parents[-1] = parents[-1] and 0 < difference < 0.1  # Noise of std 0.01
    return child
c._get_noisy_copy = noisy_copy_and_check
run_quiet(c, 110)
check("candidate_source best: the extra candidates are noisy copies of the best actor so far", len(parents) > 0 and all(parents),
      f"{len(parents)} candidates")


if "--slow" in sys.argv:
    print("--- Step 4 on MAR-AST: L0 with random_start each (slow)")
    folder = main_py("--solver", "erl", "--level", "L0", "--random-start", "each", "--n", "44", "--evaluate", "3",
                     "--name", "test_erl_each")
    episodes = read_csv(folder / "episodes.csv")
    blocks = [episodes[g*11:(g + 1)*11] for g in range(4)]
    populationSeeds = [{row["start_seed"] for row in block[:10]} for block in blocks]
    check("all 10 actors of a generation get the same start", all(len(seeds) == 1 for seeds in populationSeeds), str(populationSeeds))
    check("every generation gets a new start", len(set.union(*populationSeeds)) == 4)
    summary = json.loads((folder / "summary.json").read_text())
    check("--evaluate tests the best actor on unseen starts", summary.get("evaluation", {}).get("starts") == 3, str(summary.get("evaluation")))
    check("the trained policy (the best actor) is in the summary", "trained_policy" in summary)

print("-"*35)
print("All checks passed" if not failures else f"{len(failures)} failed: {failures}")
sys.exit(1 if failures else 0)
