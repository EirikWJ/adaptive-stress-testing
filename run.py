import argparse, json, os, random, statistics

from datetime import datetime
from pathlib import Path

import plotOutput
from runLog import RunLog, get_outcome

REPO_ROOT = Path(__file__).resolve().parent
RUNS_DIR = REPO_ROOT / "results" / "runs"
LEVELS = ("L0_open_water", "L1_stangvik_local", "L2_stangvik_full",  # Parameter files in levels/
          "L0_laursen")  # L0 set up as Laursen's EA-MAST (MAST): his disturbance model, reward and MCTS settings
SOLVERS = ("mcts", "sac", "random", "erl")
MCTS_KEYS = ("expansion_coefficient", "expansion_exponentioal", "exploration_coefficient")  # What --mcts can set (see mcts/mctsController.py)
RANDOM_STARTS = (False, "once", "each")

# One entry point for every run:
#   from run import run, replay
#   run(simulator="marast", solver="sac", n=500, level="L1", random_start="each", swimmers=2)
#   replay()  # The best result of the latest run
# or from the terminal (see main.py):
#   uv run python main.py --solver sac --n 500 --level L1 --random-start each --swimmers 2
#   uv run python main.py --replay
# Each run gets its own folder results/runs/<name>/ with settings.json, episodes.csv (one row
# per training episode), summary.json, the crash states, the plots and (for SAC) the trained model.

def run(simulator = "marast",       # "marast" or "brage" (the simple boat simulator)
        solver = "mcts",            # "mcts", "sac", "random" (baseline: random actions) or "erl" (evolutionary RL, see erl/)
        n = 500,                    # Iterations (MCTS) or episodes (SAC, random, ERL: all episodes of the population count)
        level = None,               # MAR-AST: L0_open_water (default), L1_stangvik_local, L2_stangvik_full, or just "L0", "L1", "L2".
                                    # L0_laursen: Laursen's EA-MAST setup (MCTS or random only, fixed start)
        random_start = False,       # False: the level's fixed adversary start. "once": one random start from start_seed, the
                                    # same every episode. "each": a new random start every episode (start_seed, start_seed+1, ...)
        start_seed = 0,
        swimmers = 0,               # Number of swimmers. Swimmer i gets seed swimmer_seed + i
        swimmer_seed = 42,
        own_colav = True,           # False: the own ship never evades (like Brage's straight boat)
        collision_distance = None,  # [m]. None: the level's value (50 m)
        min_start_distance = None,  # [m] from the own ship's start to a random adversary start. None: the level's value (2000 m)
        solver_seed = 0,            # Seeds MCTS and random search (Python's random), SAC (network and exploration) and ERL (population, GA and SAC)
        evaluate = None,            # SAC or ERL with random_start "each": unseen starts to test the trained policy (ERL: best actor) on. None: 20
        show_plots = True,          # False: plots are only saved in the run's folder
        name = None,                # Folder name in results/runs/. None: <level>_<solver>_<date>_<time>
        erl_params = None,          # ERL: settings that replace parameters_erl.json's, e.g. {"surrogate": "generation"}
        mcts_params = None):        # MCTS: settings that replace the level's (or parameters.json's), e.g. {"exploration_coefficient": 1}
    if erl_params and solver != "erl":
        raise ValueError("erl_params (--erl) are only for solver erl")
    if mcts_params and solver != "mcts":
        raise ValueError("mcts_params (--mcts) are only for solver mcts")
    unknown = sorted(set(mcts_params or {}) - set(MCTS_KEYS))
    if unknown:
        raise ValueError(f'unknown MCTS setting(s) {unknown}. --mcts can set {list(MCTS_KEYS)}')
    level = _check_options(simulator, solver, n, level, random_start, swimmers, own_colav, collision_distance, min_start_distance, evaluate)
    if evaluate is None:
        evaluate = 20 if solver in ("sac", "erl") and random_start == "each" else 0
    settings = {"simulator": simulator, "solver": solver, "n": n, "level": level, "random_start": random_start,
                "start_seed": start_seed, "swimmers": swimmers, "swimmer_seed": swimmer_seed, "own_colav": own_colav,
                "collision_distance": collision_distance, "min_start_distance": min_start_distance, "solver_seed": solver_seed, "evaluate": evaluate,
                "erl_params": erl_params or {}, "mcts_params": mcts_params or {}}
    if simulator == "marast":
        params = get_marast_params(level, random_start, start_seed, swimmers, swimmer_seed, own_colav, collision_distance, min_start_distance)
    else:
        with open(REPO_ROOT / "parameters.json") as f:
            params = json.load(f)
    if name is None:
        name = _get_default_name(simulator, solver + _get_override_tag(erl_params) + _get_override_tag(mcts_params), level, solver_seed)
    print(f'Run {name}: {solver} on {level if simulator == "marast" else "Brage simulator"}, n = {n}')
    summary, _ = solve(settings, params, RUNS_DIR / name, show_plots)
    _print_summary(name, summary, simulator)
    return summary


def solve(settings, params, resultsDir, show_plots = False):
    ''' Runs the solver in settings (as run() builds them) on the simulator with params, and
        writes the run's folder resultsDir: settings.json, episodes.csv, summary.json, the crash
        states and the plots. Returns (summary, log), where log.rows holds every episode.
        Used by run(), and by the EA (ea/fitness.py) with params it has changed itself.
    '''
    simulator, solver, n, solver_seed, evaluate = (settings[key] for key in ("simulator", "solver", "n", "solver_seed", "evaluate"))
    resultsDir = Path(resultsDir)
    resultsDir.mkdir(parents=True, exist_ok=True)
    with open(resultsDir / "settings.json", "w") as f:
        json.dump({"run": settings, "params": params}, f, indent=4)
    plotOutput.configure(resultsDir, show_plots)
    simFactory = _get_sim_factory(simulator, params)
    log = RunLog(resultsDir, n)  # episodes.csv, and summary.json as soon as training is done
    if solver == "mcts":
        from mcts.mctsController import MCTSController
        random.seed(solver_seed)
        mctsParams = {**(params.get("mcts") or {}), **settings.get("mcts_params", {})}  # The level's own MCTS settings, if it has any, then --mcts
        controller = MCTSController(simFactory=simFactory, resultsDir=resultsDir, onEpisodeEnd=log.record, mctsParams=mctsParams)
    elif solver == "sac":
        from sac.sacController import SACController
        controller = SACController(simFactory=simFactory, seed=solver_seed, resultsDir=resultsDir, onEpisodeEnd=log.record)
    elif solver == "erl":
        from erl.erlController import ERLController
        controller = ERLController(simFactory=simFactory, seed=solver_seed, resultsDir=resultsDir, onEpisodeEnd=log.record,
                                   paramOverrides=settings.get("erl_params"))
    else:
        from randomsearch.randomSearchController import RandomSearchController
        controller = RandomSearchController(simFactory=simFactory, seed=solver_seed, resultsDir=resultsDir, onEpisodeEnd=log.record)
    try:
        controller.loop(n)  # Also shows the solver's plots
        if solver in ("sac", "erl") and controller.policyState is not None:  # ERL: its best actor
            log.extra["trained_policy"] = _get_policy_summary(controller, simFactory)
        if evaluate > 0:
            log.write_summary("evaluating")
            log.extra["evaluation"] = _get_evaluation_summary(controller.evaluate(evaluate))
    except KeyboardInterrupt:  # Ctrl+C: keep what the run found so far
        log.write_summary("interrupted")
        print(f'\nInterrupted. Results so far are in {resultsDir}')
        plotOutput.configure()
        raise
    summary = log.write_summary("finished")
    plotOutput.configure()
    return summary, log


def replay(trace = None, start_seed = None, name = None, show = True):
    ''' Replays an action trace with the settings of a run, prints the outcome and plots it.
        name: the run's folder in results/runs/. None: the latest run.
        trace: None replays the run's best trace (and its start seed).
        start_seed: needed with random starts that changed every episode, unless replaying the best trace.
    '''
    runDir = RUNS_DIR / name if name is not None else _get_latest_run()
    with open(runDir / "settings.json") as f:
        saved = json.load(f)
    if trace is None:
        with open(runDir / "summary.json") as f:
            best = json.load(f)["best"]
        trace = best["trace"]
        start_seed = best["start_seed"] if start_seed is None else start_seed
    sim = _get_sim_factory(saved["run"]["simulator"], saved["params"])()
    _set_state(sim, trace, start_seed)
    outcome = get_outcome(sim)
    print(f'Replay of {runDir.name}{"" if start_seed is None else f", start seed {start_seed}"}: {outcome}')
    plotOutput.configure(None, show)
    sim.plot()
    return outcome


def evolve(genotype,                # "d" (disturbance rules), "s" (start) or "z" (both): Laursen's three experiments
           level = "L0_laursen",    # A level with adversary_mode "laursen". Its laursen block holds the genes that are not evolved
           n = None,                # MCTS episodes per fitness evaluation. None: mcts_episodes in parameters_ea_laursen.json (1000)
           population = None,       # Individuals per population. None: Laursen's 10. Fewer only for quick tests
           generations = None,      # GA iterations. None: Laursen's 20
           workers = None,          # Evaluations run at the same time. None: SLURM_CPUS_PER_TASK, else the CPU count - 1, at most the population
           ea_seed = 0,             # Seeds the GA, and through it every MCTS run
           own_colav = True,
           show_plots = True,
           name = None,             # Folder name in results/runs/. None: <level>_ea-<genotype>_<date>_<time> (or _seed<N>_job<id> on Slurm)
           resume = None):          # Folder name of a stopped EA run: continue it after its last finished generation
    ''' Laursen's EA-MAST: a GA over his genotype d, s or z, where an individual's fitness is a
        full MCTS run on its scenario (see ea/eaController.py and parameters_ea_laursen.json) '''
    from ea.eaController import EAController
    if resume is not None:
        resultsDir = RUNS_DIR / resume
        with open(resultsDir / "settings.json") as f:
            saved = json.load(f)
        ea = saved["ea"]
        genotype, ea_seed, eaParams, solverSettings, params = ea["genotype"], ea["ea_seed"], saved["ea_params"], saved["solver_settings"], saved["params"]
    else:
        if genotype not in ("d", "s", "z"):
            raise ValueError(f'genotype must be "d", "s" or "z", not {genotype!r}')
        level = _get_level_name(level)
        params = get_marast_params(level, own_colav=own_colav)
        if params["adversary_mode"] != "laursen":
            raise ValueError(f'The EA needs a level with adversary_mode "laursen", such as L0_laursen, not {level}')
        with open(REPO_ROOT / "parameters_ea_laursen.json") as f:
            eaParams = json.load(f)
        for key, value in (("population_size", population), ("generations", generations), ("mcts_episodes", n)):
            if value is not None:
                eaParams[key] = value
        if eaParams["population_size"] < eaParams["tournament_size"]:
            raise ValueError(f'The population needs at least tournament_size = {eaParams["tournament_size"]} individuals')
        solverSettings = {"simulator": "marast", "solver": "mcts", "n": eaParams["mcts_episodes"], "level": level, "random_start": False,
                          "start_seed": 0, "swimmers": 0, "swimmer_seed": 42, "own_colav": own_colav, "collision_distance": None,
                          "min_start_distance": None, "solver_seed": None, "evaluate": 0}
        if name is None:
            name = _get_default_name("marast", f'ea-{genotype}', level, ea_seed)
        resultsDir = RUNS_DIR / name
        resultsDir.mkdir(parents=True, exist_ok=True)
        with open(resultsDir / "settings.json", "w") as f:
            json.dump({"ea": {"genotype": genotype, "ea_seed": ea_seed}, "ea_params": eaParams, "solver_settings": solverSettings,
                       "params": params}, f, indent=4)
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, (os.cpu_count() or 2) - 1)))
    workers = max(1, min(workers, eaParams["population_size"]))
    print(f'EA-MAST {resultsDir.name}: genotype {genotype}, {eaParams["population_size"]} individuals, {eaParams["generations"]} generations, '
          f'MCTS n = {eaParams["mcts_episodes"]}, {workers} workers')
    controller = EAController(genotype, params, eaParams, solverSettings, resultsDir, ea_seed, workers, show_plots)
    summary = controller.run(resume=resume is not None)
    best = summary["best_ever"]
    if best is not None:
        print(f'Best ever: generation {best["generation"]}, individual {best["index"]}, F = {round(best["fitness"], 1)}, '
              f'{best["collision_episodes"]} collision episodes, genes {[round(best[gene], 3) for gene in summary["genes"]]}')
    print(f'Results: {resultsDir}')
    return summary


def replot_evolution(name, show_plots = True) -> None:  # Makes the plots of an EA run again, e.g. one copied from IDUN
    from ea.eaController import EAController
    resultsDir = RUNS_DIR / name
    with open(resultsDir / "settings.json") as f:
        saved = json.load(f)
    controller = EAController(saved["ea"]["genotype"], saved["params"], saved["ea_params"], saved["solver_settings"], resultsDir,
                              saved["ea"]["ea_seed"], 1, show_plots)
    controller.replot()
    print(f'Plots: {resultsDir}')


def get_marast_params(level, random_start = False, start_seed = 0, swimmers = 0, swimmer_seed = 42,
                      own_colav = True, collision_distance = None, min_start_distance = None) -> dict:
    ''' The level's parameter file, with the run options applied '''
    with open(REPO_ROOT / "levels" / f'{level}.json') as f:
        params = json.load(f)
    if params["adversary_mode"] == "laursen":  # Its start is params["laursen"]["start"], not a free adversary start
        if random_start or min_start_distance is not None:
            raise ValueError(f'{level} has Laursen\'s fixed start (laursen.start in the level file), so random_start and '
                             f'min_start_distance do not apply')
    else:
        free = params["free_adversary"]
        if random_start:
            free["start"] = "random"
            free["randomise_start_each_episode"] = random_start == "each"
        free["start_seed"] = start_seed
        if min_start_distance is not None:
            free["min_start_distance"] = min_start_distance
    params["swimmers"]["count"] = swimmers
    params["swimmers"]["first_seed"] = swimmer_seed
    params["own_colav"] = "sbmpc" if own_colav else "none"
    if collision_distance is not None:
        params["collision_distance"] = collision_distance
    return params


def main_cli(argv = None) -> None:  # Terminal interface for run() and replay(), used by main.py
    parser = argparse.ArgumentParser(description="Run a solver on Brage's simulator or MAR-AST, or replay a run")
    parser.add_argument("--sim", default="marast", choices=("marast", "brage"))
    parser.add_argument("--solver", default="mcts", choices=SOLVERS)
    parser.add_argument("--n", type=int, help="iterations (MCTS) or episodes (SAC, random, ERL), default 500. With --evolve: MCTS episodes per evaluation, default 1000")
    parser.add_argument("--level", help="MAR-AST level: L0, L1, L2 or the full name (default L0), or L0_laursen (Laursen's EA-MAST setup)")
    parser.add_argument("--random-start", default="off", choices=("off", "once", "each"))
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--swimmers", type=int, default=0)
    parser.add_argument("--swimmer-seed", type=int, default=42)
    parser.add_argument("--no-colav", action="store_true", help="the own ship never evades")
    parser.add_argument("--collision-distance", type=float)
    parser.add_argument("--min-start-distance", type=float, help="from the own ship's start to a random adversary start [m] (default the level's, 2000)")
    parser.add_argument("--solver-seed", type=int, default=0)
    parser.add_argument("--evaluate", type=int, help="SAC or ERL with --random-start each: unseen starts to test on (default 20)")
    parser.add_argument("--erl", action="append", default=[], metavar="KEY=VALUE",
                        help="ERL: replace a setting of parameters_erl.json, e.g. --erl surrogate=generation --erl use_sac=false (repeatable)")
    parser.add_argument("--mcts", action="append", default=[], metavar="KEY=VALUE",
                        help=f'MCTS: replace a setting of the level (or parameters.json), one of {", ".join(MCTS_KEYS)}, e.g. --mcts exploration_coefficient=1 (repeatable)')
    parser.add_argument("--no-plots", action="store_true", help="only save the plots in the run's folder")
    parser.add_argument("--name", help="the run's folder name in results/runs/ (for --replay: which run, default the latest)")
    parser.add_argument("--replay", action="store_true", help="replay the best trace of a run (or --trace) instead of running")
    parser.add_argument("--trace", help="with --replay: an action trace, e.g. \"[0.5, 0.2, 0.9]\"")
    parser.add_argument("--evolve", choices=("d", "s", "z"), help="run Laursen's EA-MAST with genotype d, s or z (level L0_laursen, "
                        "--solver-seed seeds the GA) instead of a single solver run")
    parser.add_argument("--population", type=int, help="with --evolve: individuals per population (default Laursen's 10)")
    parser.add_argument("--generations", type=int, help="with --evolve: GA iterations (default Laursen's 20)")
    parser.add_argument("--workers", type=int, help="with --evolve: evaluations at the same time (default SLURM_CPUS_PER_TASK or CPUs - 1)")
    parser.add_argument("--resume", metavar="NAME", help="continue the stopped EA run results/runs/NAME after its last finished generation")
    parser.add_argument("--replot", metavar="NAME", help="make the plots of the EA run results/runs/NAME again (e.g. after copying it from IDUN)")
    args = parser.parse_args(argv)
    if args.replot:
        replot_evolution(args.replot, show_plots=not args.no_plots)
        return
    if args.replay:
        replay(json.loads(args.trace) if args.trace else None, args.start_seed if args.trace else None, args.name)
        return
    if args.evolve or args.resume:
        evolve(args.evolve, level=args.level or "L0_laursen", n=args.n, population=args.population, generations=args.generations,
               workers=args.workers, ea_seed=args.solver_seed, own_colav=not args.no_colav, show_plots=not args.no_plots,
               name=args.name, resume=args.resume)
        return
    run(simulator=args.sim, solver=args.solver, n=500 if args.n is None else args.n, level=args.level,
        random_start=False if args.random_start == "off" else args.random_start, start_seed=args.start_seed,
        swimmers=args.swimmers, swimmer_seed=args.swimmer_seed, own_colav=not args.no_colav,
        collision_distance=args.collision_distance, min_start_distance=args.min_start_distance, solver_seed=args.solver_seed, evaluate=args.evaluate,
        show_plots=not args.no_plots, name=args.name, erl_params=_parse_overrides(args.erl, "--erl"),
        mcts_params=_parse_overrides(args.mcts, "--mcts"))


def _parse_overrides(items, option) -> dict:  # ["surrogate=generation", "use_sac=false"] -> {"surrogate": "generation", "use_sac": False}
    params = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f'{option} takes KEY=VALUE, not {item!r}')
        try:
            params[key] = json.loads(value)  # Numbers, true/false, null
        except json.JSONDecodeError:
            params[key] = value  # A plain word, e.g. generation
    return params


def _get_override_tag(overrides) -> str:  # For the run's folder name, e.g. "-surrogate-generation" for {"surrogate": "generation"}
    return "".join(f'-{key.replace("_", "")}-{str(value).lower()}' for key, value in (overrides or {}).items())


def _check_options(simulator, solver, n, level, random_start, swimmers, own_colav, collision_distance, min_start_distance, evaluate) -> str:
    # Returns the full level name. Raises ValueError for options that cannot work together
    if simulator not in ("marast", "brage"):
        raise ValueError(f'simulator must be "marast" or "brage", not {simulator!r}')
    if solver not in SOLVERS:
        raise ValueError(f'solver must be one of {SOLVERS}, not {solver!r}')
    if random_start not in RANDOM_STARTS:
        raise ValueError(f'random_start must be False, "once" or "each", not {random_start!r}')
    if n < 1:
        raise ValueError("n must be at least 1")
    if simulator == "brage":
        notInBrage = {"level": level is not None, "random_start": random_start is not False, "swimmers": swimmers > 0,
                      "own_colav": not own_colav, "collision_distance": collision_distance is not None,
                      "min_start_distance": min_start_distance is not None}
        used = [option for option, isUsed in notInBrage.items() if isUsed]
        if used:
            raise ValueError(f'Brage\'s simulator has no {", ".join(used)}. These options are only for MAR-AST')
    else:
        level = _get_level_name(level)
    if level == "L0_laursen" and solver in ("sac", "erl"):
        raise ValueError('L0_laursen turns each action seed into a random generator seed (as MAST), so neighbouring actions give '
                         'unrelated disturbances, which a policy (SAC, ERL) cannot learn from. Use "mcts" (as Laursen) or "random"')
    if solver == "mcts" and random_start == "each":
        raise ValueError('MCTS needs the same start every iteration, since its tree assumes it. Use random_start "once" or False')
    if evaluate and not (solver in ("sac", "erl") and random_start == "each"):
        raise ValueError('evaluate tests a trained policy (SAC, or the best actor of ERL) on unseen starts, so it needs solver "sac" or "erl" '
                         'and random_start "each"')
    if swimmers < 0:
        raise ValueError("swimmers cannot be negative")
    return level


def _get_level_name(level) -> str:  # "L1" -> "L1_stangvik_local". None -> L0
    if level is None:
        return LEVELS[0]
    for name in LEVELS:
        if level in (name, name.split("_")[0]):
            return name
    raise ValueError(f'Unknown level {level!r}. Choose one of {LEVELS} (or just L0, L1, L2)')


def _get_default_name(simulator, solver, level, solver_seed) -> str:
    # <level>_<solver>_<date>_<time>. In a Slurm job array (e.g. on IDUN) the tasks start at the same
    # time, so there it is <level>_<solver>_seed<solver seed>_job<array job id> instead, which also
    # keeps the runs of one array together
    base = f'{level if simulator == "marast" else "brage"}_{solver}'
    arrayJob = os.environ.get("SLURM_ARRAY_JOB_ID")
    if arrayJob is not None:
        return f'{base}_seed{solver_seed}_job{arrayJob}'
    return f'{base}_{datetime.now():%Y-%m-%d_%H-%M-%S}'


def _get_sim_factory(simulator, params):
    if simulator == "brage":
        from sim.simInterface import SimInterface
        return SimInterface  # Reads parameters.json itself
    from sim.marastInterface import MarAstSimInterface
    return lambda: MarAstSimInterface(params=params)


def _set_state(sim, trace, startSeed) -> None:  # SimInterface has no start seed
    if startSeed is None:
        sim.set_state(trace)
    else:
        sim.set_state(trace, startSeed)


def _get_policy_summary(controller, simFactory) -> dict:  # SAC's trained policy, run once without exploration after training
    trace = [float(seed) for seed in controller.policyState]
    sim = simFactory()
    _set_state(sim, trace, controller.policyStartSeed)
    return {"start_seed": controller.policyStartSeed, "reward": round(float(controller.policyReward), 4), **get_outcome(sim),
            "actions": len(trace), "trace": trace}


def _get_evaluation_summary(evaluation) -> dict:  # From SACController.evaluate(): (start seed, collision, reward, closest distance) per start
    return {
        "starts": len(evaluation),
        "start_seeds": f'{evaluation[0][0]} to {evaluation[-1][0]}',
        "collisions": sum(bool(collided) for _, collided, _, _ in evaluation),
        "median_reward": round(statistics.median(float(G) for _, _, G, _ in evaluation), 3),
        "median_closest_distance": round(statistics.median(float(d) for _, _, _, d in evaluation), 1),
        "results": [{"start_seed": startSeed, "collision": bool(collided), "reward": round(float(G), 3), "closest_distance": round(float(d), 1)}
                    for startSeed, collided, G, d in evaluation]}


def _print_summary(name, summary, simulator) -> None:
    unit = "m" if simulator == "marast" else "units"
    best = summary["best"]
    print("="*35)
    print(f'{"Run":<25} | {name}')
    print(f'{"Runtime":<25} | {summary["runtime_seconds"]} s ({round(summary["runtime_seconds"]/summary["episodes"], 2)} s per episode)')
    print(f'{"Episodes with collision":<25} | {summary["collision_episodes"]} of {summary["episodes"]} ({summary["unique_collision_traces"]} unique)')
    startText = lambda episode: "" if episode["start_seed"] is None else f', start seed {episode["start_seed"]}'
    first = summary["first_collision"]
    firstText = "none" if first is None else f'episode {first["episode"]}, after {first["seconds_into_run"]} s'
    print(f'{"First collision":<25} | {firstText}')
    print(f'{"Best reward":<25} | {best["reward"]} (closest {best["closest_distance"]} {unit}, {best["terminal_reason"]}{startText(best)})')
    likely = summary["most_likely_collision"]
    if likely is not None:
        print(f'{"Most likely collision":<25} | episode {likely["episode"]}, log-likelihood {likely["log_likelihood"]}{startText(likely)}')
    progress = summary["progress"]
    print(f'{"Mean reward first 10 %":<25} | {progress["first_10_percent"]["mean_reward"]}, last 10 %: {progress["last_10_percent"]["mean_reward"]}')
    print(f'{"Episodes ended by":<25} | {summary["terminal_reasons"]}')
    if "trained_policy" in summary:
        policy = summary["trained_policy"]
        print(f'{"Trained policy":<25} | reward {policy["reward"]}, closest {policy["closest_distance"]} {unit} ({policy["terminal_reason"]})')
    if "evaluation" in summary:
        evaluation = summary["evaluation"]
        print(f'{"Evaluation":<25} | {evaluation["collisions"]} collisions on {evaluation["starts"]} unseen starts, '
              f'median closest {evaluation["median_closest_distance"]} {unit}')
    print(f'{"Results":<25} | {RUNS_DIR / name}')
    print("="*35)


def _get_latest_run() -> Path:
    runs = [folder for folder in RUNS_DIR.glob("*") if (folder / "summary.json").is_file()]
    if not runs:
        raise FileNotFoundError(f'No finished runs in {RUNS_DIR}')
    return max(runs, key=lambda folder: (folder / "summary.json").stat().st_mtime)
