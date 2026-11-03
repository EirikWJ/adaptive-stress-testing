import contextlib, time

from pathlib import Path

from ea.genome import to_params

def init_worker() -> None:  # Each worker process only saves plots, it never shows them
    import matplotlib
    matplotlib.use("Agg")


def evaluate(task) -> dict:
    ''' Laursen's fitness: one full MCTS run (mcts_episodes episodes) on the scenario of an
        individual, F = the sum of the top_episodes highest episode rewards. task is a dict
        (it is sent to a worker process): individual, genotype, base_params, settings (as run()
        builds them, with the MCTS seed of this evaluation), top_episodes and run_dir. The MCTS
        run gets its own folder run_dir like any run, and its printing goes to output.txt there.
    '''
    from run import solve  # Here, so that importing this module in a new worker process stays cheap
    runDir = Path(task["run_dir"])
    runDir.mkdir(parents=True, exist_ok=True)
    params = to_params(task["individual"], task["genotype"], task["base_params"])
    start = time.time()
    with open(runDir / "output.txt", "w") as output, contextlib.redirect_stdout(output):
        summary, log = solve(task["settings"], params, runDir, show_plots=False)
    rewards = sorted((row["reward"] for row in log.rows), reverse=True)
    return {"fitness": float(sum(rewards[:task["top_episodes"]])),
            "collision_episodes": summary["collision_episodes"],
            "best_reward": summary["best"]["reward"],
            "closest_distance": min(row["closest_distance"] for row in log.rows),
            "most_likely_collision_log_likelihood": None if summary["most_likely_collision"] is None else summary["most_likely_collision"]["log_likelihood"],
            "seconds": round(time.time() - start, 1)}
