"""Draws the collisions each solver found in one typical run, for comparing their diversity by eye.

For every solver group of a level (as in compare_solvers.py) it picks the run with the median
number of distinct collision scenarios among the runs that found a collision, and draws every
collision episode's path of that run: the adversary's position relative to the own ship
(paths.jsonl, see diversity.py), from the start (thin end) to the collision at the origin.
All panels share their axes (not to scale: the paths are much longer than wide).

Writes results/comparison/collision_paths_<level>.png.

Run from the repo root:  uv run python experiments/plot_collision_paths.py [level]   (default L1_stangvik_local)
"""
import json, sys

import matplotlib
matplotlib.use("Agg")  # Never open plot windows
import matplotlib.pyplot as plt

from compare_solvers import COLOURS, FAMILIES, OUT_DIR, load_runs

SOLVERS = FAMILIES[0][1]


def get_typical_run(runs) -> dict:  # The run with the median number of scenarios among those that found a collision
    found = sorted((run for run in runs if run["found"]), key=lambda run: run["scenarios"])
    return found[(len(found) - 1)//2] if found else None


def get_collision_paths(runName) -> list:
    from compare_solvers import RUNS_DIR
    with open(RUNS_DIR / runName / "paths.jsonl") as f:
        episodes = [json.loads(line) for line in f]
    return [episode["path"] for episode in episodes if episode["collision"]]


def plot(level) -> None:
    groups = load_runs(f'{level}_*_job*')[level]
    names = [name for name in SOLVERS if name in groups]
    figure, axes = plt.subplots(2, (len(names) + 1)//2, figsize=(5.5*((len(names) + 1)//2), 6.5), sharex=True, sharey=True)
    for axis, name in zip(axes.flat, names):
        runs = groups[name]
        run = get_typical_run(runs)
        found = sum(r["found"] for r in runs)
        if run is None:
            axis.set_title(f'{name}\nno collisions in {len(runs)} runs', fontsize="medium")
        else:
            paths = get_collision_paths(run["name"])
            alpha = min(0.9, max(0.2, 2/len(paths)**0.5))  # Few paths: clearly visible. Many: their overlap shows where they gather
            for path in paths:
                east, north = [p[1] for p in path], [p[0] for p in path]
                axis.plot(east, north, color=COLOURS[name], linewidth=1, alpha=alpha)
                axis.plot(east[0], north[0], "o", color=COLOURS[name], markersize=3, alpha=alpha)
            axis.set_title(f'{name}: {run["scenarios"]} scenario{"s"*(run["scenarios"] != 1)}, {len(paths)} collision{"s"*(len(paths) != 1)}\n'
                           f'(seed {run["name"].split("_seed")[1].split("_")[0]}; median of the {found}/{len(runs)} runs with a collision)',
                           fontsize="medium")
        axis.plot(0, 0, marker="s", color="black", markersize=6)
        axis.grid(alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("East of the own ship [m]")
    for axis in axes[:, 0]:
        axis.set_ylabel("North of the own ship [m]")
    figure.suptitle(f'{level}: the collisions of one typical run per solver (adversary relative to the own ship, '
                    'dot: start, square: own ship)')
    figure.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_DIR / f'collision_paths_{level}.png', dpi=150)
    plt.close(figure)
    print(f'Saved {OUT_DIR / f"collision_paths_{level}.png"}')


if __name__ == "__main__":
    plot(sys.argv[1] if len(sys.argv) > 1 else "L1_stangvik_local")
