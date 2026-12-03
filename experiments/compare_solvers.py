"""Compares the solvers' Slurm job-array runs in results/runs/, per level (or Brage's simulator).

A run folder is <level>_<solver tag>_seed<i>_job<array job id> (see run.py), e.g.
L1_stangvik_local_erl-surrogate-generation_seed3_job26406992. Runs with the same level and
solver tag are one group (its seeds). Only finished runs count (summary.json status "finished").

The groups are split into families (FAMILIES: the solvers, the surrogate's real_every and the MCTS
settings), each compared on its own. For every level it writes to results/comparison/:
  summary_<level>.csv             one row per group: mean and std over the seeds
  tests_<level><family>.csv       the family's baselines against every other group of the family:
                                  Mann-Whitney U (two-sided) with Vargha-Delaney A12 and Holm-corrected
                                  p (within the family), and Fisher's exact test on how many runs found
                                  a collision
  curves_<level><family>.png      cumulative collisions over the episodes (median and quartiles over
                                  the seeds), and the share of runs that have found a collision
  ranking_<level><family>.png     how well SAC's critic ranks the ERL population (Spearman rho per generation)
(<family> is "" for the solvers, "_realevery" or "_mcts") and prints the tables.

Run from the repo root:  uv run python experiments/compare_solvers.py [pattern]
pattern: only folders matching this glob, e.g. "L1_*" (default: every job-array run)
"""
import csv, json, re, statistics, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")  # Never open plot windows
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

RUNS_DIR = REPO / "results" / "runs"
OUT_DIR = REPO / "results" / "comparison"
LEVELS = ("L0_open_water", "L1_stangvik_local", "L2_stangvik_full", "L0_laursen", "brage")
FOLDER = re.compile(r"^(?P<level>" + "|".join(LEVELS) + r")_(?P<tag>.+)_seed(?P<seed>\d+)_job(?P<job>\d+)$")
# Readable names for the solver tags. Other tags (e.g. a sweep) keep their tag as name
NAMES = {"random": "Random", "mcts": "MCTS", "sac": "SAC", "erl-usesac-false": "GA only", "erl": "ERL",
         "erl-surrogate-generation": "ERL + surrogate",
         "erl-surrogate-generation-realevery-3": "ERL + surrogate, R=3",
         "erl-surrogate-generation-realevery-4": "ERL + surrogate, R=4",
         "mcts-explorationcoefficient-1": "MCTS, c=1",
         "mcts-explorationcoefficient-32": "MCTS, c=32",
         "mcts-explorationcoefficient-1-expansioncoefficient-10-expansionexponentioal-0.7": "MCTS, Laursen (c=1, k=10, a=0.7)"}
# Fixed colour per group, never by rank (reference palette, light mode). Groups that share a figure differ
COLOURS = {"ERL + surrogate": "#2a78d6", "ERL": "#eb6834", "GA only": "#1baf7a", "SAC": "#eda100", "MCTS": "#e87ba4",
           "Random": "#6250d6", "ERL + surrogate, R=3": "#008300", "ERL + surrogate, R=4": "#e34948",
           "MCTS, c=1": "#2a78d6", "MCTS, c=32": "#1baf7a", "MCTS, Laursen (c=1, k=10, a=0.7)": "#eda100"}
OTHER_COLOURS = ["#008300", "#e34948", "#6250d6", "#1baf7a"]
# Each family is compared on its own: its tests (Holm within the family) and figures. Groups in no family join "solvers".
# (name, groups in order, baselines tested against every other group of the family, file suffix)
FAMILIES = (
    ("solvers", ["ERL + surrogate", "ERL", "GA only", "SAC", "MCTS", "Random"], ("ERL + surrogate", "ERL"), ""),
    ("real_every (surrogate default R=2; ERL is R=1)", ["ERL + surrogate", "ERL + surrogate, R=3", "ERL + surrogate, R=4", "ERL"],
     ("ERL + surrogate", "ERL"), "_realevery"),
    ("MCTS settings (default c=8, k=0.5, a=0.6)", ["MCTS", "MCTS, c=1", "MCTS, c=32", "MCTS, Laursen (c=1, k=10, a=0.7)"],
     ("MCTS",), "_mcts"),
)
METRICS = (  # (key, column title, higher is better)
    ("collisions", "collision episodes", True),
    ("first", "first collision (episode)", False),
    ("logp", "most likely collision (log p)", True),
    ("scenarios", "distinct collision scenarios", True),
    ("spread", "collision path spread (m)", True),
)


def get_name(tag) -> str:
    return NAMES.get(tag, tag)


def load_runs(pattern) -> dict:  # {level: {group name: [run, ...]}}
    levels = defaultdict(lambda: defaultdict(list))
    for runDir in sorted(RUNS_DIR.glob(pattern)):
        match = FOLDER.match(runDir.name)
        if not match or not (runDir / "summary.json").is_file():
            continue
        with open(runDir / "summary.json") as f:
            summary = json.load(f)
        if summary["status"] != "finished":
            print(f'Skipped {runDir.name}: {summary["status"]}')
            continue
        levels[match["level"]][get_name(match["tag"])].append(get_run(runDir, summary))
    return levels


def get_run(runDir, summary) -> dict:
    likely, first, spread = summary.get("most_likely_collision"), summary["first_collision"], summary.get("diversity") or {}
    with open(runDir / "episodes.csv") as f:
        collisions = [row["collision"] == "True" for row in csv.DictReader(f)]
    run = {"name": runDir.name, "collisions": summary["collision_episodes"], "found": summary["collision_episodes"] > 0,
           "first": None if first is None else first["episode"], "logp": None if likely is None else likely["log_likelihood"],
           "scenarios": spread.get("distinct_collision_scenarios"), "spread": spread.get("collision_path_diversity_m"),
           "hours": summary["runtime_seconds"]/3600, "episodes": summary["episodes"], "curve": np.cumsum(collisions)}
    generations = runDir / "generations.csv"
    if generations.is_file():
        with open(generations) as f:
            rows = list(csv.DictReader(f))
        run["rho"] = [(int(row["generation"]), float(row["surrogate_spearman"])) for row in rows if row.get("surrogate_spearman")]
        run["generations"] = len(rows)
    return run


def get_families(groups) -> list:  # [(name, ordered groups, baselines, suffix)] with at least two groups of the level
    known = {name for _, members, _, _ in FAMILIES for name in members}
    others = sorted(name for name in groups if name not in known)
    solvers = FAMILIES[0][1]
    families = []
    for family, members, baselines, suffix in FAMILIES:
        order = [name for name in members if name in groups] + (others if family == "solvers" else [])
        if family != "solvers" and all(name in solvers for name in order):
            continue  # None of the family's own variants ran on this level: the solvers already compare these
        if len(order) > 1:
            families.append((family, order, baselines, suffix))
    return families


def get_ordered(groups) -> list:  # Every group once, in family order
    order = []
    for _, members, _, _ in get_families(groups):
        order += [name for name in members if name not in order]
    return order + sorted(name for name in groups if name not in order)


def get_colour(name, order) -> str:
    if name in COLOURS:
        return COLOURS[name]
    return OTHER_COLOURS[[n for n in order if n not in COLOURS].index(name) % len(OTHER_COLOURS)]


def get_a12(x, y) -> float:  # Vargha-Delaney A12: the probability that a value from x is larger than one from y (ties count half)
    larger = sum((a > b) + 0.5*(a == b) for a in x for b in y)
    return larger/(len(x)*len(y))


def get_holm(pValues) -> list:  # Holm-Bonferroni adjusted p-values, in the input order
    order = sorted(range(len(pValues)), key=lambda i: pValues[i])
    adjusted, running = [0.0]*len(pValues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pValues) - rank)*pValues[i]))
        adjusted[i] = running
    return adjusted


def mean_std(values) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return ""
    return f'{statistics.mean(values):.4g} ± {statistics.stdev(values) if len(values) > 1 else 0:.2g}'


def write_summary(level, groups, order) -> None:
    columns = ["solver", "runs", "runs with collision", "hours per run"] + [title for _, title, _ in METRICS] + ["critic rho"]
    rows = []
    for name in order:
        runs = groups[name]
        row = {"solver": name, "runs": len(runs), "runs with collision": sum(run["found"] for run in runs),
               "hours per run": mean_std([run["hours"] for run in runs])}
        for key, title, _ in METRICS:
            values = [run[key] for run in runs if run[key] is not None]
            row[title] = mean_std(values) + (f' (n={len(values)})' if 0 < len(values) < len(runs) else "")
        rhos = [statistics.mean(r for _, r in run["rho"]) for run in runs if run.get("rho")]
        row["critic rho"] = mean_std(rhos)
        rows.append(row)
    write_csv(OUT_DIR / f'summary_{level}.csv', columns, rows)
    print_table(f'{level}: mean ± std over the seeds (n = runs with a value, where not all)', columns, rows)


def write_tests(level, groups, family, order, baselines, suffix) -> None:
    tests = []
    for baseline in (name for name in baselines if name in order):
        for other in order:
            if other == baseline or (other in baselines and baselines.index(other) < baselines.index(baseline)):
                continue  # Each pair once
            x, y = groups[baseline], groups[other]
            foundX, foundY = sum(run["found"] for run in x), sum(run["found"] for run in y)
            tests.append({"pair": f'{baseline} vs {other}', "metric": "runs with collision", "a": f'{foundX}/{len(x)}', "b": f'{foundY}/{len(y)}',
                          "A12": "", "p": fisher_exact([[foundX, len(x) - foundX], [foundY, len(y) - foundY]])[1]})
            for key, title, _ in METRICS:
                a = [run[key] for run in x if run[key] is not None]
                b = [run[key] for run in y if run[key] is not None]
                if len(a) < 3 or len(b) < 3 or len(set(a + b)) == 1:
                    continue  # Too few runs with a value (e.g. no collisions) to test
                tests.append({"pair": f'{baseline} vs {other}', "metric": title, "a": f'{statistics.median(a):.4g}', "b": f'{statistics.median(b):.4g}',
                              "A12": round(get_a12(a, b), 2), "p": mannwhitneyu(a, b, alternative="two-sided").pvalue})
    for test, adjusted in zip(tests, get_holm([test["p"] for test in tests])):
        test["p Holm"] = adjusted
        test["significant"] = "*" if adjusted < 0.05 else ""
        test["p"], test["p Holm"] = f'{test["p"]:.4f}', f'{adjusted:.4f}'
    columns = ["pair", "metric", "a", "b", "A12", "p", "p Holm", "significant"]
    write_csv(OUT_DIR / f'tests_{level}{suffix}.csv', columns, tests)
    print_table(f'{level}, {family}: tests. a, b: medians (runs with collision: counts). A12: P(a > b). Fisher (runs with collision) '
                f'and Mann-Whitney U, Holm over the {len(tests)} tests of the family', columns, tests)


def plot_curves(level, groups, family, order, suffix) -> None:
    figure, (collisionAxis, foundAxis) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in order:
        runs = groups[name]
        length = min(len(run["curve"]) for run in runs)
        curves = np.array([run["curve"][:length] for run in runs])
        episodes = np.arange(1, length + 1)
        colour = get_colour(name, order)
        collisionAxis.plot(episodes, np.median(curves, axis=0), color=colour, linewidth=2, label=name)
        collisionAxis.fill_between(episodes, *np.percentile(curves, [25, 75], axis=0), color=colour, alpha=0.15, linewidth=0)
        foundAxis.plot(episodes, (curves > 0).mean(axis=0), color=colour, linewidth=2, label=name)
    collisionAxis.set_title("Cumulative collision episodes (median, quartiles over the seeds)")
    collisionAxis.set_ylabel("Collision episodes")
    foundAxis.set_title("Share of runs that have found a collision")
    foundAxis.set_ylabel("Share of runs")
    foundAxis.set_ylim(-0.02, 1.02)
    for axis in (collisionAxis, foundAxis):
        axis.set_xlabel("Episode")
        axis.grid(alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    foundAxis.legend(fontsize="small", loc="lower right", frameon=False)
    figure.suptitle(f'{level}: {family}')
    figure.tight_layout()
    figure.savefig(OUT_DIR / f'curves_{level}{suffix}.png', dpi=150)
    plt.close(figure)


def plot_ranking(level, groups, family, order, suffix) -> None:
    names = [name for name in order if any(run.get("rho") for run in groups[name])]
    if not names:
        return
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for name in names:
        perGeneration = defaultdict(list)
        for run in groups[name]:
            for generation, rho in run.get("rho", []):
                perGeneration[generation].append(rho)
        generations = sorted(perGeneration)
        axis.plot(generations, [statistics.median(perGeneration[g]) for g in generations], color=get_colour(name, order),
                  linewidth=2, label=name)
    axis.axhline(0, color="gray", linewidth=1)
    axis.set_ylim(-1, 1)
    axis.set_xlabel("Generation")
    axis.set_ylabel("Spearman rho, critic vs real fitness (median over seeds)")
    axis.set_title(f'{level}: how well SAC\'s critic ranks the population\n{family}', fontsize="medium")
    axis.grid(alpha=0.3)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize="small", loc="lower right", frameon=False)
    figure.tight_layout()
    figure.savefig(OUT_DIR / f'ranking_{level}{suffix}.png', dpi=150)
    plt.close(figure)


def write_csv(path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def print_table(title, columns, rows) -> None:
    widths = {column: max(len(column), *(len(str(row.get(column, ""))) for row in rows)) for column in columns}
    print(f'\n{title}')
    print("  ".join(column.ljust(widths[column]) for column in columns))
    for row in rows:
        print("  ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns))


if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else "*_job*"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    levels = load_runs(pattern)
    if not levels:
        sys.exit(f'No finished job-array runs match {pattern!r} in {RUNS_DIR}')
    for level in sorted(levels):
        groups = levels[level]
        order = get_ordered(groups)
        write_summary(level, groups, order)
        for family, familyOrder, baselines, suffix in get_families(groups):
            write_tests(level, groups, family, familyOrder, baselines, suffix)
            plot_curves(level, groups, family, familyOrder, suffix)
            plot_ranking(level, groups, family, familyOrder, suffix)
    print(f'\nSaved in {OUT_DIR}')
