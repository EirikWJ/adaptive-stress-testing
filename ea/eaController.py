import csv, json, math, multiprocessing, os, statistics

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plotOutput
from plotOutput import finish_figure
from ea import genome
from ea.fitness import evaluate, init_worker
from runLog import get_git_state

RESULT_COLUMNS = ("fitness", "collision_episodes", "best_reward", "closest_distance", "most_likely_collision_log_likelihood", "seconds")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
GENERATION_COLUMNS = ("generation", "best_fitness", "mean_fitness", "median_fitness", "std_fitness", "individuals_with_collision",
                      "collision_episodes", "diversity", "seconds")

class EAController:
    ''' Laursen's EA-MAST (MS thesis 2024 sec. 3.3): a GA whose fitness is a full MCTS run.
        Every population has exactly population_size individuals. Each of the generations
        iterations evaluates the population, picks parents by tournament, makes offspring by
        uniform crossover and Gaussian mutation, and replaces the whole population with them
        (no elitism). The population left after the last iteration is evaluated too, to report
        the fittest individual after termination.

        Files in resultsDir: settings.json, individuals.csv (one row per evaluation),
        generations.csv, checkpoint.json (to resume after the last finished generation),
        summary.json, the plots, and evaluations/g<generation>_i<index>/ with each MCTS run.
    '''

    def __init__(self, genotype, baseParams, eaParams, solverSettings, resultsDir, eaSeed = 0, workers = 1, showPlots = True) -> None:
        # solverSettings: the settings of every MCTS run as run() builds them. Each evaluation gets its own solver_seed
        self.showPlots = showPlots
        self.genotype = genotype
        self.genes = genome.GENES[genotype]
        self.baseParams = baseParams
        self.eaParams = eaParams
        self.solverSettings = solverSettings
        self.resultsDir = Path(resultsDir)
        self.eaSeed = eaSeed
        self.workers = workers
        from sim.marastInterface import MarAstSimInterface  # For the map checks of the start genes and the plots
        self.sim = MarAstSimInterface(params=baseParams)

    def is_on_map(self, north, east) -> bool:  # A start in Laursen's frame and units, on open water in our map?
        from sim.marast.scenario import is_on_open_water, laursen_to_world
        laursenParams = self.baseParams["laursen"]
        worldNorth, worldEast, _ = laursen_to_world(laursenParams, self.sim.ownRoute, north, east, 0.0)
        return is_on_open_water(self.sim.env.map, worldNorth, worldEast, laursenParams["land_clearance"])

    def run(self, resume = False) -> dict:
        lastGeneration = self.eaParams["generations"]  # Iterations 0 .. generations-1, then the final population is evaluated as generation `generations`
        if resume:
            generation, population, rng, self.bestEver, self.started = self._load_checkpoint()
            print(f'Resuming at generation {generation} of {lastGeneration}')
        else:
            generation, rng, self.bestEver, self.started = 0, np.random.default_rng(self.eaSeed), None, datetime.now()
            population = [genome.random_individual(self.genotype, self.eaParams, rng, self.is_on_map) for _ in range(self.eaParams["population_size"])]
            self._start_files()
        pool = None
        if self.workers > 1:  # spawn on every platform, so the workers behave the same on IDUN (Linux) as on Windows
            # One thread each for numpy's and PyTorch's math libraries in the workers (they read these when they start).
            # By default each worker would use every core, and the workers would slow each other down
            savedEnvironment = {key: os.environ.get(key) for key in THREAD_VARIABLES}
            os.environ.update({key: "1" for key in THREAD_VARIABLES})
            pool = multiprocessing.get_context("spawn").Pool(self.workers, initializer=init_worker)
            for key, value in savedEnvironment.items():  # This process keeps its own setting
                if value is None:
                    os.environ.pop(key)
                else:
                    os.environ[key] = value
        status = "finished"
        try:
            while generation <= lastGeneration:
                startTime = datetime.now()
                results = self._evaluate(population, generation, pool)
                self._record(generation, population, results, (datetime.now() - startTime).total_seconds())
                if generation < lastGeneration:
                    population = self._next_population(population, [result["fitness"] for result in results], rng)
                generation += 1
                self._save_checkpoint(generation, population, rng)
        except KeyboardInterrupt:
            status = "interrupted"
            print(f'\nInterrupted. Resume with --resume {self.resultsDir.name}')
        finally:
            if pool is not None:
                pool.terminate() if status == "interrupted" else pool.close()
                pool.join()
        summary = self._write_summary(status)
        if status == "finished":
            self._plot()
        return summary

    def _evaluate(self, population, generation, pool) -> list:
        tasks = []
        for index, individual in enumerate(population):
            mctsSeed = self.eaSeed*1_000_000 + generation*1000 + index  # Different for every evaluation, and the same when rerun
            settings = {**self.solverSettings, "solver_seed": mctsSeed,
                        "ea": {"genotype": self.genotype, "generation": generation, "index": index,
                               "individual": dict(zip(self.genes, individual))}}
            tasks.append({"individual": individual, "genotype": self.genotype, "base_params": self.baseParams, "settings": settings,
                          "top_episodes": self.eaParams["fitness_top_episodes"],
                          "run_dir": str(self.resultsDir / "evaluations" / f'g{generation:02}_i{index:02}')})
        results = pool.map(evaluate, tasks, chunksize=1) if pool is not None else [evaluate(task) for task in tasks]
        for task, result in zip(tasks, results):
            result["mcts_seed"] = task["settings"]["solver_seed"]
            result["folder"] = str(Path(task["run_dir"]).relative_to(self.resultsDir))
        return results

    def _next_population(self, population, fitnesses, rng) -> list:  # Tournament, uniform crossover, Gaussian mutation, all offspring replace the population
        offspring = []
        while len(offspring) < self.eaParams["population_size"]:
            parent1 = population[genome.tournament(fitnesses, self.eaParams, rng)]
            parent2 = population[genome.tournament(fitnesses, self.eaParams, rng)]
            for child in genome.crossover(parent1, parent2, self.eaParams, rng):
                child = genome.mutate(child, self.genotype, self.eaParams, rng)
                # Crossover can also put a start off the map or too close (e.g. north from one parent, east from the other), so repair after both
                offspring.append(genome.repair(child, self.genotype, self.eaParams, self.is_on_map))
        return offspring[:self.eaParams["population_size"]]

    def _record(self, generation, population, results, seconds) -> None:
        rows = []
        for index, (individual, result) in enumerate(zip(population, results)):
            rows.append({"generation": generation, "index": index, **dict(zip(self.genes, individual)), **result})
        with open(self.resultsDir / "individuals.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._individual_columns())
            writer.writerows(rows)
        fitnesses = [row["fitness"] for row in rows]
        generationRow = {"generation": generation, "best_fitness": max(fitnesses), "mean_fitness": round(statistics.mean(fitnesses), 3),
                         "median_fitness": round(statistics.median(fitnesses), 3), "std_fitness": round(statistics.pstdev(fitnesses), 3),
                         "individuals_with_collision": sum(row["collision_episodes"] > 0 for row in rows),
                         "collision_episodes": sum(row["collision_episodes"] for row in rows),
                         "diversity": round(genome.diversity(population, self.genotype), 4), "seconds": round(seconds, 1)}
        with open(self.resultsDir / "generations.csv", "a", newline="") as f:
            csv.DictWriter(f, fieldnames=GENERATION_COLUMNS).writerow(generationRow)
        best = max(rows, key=lambda row: row["fitness"])
        if self.bestEver is None or best["fitness"] > self.bestEver["fitness"]:
            self.bestEver = best
        label = "final population" if generation == self.eaParams["generations"] else f'generation {generation}'
        print(f'{label:>16} | best F {round(generationRow["best_fitness"], 1):>10} | mean F {round(generationRow["mean_fitness"], 1):>10} | '
              f'{generationRow["individuals_with_collision"]}/{len(rows)} with collisions | diversity {generationRow["diversity"]} | {round(seconds)} s')

    def _individual_columns(self) -> list:
        return ["generation", "index", *self.genes, *RESULT_COLUMNS, "mcts_seed", "folder"]

    def _start_files(self) -> None:
        self.resultsDir.mkdir(parents=True, exist_ok=True)
        with open(self.resultsDir / "individuals.csv", "w", newline="") as f:
            csv.writer(f).writerow(self._individual_columns())
        with open(self.resultsDir / "generations.csv", "w", newline="") as f:
            csv.writer(f).writerow(GENERATION_COLUMNS)

    def _save_checkpoint(self, nextGeneration, population, rng) -> None:  # After every finished generation, so a stopped job can resume
        checkpoint = {"next_generation": nextGeneration, "population": population, "rng_state": rng.bit_generator.state,
                      "best_ever": self.bestEver, "started": self.started.isoformat()}
        path = self.resultsDir / "checkpoint.json"
        temporary = path.with_suffix(".tmp")  # Write, then rename, so a kill while writing never leaves half a checkpoint
        with open(temporary, "w") as f:
            json.dump(checkpoint, f)
        temporary.replace(path)

    def _load_checkpoint(self) -> tuple:
        with open(self.resultsDir / "checkpoint.json") as f:
            checkpoint = json.load(f)
        nextGeneration = checkpoint["next_generation"]
        for fileName in ("individuals.csv", "generations.csv"):  # Drop rows of a generation that did not reach the checkpoint
            with open(self.resultsDir / fileName, newline="") as f:
                rows = list(csv.reader(f))
            with open(self.resultsDir / fileName, "w", newline="") as f:
                csv.writer(f).writerows([rows[0]] + [row for row in rows[1:] if int(row[0]) < nextGeneration])
        rng = np.random.default_rng()
        rng.bit_generator.state = checkpoint["rng_state"]
        return nextGeneration, checkpoint["population"], rng, checkpoint["best_ever"], datetime.fromisoformat(checkpoint["started"])

    def _read_individuals(self) -> list:
        with open(self.resultsDir / "individuals.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for key, value in row.items():
                if key != "folder" and value not in ("", None):
                    row[key] = float(value) if key not in ("generation", "index", "collision_episodes", "mcts_seed") else int(value)
        return rows

    def _write_summary(self, status) -> dict:
        rows = self._read_individuals()
        lastGeneration = max((row["generation"] for row in rows), default=None)
        finalPopulation = [row for row in rows if row["generation"] == lastGeneration]
        summary = {
            "status": status,
            "started": self.started.isoformat(timespec="seconds"),
            "git": get_git_state(),
            "runtime_seconds": round((datetime.now() - self.started).total_seconds(), 1),
            "genotype": self.genotype,
            "genes": list(self.genes),
            "ea_seed": self.eaSeed,
            "evaluations": len(rows),
            "generations_evaluated": 0 if lastGeneration is None else lastGeneration + 1,
            "evaluations_with_collision": sum(row["collision_episodes"] > 0 for row in rows),
            "best_ever": self.bestEver,
            "final_population_best": max(finalPopulation, key=lambda row: row["fitness"]) if finalPopulation else None,
            "final_population": finalPopulation,
        }
        with open(self.resultsDir / "summary.json", "w") as f:
            json.dump(summary, f, indent=4)
        return summary

    def replot(self) -> None:  # The plots of a finished (or stopped) run again, e.g. one copied from IDUN
        with open(self.resultsDir / "summary.json") as f:
            self.bestEver = json.load(f)["best_ever"]
        for oldPlot in self.resultsDir.glob("[0-9][0-9]_*.png"):  # The numbering can differ, so old plots would be left behind
            oldPlot.unlink()
        self._plot()

    def _plot(self) -> None:
        # Configured here, since each MCTS run configures the plots for its own folder (in this process when workers is 1)
        plotOutput.configure(self.resultsDir, self.showPlots)
        rows = self._read_individuals()
        generations = sorted({row["generation"] for row in rows})
        byGeneration = [[row for row in rows if row["generation"] == generation] for generation in generations]
        plt.plot(generations, [max(row["fitness"] for row in group) for group in byGeneration], marker="o", label="Best")
        plt.plot(generations, [statistics.mean(row["fitness"] for row in group) for group in byGeneration], marker="o", label="Mean")
        plt.xlabel("Generation (the last is the final population)")
        plt.ylabel("Fitness F (sum of the 10 best episode rewards)")
        plt.title(f'EA-MAST, genotype {self.genotype}')
        plt.legend()
        finish_figure("fitness_over_generations")
        self._plot_collisions()
        bounds = self.eaParams["bounds"]
        geneBounds = {"speed_mean": (bounds["speed_mean_low"], bounds["speed_mean_high"]), "speed_std": (0, None),
                      "heading_std": (0, None), "heading_mean": (0, 2*math.pi), "heading": (0, 2*math.pi)}
        fig, axes = plt.subplots(len(self.genes), 1, figsize=(8, 2.2*len(self.genes)), sharex=True, layout="constrained")
        for ax, gene in zip(axes, self.genes):
            ax.scatter([row["generation"] for row in rows], [row[gene] for row in rows], c=[row["fitness"] for row in rows], cmap="viridis", s=18)
            for bound in geneBounds.get(gene, ()):
                if bound is not None:
                    ax.axhline(bound, color="gray", linestyle="--", linewidth=1)
            ax.set_ylabel(gene)
        axes[-1].set_xlabel("Generation (colour: fitness, yellow is best. Dashed: bounds)")
        fig.suptitle(f'Genes per generation, genotype {self.genotype}')
        finish_figure("genes_over_generations")
        if self.genotype in ("s", "z"):
            self._plot_starts(rows)
        self._plot_best_episode()
        self._plot_top_individuals(rows)
        plotOutput.configure()

    def _plot_collisions(self) -> None:  # How many individuals found a collision, and how many episodes collided, per generation
        with open(self.resultsDir / "generations.csv", newline="") as f:
            generations = list(csv.DictReader(f))
        x = [int(row["generation"]) for row in generations]
        fig, (individualsAx, episodesAx) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
        individualsAx.bar(x, [int(row["individuals_with_collision"]) for row in generations], color="tab:green")
        individualsAx.set_ylim(0, self.eaParams["population_size"])
        individualsAx.set_ylabel("Individuals with\na collision")
        episodesAx.bar(x, [int(row["collision_episodes"]) for row in generations], color="tab:purple")
        episodesAx.set_ylabel("Collision episodes\n(all individuals)")
        episodesAx.set_xlabel("Generation (the last is the final population)")
        fig.suptitle(f'Collisions per generation, genotype {self.genotype} '
                     f'({self.eaParams["mcts_episodes"]} MCTS episodes per individual)')
        finish_figure("collisions_over_generations")

    def _plot_top_individuals(self, rows, count = 4) -> None:
        # The best episode of the fittest distinct individuals, side by side, to see whether they collide the same way.
        # Only individuals whose evaluation folder is here (e.g. not all are copied from IDUN)
        from sim.marastInterface import MarAstSimInterface
        chosen, seen = [], set()
        for row in sorted(rows, key=lambda row: row["fitness"], reverse=True):
            genes = tuple(round(row[gene], 6) for gene in self.genes)
            if genes in seen or not (self.resultsDir / row["folder"] / "summary.json").is_file():
                continue
            seen.add(genes)
            chosen.append(row)
            if len(chosen) == count:
                break
        if len(chosen) < 2:
            return
        columns = 2
        fig, axes = plt.subplots(math.ceil(len(chosen)/columns), columns, figsize=(12, 5*math.ceil(len(chosen)/columns)), layout="constrained")
        for ax, row in zip(np.ravel(axes), chosen):
            with open(self.resultsDir / row["folder"] / "summary.json") as f:
                trace = json.load(f)["best"]["trace"]
            sim = MarAstSimInterface(params=genome.to_params([row[gene] for gene in self.genes], self.genotype, self.baseParams))
            sim.set_state(trace)
            sim.draw_paths(ax, title=False, legend=False)
            geneTexts = [f'{gene} {round(row[gene], 2)}' for gene in self.genes]
            geneLines = "\n".join(", ".join(geneTexts[i:i + 4]) for i in range(0, len(geneTexts), 4))  # At most 4 genes per line
            ax.set_title(f'Generation {row["generation"]}, individual {row["index"]}: F = {round(row["fitness"])}\n'
                         f'{geneLines}\nEnded by: {sim.terminal_reason}', fontsize="small")
        for ax in np.ravel(axes)[len(chosen):]:
            ax.set_visible(False)
        fig.suptitle(f'Best episode of the {len(chosen)} fittest distinct individuals, genotype {self.genotype} (dots every '
                     f'{sim.get_time_marks()[1]} s: further apart is faster)')
        finish_figure("top_individuals")

    def _plot_starts(self, rows) -> None:  # Every evaluated start in the map, coloured by generation
        from sim.marast.scenario import laursen_to_world
        laursenParams, ownRoute = self.baseParams["laursen"], self.sim.ownRoute
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.plot(ownRoute[:, 1], ownRoute[:, 0], color="tab:blue", linewidth=3, alpha=0.5, label="Own ship route")
        minDistance = self.eaParams["bounds"]["min_start_distance"]*laursenParams["scale"]
        ax.add_patch(plt.Circle((ownRoute[0][1], ownRoute[0][0]), minDistance, color="tab:blue", alpha=0.1, linewidth=0))
        starts = np.array([laursen_to_world(laursenParams, ownRoute, row["north"], row["east"], row["heading"]) for row in rows])
        points = ax.scatter(starts[:, 1], starts[:, 0], c=[row["generation"] for row in rows], cmap="viridis", s=25, zorder=3)
        arrow = 300
        ax.quiver(starts[:, 1], starts[:, 0], arrow*np.sin(starts[:, 2]), arrow*np.cos(starts[:, 2]), angles="xy", scale_units="xy", scale=1,
                  width=0.002, alpha=0.5, zorder=2)
        best = laursen_to_world(laursenParams, ownRoute, self.bestEver["north"], self.bestEver["east"], self.bestEver["heading"])
        ax.scatter(best[1], best[0], marker="*", s=300, color="tab:red", zorder=4, label=f'Best ever (generation {self.bestEver["generation"]})')
        fig.colorbar(points, label="Generation")
        ax.set_aspect("equal")
        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        ax.set_title(f'Adversary starts of every evaluation, genotype {self.genotype}')
        ax.legend()
        finish_figure("starts")

    def _plot_best_episode(self) -> None:  # Replays the best episode of the best individual ever
        from sim.marastInterface import MarAstSimInterface
        if not (self.resultsDir / self.bestEver["folder"] / "summary.json").is_file():
            print(f'No replay of the best individual: {self.bestEver["folder"]} is not here')
            return
        with open(self.resultsDir / self.bestEver["folder"] / "summary.json") as f:
            trace = json.load(f)["best"]["trace"]
        individual = [self.bestEver[gene] for gene in self.genes]
        sim = MarAstSimInterface(params=genome.to_params(individual, self.genotype, self.baseParams))
        sim.set_state(trace)
        sim.plot()
