import copy, csv, json, math

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from plotOutput import finish_figure

from erl import operators
from sac.astEnv import AstEnv
from sac.sacController import make_sac
from sim.simInterface import SimInterface

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATION_COLUMNS = ("generation", "episodes", "best_fitness", "mean_fitness", "worst_fitness", "collisions", "best_actor", "seconds")

class ERLController:
    ''' Evolutionary Reinforcement Learning as an AST solver (papers/erl-ast-spec.md): a population
        of deterministic adversary policies, evolved by ERL's GA (erl/operators.py). Every
        generation each actor runs episodes_per_eval episodes, its fitness is their mean return,
        and the GA makes the next population. Every episode counts towards n in loop(n) and is
        reported to onEpisodeEnd, so episodes.csv and summary.json compare directly with the other
        solvers. Same interface as SACController and RandomSearchController.
    '''

    def __init__(self, simFactory = None, parameterFile = "parameters_erl.json", seed = None, resultsDir = None, onEpisodeEnd = None,
                 sacParameterFile = "parameters_sac.json") -> None:
        # seed: the run's solver seed, for the population, the GA and SAC. resultsDir: folder for
        # the crash states, generations.csv and the best actor. None: only the crash states, in the
        # working directory. onEpisodeEnd: called with (sim, G) after every episode, while the sim still holds it
        self.onEpisodeEnd = onEpisodeEnd
        if simFactory is None:  # simFactory creates the sim interface to search in, e.g. MarAstSimInterface
            simFactory = SimInterface
        self.simFactory = simFactory
        with open(REPO_ROOT / parameterFile) as f:
            self.params = json.load(f)
        with open(REPO_ROOT / sacParameterFile) as f:
            self.sacParams = json.load(f)
        if seed is not None:
            self.sacParams["seed"] = seed
        seed = self.sacParams["seed"]
        self.resultsDir = None if resultsDir is None else Path(resultsDir)
        self.simInterface = simFactory()  # The population's episodes
        self.env = AstEnv(self.simInterface)  # Only for its action <-> seed conversion and observations, no callback
        # SAC gets a sim of its own: SB3 keeps its last observation between learn() calls, so it must
        # not share a sim with the population. Here it only gives the actors' architecture
        self.sacEnv = AstEnv(simFactory())
        self.model = make_sac(self.sacEnv, self.sacParams)
        self.rng = np.random.default_rng([seed, 1])  # GA and population. SAC has its own seed
        self.population = [self._new_actor() for _ in range(self.params["pop_size"])]
        self.nextActorId = 0
        self.actorIds = [self._get_actor_id() for _ in self.population]
        self.crashStates = []  # Action traces, or (start seed, action trace) when the start varies between episodes
        self.bestState = None
        self.bestStartSeed = None
        self.bestReward = -math.inf
        self.Gs = []
        self.collisionFlags = []  # Whether each training episode ended in a collision
        self.generationRows = []
        self.bestActor = None  # Copy of the actor with the highest fitness so far, and its fitness
        self.bestActorFitness = -math.inf
        self.policyState = None  # Action trace and reward of the best actor, run once more after training
        self.policyStartSeed = None
        self.policyReward = None

    def loop(self, numberOfLoops):  # Runs exactly numberOfLoops episodes in total, then stops (also in the middle of a generation)
        timeStart = datetime.now()
        generation = 0
        while len(self.Gs) < numberOfLoops:
            generationStart = datetime.now()
            fitnesses = []
            for actor in self.population:
                returns = []
                while len(returns) < self.params["episodes_per_eval"] and len(self.Gs) < numberOfLoops:
                    returns.append(self._run_episode(actor))
                if len(returns) < self.params["episodes_per_eval"]:  # The budget ended inside this generation: no GA step
                    break
                fitnesses.append(float(np.mean(returns)))
            if len(fitnesses) < len(self.population):
                break
            self._record_generation(generation, fitnesses, (datetime.now() - generationStart).total_seconds())
            self.population, parents, _ = operators.next_generation(self.population, fitnesses, self.params, self.rng)
            self.actorIds = [self.actorIds[i] if j < self.params["elites"] else self._get_actor_id() for j, i in enumerate(parents)]
            generation += 1
        runTime = datetime.now() - timeStart
        crashStatesPath = 'crashStatesErl.json' if self.resultsDir is None else self.resultsDir / 'crashStates.json'
        with open(crashStatesPath, 'w') as f:
            json.dump(self.crashStates, f, ensure_ascii=False, indent=4)
        if self.resultsDir is not None and self.bestActor is not None:
            torch.save(self.bestActor.state_dict(), self.resultsDir / "bestActor.pt")
        self.policyState, self.policyReward = self.run_policy()
        self.policyStartSeed = getattr(self.simInterface, "startSeed", None)
        self.stats(runTime)
        return self.bestState, self.bestReward

    def run_policy(self, startSeed = None):  # One episode with the best actor so far. Not a training episode: not counted or logged
        if self.bestActor is None:  # Not even one generation was evaluated
            return None, None
        return self._play(self.bestActor, startSeed)

    def _new_actor(self):  # A copy of SAC's actor with new random weights (PyTorch's own initialisation), drawn from self.rng
        actor = copy.deepcopy(self.model.actor)
        with torch.random.fork_rng(devices=[]):  # So that the global torch generator, which SAC uses, is not disturbed
            torch.manual_seed(int(self.rng.integers(2**31)))
            for module in actor.modules():
                if isinstance(module, torch.nn.Linear):
                    module.reset_parameters()
        return actor

    def _get_actor_id(self) -> int:  # Actors are numbered as they are made, so a generation's best can be traced
        self.nextActorId += 1
        return self.nextActorId - 1

    def _get_action(self, actor, observation) -> np.ndarray:  # The actor's mean action in [-1, 1], as SAC's predict(deterministic=True)
        with torch.no_grad():
            return actor(torch.as_tensor(observation[None]), deterministic=True).numpy()[0]

    def _play(self, actor, startSeed = None) -> tuple:  # One episode, returns (action trace, G). The sim holds the episode afterwards
        sim = self.simInterface
        if startSeed is None:
            sim.reset_sim()
        else:
            sim.reset_sim(startSeed)
        G = 0
        terminal = False
        while not terminal:  # SimInterface does not clear its end state on reset, so step before checking
            observation = self.env.get_observation()
            G += sim.step(self.env.get_seed_from_action(self._get_action(actor, observation)))
            terminal = sim.is_terminal()
        return list(sim.get_state()), G

    def _run_episode(self, actor, startSeed = None) -> float:  # A training episode: counted, logged and recorded
        state, G = self._play(actor, startSeed)
        sim = self.simInterface
        i = len(self.Gs)
        if (i%1000 == 0):
            print(i)
        if self.onEpisodeEnd is not None:
            self.onEpisodeEnd(sim, G)
        startSeed = getattr(sim, "startSeed", None)  # Only set when the start varies, e.g. the free adversary
        collided = sim.is_failure_episode()
        if collided:
            self.crashStates.append(tuple(state) if startSeed is None else (startSeed, tuple(state)))
        if G > self.bestReward:
            self.bestState, self.bestStartSeed, self.bestReward = state, startSeed, G
            print(f'Score {round(G, 2)} found at episode {i}')
        self.Gs.append(G)
        self.collisionFlags.append(collided)
        return G

    def _record_generation(self, generation, fitnesses, seconds) -> None:
        best = int(np.argmax(fitnesses))
        if fitnesses[best] > self.bestActorFitness:
            self.bestActor, self.bestActorFitness = copy.deepcopy(self.population[best]), fitnesses[best]
        evaluated = len(self.population)*self.params["episodes_per_eval"]
        row = {"generation": generation, "episodes": len(self.Gs), "best_fitness": round(float(fitnesses[best]), 4),
               "mean_fitness": round(float(np.mean(fitnesses)), 4), "worst_fitness": round(float(np.min(fitnesses)), 4),
               "collisions": self.collisionFlags[-evaluated:].count(True),
               "best_actor": self.actorIds[best], "seconds": round(seconds, 2)}
        self.generationRows.append(row)
        print(f'Generation {generation}: best {row["best_fitness"]:.2f}, mean {row["mean_fitness"]:.2f}, '
              f'{row["collisions"]} collisions, {row["episodes"]} episodes')
        if self.resultsDir is not None:
            path = self.resultsDir / "generations.csv"
            with open(path, "a" if generation > 0 else "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=GENERATION_COLUMNS)
                if generation == 0:
                    writer.writeheader()
                writer.writerow(row)

    def stats(self, runTime):
        print("-"*35)
        print(f'Runtime         | {runTime}')
        print(f'{"Episodes":<25} | {len(self.Gs)}')
        print(f'{"Generations":<25} | {len(self.generationRows)}')
        print(f'{"Best reward found":<25} | {round(self.bestReward, 2):4}')
        print(f'{"Nr of crash states found":<25} | {len(self.crashStates)}')
        print(f'{"Unique crash states found":<25} | {len(set(self.crashStates))}')
        if self.bestStartSeed is not None:
            print(f'{"Best start seed":<25} | {self.bestStartSeed}')
        print(f'{"Best action trace":<25} | {self.bestState}')
        if self.policyState is not None:
            policyCrashed = self.simInterface.is_failure_episode()  # The sim still holds the episode from run_policy
            print(f'{"Best actor reward":<25} | {round(self.policyReward, 2):4} ({"collision" if policyCrashed else "no collision"})')
        printSim = self.simFactory()
        self._replay(printSim, self.bestState, self.bestStartSeed)
        printSim.plot()
        if self.generationRows:
            generations = [row["generation"] for row in self.generationRows]
            for column, label in (("best_fitness", "Best"), ("mean_fitness", "Mean"), ("worst_fitness", "Worst")):
                plt.plot(generations, [row[column] for row in self.generationRows], marker=".", label=label)
            plt.title("Fitness over generations (ERL population)")
            plt.xlabel("Generation")
            plt.ylabel("Fitness (episode return)")
            plt.legend()
            finish_figure("fitness_over_generations")
        plt.plot(range(len(self.Gs)), self.Gs, linestyle="", marker=".", alpha=0.5, label="Total reward of episode")
        plt.axhline(self.bestReward, color="gray", linestyle="--", label=f'Best reward ({round(self.bestReward, 2)})')
        plt.title("Reward over episodes (ERL)")
        plt.xlabel("Episode")
        plt.ylabel("Total reward")
        plt.legend()
        finish_figure("reward_over_episodes")

    def _replay(self, sim, state, startSeed = None) -> None:
        if startSeed is None:
            sim.set_state(state)
        else:
            sim.set_state(state, startSeed)
