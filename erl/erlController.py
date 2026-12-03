import copy, csv, json, math

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
import torch

import diversity

from plotOutput import finish_figure

from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes

from erl import operators
from sac.astEnv import AstEnv
from sac.sacController import make_sac
from sim.simInterface import SimInterface

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATION_COLUMNS = ("generation", "episodes", "best_fitness", "mean_fitness", "worst_fitness", "collisions", "best_actor",
                      "best_from_sac", "sac_injected", "sac_return", "buffer_size", "gradient_steps", "population_diversity_m",
                      "distinct_scenarios", "evaluation", "surrogate_spearman", "preselected_extras", "seconds")
SURROGATES = ("off", "generation", "individual")

class StopAfterEpisodes(StopTrainingOnMaxEpisodes):
    ''' Stops SAC's learn() after maxEpisodes episodes, like SB3's StopTrainingOnMaxEpisodes, but
        first stores the step that ended the last episode. SB3 checks the callback before it stores
        a step in the replay buffer, so with StopTrainingOnMaxEpisodes that step (the one with the
        collision or miss reward) never reaches the buffer, and the next learn() starts from the
        observation before it. SB3 also skips that step's gradient step: ERLController._train_sac()
        takes it
    '''

    def _on_step(self) -> bool:
        continueTraining = super()._on_step()
        if not continueTraining:
            local = self.locals
            self.model._store_transition(self.model.replay_buffer, local["buffer_actions"], local["new_obs"], local["rewards"],
                                         local["dones"], local["infos"])
        return continueTraining


class ERLController:
    ''' Evolutionary Reinforcement Learning as an AST solver (papers/erl-ast-spec.md, Khadka &
        Tumer 2018 Algorithm 1). Every generation:
          1. each actor of the population (deterministic adversary policies with the SAC actor's
             architecture) runs episodes_per_eval episodes. Its fitness is their mean return, and
             every transition goes into SAC's replay buffer
          2. ERL's GA makes the next population (erl/operators.py)
          3. SAC runs sac_episodes_per_gen episodes of its own, and trains on the shared buffer:
             SB3 takes one gradient step per SAC step, and extra_gradient_steps adds one per
             population step, so a generation trains as many steps as it simulated (as ERL)
          4. every sync_period generations, SAC's actor takes the place of a new child
        use_sac false leaves out 3 and 4: the GA alone. surrogate (Wang et al. 2022) lets SAC's
        critic estimate fitnesses: "generation" skips step 1's episodes in all but every
        real_every-th generation, "individual" first lets the critic pick which actors run them
        (see parameters_erl.json). Every episode, from the population and SAC
        alike, counts towards n in loop(n) and is reported to onEpisodeEnd, so episodes.csv and
        summary.json compare directly with the other solvers. Same interface as SACController.
    '''

    def __init__(self, simFactory = None, parameterFile = "parameters_erl.json", seed = None, resultsDir = None, onEpisodeEnd = None,
                 sacParameterFile = "parameters_sac.json", paramOverrides = None) -> None:
        # seed: the run's solver seed, for the population, the GA and SAC. resultsDir: folder for
        # the crash states, generations.csv, the best actor and the SAC model. None: only the crash
        # states, in the working directory. onEpisodeEnd: called with (sim, G) after every episode,
        # while the sim still holds it. paramOverrides: settings that replace parameterFile's, e.g.
        # {"surrogate": "generation"} (run.py's --erl)
        self.onEpisodeEnd = onEpisodeEnd
        if simFactory is None:  # simFactory creates the sim interface to search in, e.g. MarAstSimInterface
            simFactory = SimInterface
        self.simFactory = simFactory
        with open(REPO_ROOT / parameterFile) as f:
            self.params = json.load(f)
        unknown = [key for key in (paramOverrides or {}) if key not in self.params or key.startswith("_")]
        if unknown:  # Most likely a typo, which would otherwise run the default silently
            raise ValueError(f'unknown ERL setting(s) {unknown}. See {parameterFile}')
        self.params.update(paramOverrides or {})
        with open(REPO_ROOT / sacParameterFile) as f:
            self.sacParams = json.load(f)
        self.surrogate = self.params["surrogate"]
        if self.surrogate not in SURROGATES:
            raise ValueError(f'surrogate must be one of {SURROGATES}, not "{self.surrogate}"')
        if self.surrogate != "off" and not self.params["use_sac"]:
            raise ValueError("the surrogate is SAC's critic, so it needs use_sac")
        if self.params["surrogate_states"] not in ("memory", "start"):
            raise ValueError('surrogate_states must be "memory" or "start"')
        if self.params["candidate_source"] not in ("sac", "best"):
            raise ValueError('candidate_source must be "sac" or "best"')
        if self.surrogate == "generation" and self.params["real_every"] < 2:
            raise ValueError('surrogate "generation" needs real_every >= 2 (1 would be ERL without a surrogate)')
        if seed is not None:
            self.sacParams["seed"] = seed
        seed = self.sacParams["seed"]
        self.sacParams["learning_starts"] = self.params["sac_learning_starts"]  # See parameters_erl.json
        self.resultsDir = None if resultsDir is None else Path(resultsDir)
        if self.resultsDir is not None:  # The settings the run actually used, since the parameter files can change later
            with open(self.resultsDir / "erl_parameters.json", "w") as f:
                json.dump({"erl": self.params, "sac": self.sacParams}, f, indent=4)
        self.simInterface = simFactory()  # The population's episodes
        self.env = AstEnv(self.simInterface)  # Only for its action <-> seed conversion and observations, no callback
        # SAC gets a sim of its own: SB3 keeps its last observation between learn() calls, so it must
        # not share a sim with the population. Without use_sac the model only gives the actors' architecture
        self.sacEnv = AstEnv(simFactory(), self._record_sac_episode)
        self.model = make_sac(self.sacEnv, self.sacParams)
        self.sacLearned = False  # SB3's train() needs the logger that the first learn() sets up
        self.rng = np.random.default_rng([seed, 1])  # GA and population. SAC has its own seed
        self.population = [self._new_actor() for _ in range(self.params["pop_size"])]
        self.nextActorId = 0
        self.actorIds = [self._get_actor_id() for _ in self.population]
        self.fromSac = [False]*len(self.population)  # Whether each actor descends from an injected SAC actor (through its tournament parent)
        self.sacInjected = False  # Whether the population about to be evaluated holds a fresh copy of SAC's actor
        self.lastSacReturn = None
        self.crashStates = []  # Action traces, or (start seed, action trace) when the start varies between episodes
        self.bestState = None
        self.bestStartSeed = None
        self.bestReward = -math.inf
        self.Gs = []
        self.collisionFlags = []  # Whether each training episode ended in a collision
        self.scenarios = diversity.ScenarioCounter()  # Distinct collision scenarios among all training episodes so far
        self.generationPaths = []  # Paths of the population's episodes this generation (diversity.py)
        self.generationRows = []
        self.bestActor = None  # Copy of the actor with the highest real fitness so far, its fitness, id and lineage
        self.bestActorFitness = -math.inf
        self.bestActorId = None
        self.bestActorFromSac = False
        self.startEnv = None  # surrogate_states "start": a sim of its own to read start observations from, made when needed
        self.policyState = None  # Action trace and reward of the best actor, run once more after training
        self.policyStartSeed = None
        self.policyReward = None

    def loop(self, numberOfLoops):  # Runs exactly numberOfLoops episodes in total, then stops (also in the middle of a generation)
        timeStart = datetime.now()
        self.budget = numberOfLoops
        generation = 0
        while len(self.Gs) < numberOfLoops:
            generationStart = datetime.now()
            firstEpisode = len(self.Gs)
            self.generationPaths = []
            real = self.surrogate != "generation" or generation % self.params["real_every"] == 0
            startSeeds = self._get_generation_starts() if real or self.params["surrogate_states"] == "start" else None
            preselectedExtras = None
            if self.surrogate == "individual" and self.sacLearned:  # Not before the critic has trained
                preselectedExtras = self._preselect(startSeeds)
            if real:
                fitnesses, populationSteps = self._evaluate_population(startSeeds, numberOfLoops)
                if fitnesses is None:  # The budget ended inside this generation: no GA step
                    break
                # How well the critic would have ranked this population, also when it is not used (surrogate off)
                predicted = self._get_surrogate_fitnesses(self.population, startSeeds) if self.sacLearned else None  # Not with an untrained critic
                spearman = self._get_spearman(fitnesses, predicted)
            else:  # The critic's estimate instead of episodes
                fitnesses, populationSteps, spearman = self._get_surrogate_fitnesses(self.population, startSeeds), 0, None
            best = int(np.argmax(fitnesses))
            if real and fitnesses[best] > self.bestActorFitness:
                self.bestActor, self.bestActorFitness = copy.deepcopy(self.population[best]), fitnesses[best]
                self.bestActorId, self.bestActorFromSac = self.actorIds[best], self.fromSac[best]
            row = {"collisions": self.collisionFlags[firstEpisode:].count(True), "best_actor": self.actorIds[best],
                   "best_from_sac": self.fromSac[best], "sac_injected": self.sacInjected,  # The evaluated population, before the GA replaces it
                   "evaluation": "real" if real else "surrogate", "surrogate_spearman": self._round(spearman, 3),
                   "preselected_extras": preselectedExtras}
            self.population, parents, _ = operators.next_generation(self.population, fitnesses, self.params, self.rng)
            self.actorIds = [self.actorIds[i] if j < self.params["elites"] else self._get_actor_id() for j, i in enumerate(parents)]
            self.fromSac = [self.fromSac[i] for i in parents]
            if not real:
                self._protect_elite()
            self.sacInjected = False
            gradientSteps = 0
            if self.params["use_sac"]:
                gradientSteps = self._train_sac(populationSteps, numberOfLoops)
                # Wang: synchronise only after a real evaluation
                if real and self.params["sync_period"] and (generation + 1) % self.params["sync_period"] == 0:
                    self._inject_sac_actor()
            self._record_generation(generation, fitnesses, row, gradientSteps, (datetime.now() - generationStart).total_seconds())
            generation += 1
        runTime = datetime.now() - timeStart
        crashStatesPath = 'crashStatesErl.json' if self.resultsDir is None else self.resultsDir / 'crashStates.json'
        with open(crashStatesPath, 'w') as f:
            json.dump(self.crashStates, f, ensure_ascii=False, indent=4)
        if self.resultsDir is not None:
            if self.bestActor is not None:
                torch.save(self.bestActor.state_dict(), self.resultsDir / "bestActor.pt")
            if self.params["use_sac"]:
                self.model.save(self.resultsDir / "sacModel")
        self.policyState, self.policyReward = self.run_policy()
        self.policyStartSeed = getattr(self.simInterface, "startSeed", None)
        self.stats(runTime)
        return self.bestState, self.bestReward

    def run_policy(self, startSeed = None):  # One episode with the best actor so far. Not a training episode: not counted or logged
        if self.bestActor is None:  # Not even one generation was evaluated
            return None, None
        state, G, _ = self._play(self.bestActor, startSeed)
        return state, G

    def evaluate(self, numberOfStarts = 20, firstStartSeed = 10**6):  # The best actor on starts it never trained on, as SACController.evaluate()
        # Training uses start seeds start_seed, start_seed+1, ..., so seeds from 10**6 are unseen unless training ran that long
        results = []
        for startSeed in range(firstStartSeed, firstStartSeed + numberOfStarts):
            _, G = self.run_policy(startSeed)
            results.append((startSeed, self.simInterface.is_failure_episode(), G, self.simInterface.closest_distance))
        collisions = sum(collided for _, collided, _, _ in results)
        print("-"*35)
        print(f'{"Evaluation start seeds":<25} | {firstStartSeed} to {firstStartSeed + numberOfStarts - 1}')
        print(f'{"Collisions":<25} | {collisions} of {numberOfStarts} ({round(100*collisions/numberOfStarts)} %)')
        print(f'{"Median reward":<25} | {round(float(np.median([G for _, _, G, _ in results])), 2)}')
        print(f'{"Median closest distance":<25} | {round(float(np.median([d for _, _, _, d in results])))} m')
        return results

    def _get_generation_starts(self) -> list:
        ''' The start seeds every actor of this generation is evaluated on, so that their fitnesses
            compare: episodes_per_eval new seeds from the sim's sequence (start_seed, start_seed+1,
            ...) with random starts that change every episode, else episodes_per_eval x None (the
            sim's own start, the same every episode)
        '''
        sim, count = self.simInterface, self.params["episodes_per_eval"]
        if not getattr(sim, "randomise_start", False):
            return [None]*count
        seeds = [sim.nextStartSeed + k for k in range(count)]
        sim.nextStartSeed += count
        return seeds

    def _evaluate_population(self, startSeeds, numberOfLoops) -> tuple:
        ''' Real fitness: every actor runs an episode from each start seed, fitness = their mean
            return. Returns (fitnesses, population steps), or (None, steps) if the budget ended
            inside the generation
        '''
        fitnesses = []
        populationSteps = 0
        for actor in self.population:
            returns = []
            for startSeed in startSeeds:
                if len(self.Gs) >= numberOfLoops:
                    return None, populationSteps
                G, steps = self._run_episode(actor, startSeed)
                returns.append(G)
                populationSteps += steps
            fitnesses.append(float(np.mean(returns)))
        return fitnesses, populationSteps

    def _get_surrogate_fitnesses(self, actors, startSeeds = None) -> list:
        ''' Wang's critic-based surrogate: an actor's fitness is the mean over the surrogate states
            of min(Q1, Q2)(s, actor(s)), SAC's twin critics (soft Q values, so on another scale
            than the returns, see papers/erl-ast-spec.md, Deviations). None for every actor if
            there are no states yet
        '''
        states = self._get_surrogate_states(startSeeds)
        if states is None:
            return [None]*len(actors)
        observations = torch.as_tensor(states)
        fitnesses = []
        with torch.no_grad():
            for actor in actors:
                q = torch.cat(self.model.critic(observations, actor(observations, deterministic=True)), dim=1)
                fitnesses.append(float(q.min(dim=1).values.mean()))
        return fitnesses

    def _get_surrogate_states(self, startSeeds = None):  # (states, observation size) float32 array, or None
        if self.params["surrogate_states"] == "start":
            return np.array(self._get_start_observations(startSeeds), dtype=np.float32)
        buffer = self.model.replay_buffer
        count = min(self.params["surrogate_memory"], buffer.size())
        if count == 0:
            return None
        latest = (buffer.pos - 1 - np.arange(count)) % buffer.buffer_size  # The buffer is circular: pos is the next place to write
        return buffer.observations[latest, 0].astype(np.float32)

    def _get_start_observations(self, startSeeds) -> list:
        # A sim of its own, so that reading the starts changes nothing for the population's episodes
        if self.startEnv is None:
            self.startEnv = AstEnv(self.simFactory())
        observations = []
        for startSeed in startSeeds or [None]:
            if startSeed is None:
                self.startEnv.simInterface.reset_sim()
            else:
                self.startEnv.simInterface.reset_sim(startSeed)
            observations.append(self.startEnv.get_observation())
        return observations

    @staticmethod
    def _get_spearman(real, predicted):  # Spearman's rank correlation between real and surrogate fitnesses, None if not defined
        if predicted is None or None in predicted or len(set(real)) < 2 or len(set(predicted)) < 2:
            return None
        return float(scipy.stats.spearmanr(real, predicted).statistic)

    def _preselect(self, startSeeds) -> int:
        ''' Wang's individual-based control (Algorithm 3): candidate_extra copies of SAC's actor
            (candidate_source "sac") or of the best actor so far ("best", Wang's appendix A) with
            noise join the population's non-elite actors, and the surrogate keeps the best of
            them for the places after the elites. Every actor is then evaluated for real. Returns
            how many extra candidates made it into the population
        '''
        elites = self.params["elites"]
        fromBest = self.params["candidate_source"] == "best" and self.bestActor is not None
        parent = self.bestActor if fromBest else self.model.actor
        extras = [self._get_noisy_copy(parent) for _ in range(self.params["candidate_extra"])]
        candidates = self.population[elites:] + extras
        predicted = self._get_surrogate_fitnesses(candidates, startSeeds)
        if None in predicted:
            return 0
        places = len(self.population) - elites
        keep = sorted(np.argsort(-np.array(predicted), kind="stable")[:places])  # In the old order, the extras after the population's actors
        injectedSlot = len(self.population) - 1 - elites  # Where SAC's injected actor is among the candidates, if it was just injected
        self.sacInjected = self.sacInjected and injectedSlot in keep
        ids = self.actorIds[elites:] + [None]*len(extras)
        fromSac = self.fromSac[elites:] + [self.bestActorFromSac if fromBest else True]*len(extras)
        self.population = self.population[:elites] + [candidates[i] for i in keep]
        self.actorIds = self.actorIds[:elites] + [self._get_actor_id() if ids[i] is None else ids[i] for i in keep]
        self.fromSac = self.fromSac[:elites] + [fromSac[i] for i in keep]
        return int(sum(i >= places for i in keep))

    def _get_noisy_copy(self, parent):  # A copy of parent with N(0, candidate_noise) added to every weight and bias, drawn from self.rng
        actor = copy.deepcopy(parent)
        with torch.no_grad():
            for weight, bias in operators.get_neuron_layers(actor):
                for tensor in (weight, bias):
                    tensor += torch.as_tensor(self.rng.normal(0, self.params["candidate_noise"], tensor.shape), dtype=tensor.dtype)
        return actor

    def _protect_elite(self) -> None:
        ''' Wang's elite protection for generation-based control: after a GA step on surrogate
            fitnesses, the actor with the best real fitness so far is put back into the population
            (in the first child's place) if the GA left it out
        '''
        if self.bestActor is None or self.bestActorId in self.actorIds:
            return
        slot = self.params["elites"]
        self.population[slot] = copy.deepcopy(self.bestActor)
        self.actorIds[slot] = self.bestActorId
        self.fromSac[slot] = self.bestActorFromSac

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

    def _play(self, actor, startSeed = None, toBuffer = False) -> tuple:
        ''' One episode with actor, returns (action trace, G, steps). The sim holds the episode
            afterwards. toBuffer: add every transition to SAC's replay buffer
        '''
        sim = self.simInterface
        if startSeed is None:
            sim.reset_sim()
        else:
            sim.reset_sim(startSeed)
        G = 0
        steps = 0
        terminal = False
        observation = self.env.get_observation()
        while not terminal:  # SimInterface does not clear its end state on reset, so step before checking
            action = self._get_action(actor, observation)
            reward = sim.step(self.env.get_seed_from_action(action))
            terminal = sim.is_terminal()
            nextObservation = self.env.get_observation()
            if toBuffer:  # SB3's layout: a batch of one environment. The action space is [-1, 1], so no rescaling
                self.model.replay_buffer.add(observation[None], nextObservation[None], action[None], np.array([reward]),
                                             np.array([terminal]), [{}])
            G += reward
            steps += 1
            observation = nextObservation
        return list(sim.get_state()), G, steps

    def _run_episode(self, actor, startSeed = None) -> tuple:  # A training episode of the population: counted, logged, recorded. Returns (G, steps)
        state, G, steps = self._play(actor, startSeed, toBuffer=self.params["use_sac"])
        if hasattr(self.simInterface, "get_relative_path"):
            self.generationPaths.append(diversity.resample(self.simInterface.get_relative_path()))
        self._record_episode(self.simInterface, state, G)
        return G, steps

    def _record_sac_episode(self, state, G, e, startSeed = None) -> None:  # AstEnv's callback when one of SAC's own episodes ends
        self.lastSacReturn = G
        self._record_episode(self.sacEnv.simInterface, state, G)

    def _record_episode(self, sim, state, G) -> None:  # Every training episode, from the population or SAC. sim still holds it
        i = len(self.Gs)
        if (i%1000 == 0):
            print(i)
        if self.onEpisodeEnd is not None:
            self.onEpisodeEnd(sim, G)
        startSeed = getattr(sim, "startSeed", None)  # Only set when the start varies, e.g. the free adversary
        collided = sim.is_failure_episode()
        if collided:
            self.crashStates.append(tuple(state) if startSeed is None else (startSeed, tuple(state)))
            if hasattr(sim, "get_relative_path"):
                self.scenarios.add(diversity.resample(sim.get_relative_path()))
        if G > self.bestReward:
            self.bestState, self.bestStartSeed, self.bestReward = state, startSeed, G
            print(f'Score {round(G, 2)} found at episode {i}')
        self.Gs.append(G)
        self.collisionFlags.append(collided)

    def _train_sac(self, populationSteps, numberOfLoops) -> int:
        ''' SAC's part of a generation: its own episodes (SB3 trains one gradient step per step of
            them, once learning_starts of its own steps are done), then extra_gradient_steps: one
            step per population step on the shared buffer. Returns the number of extra steps
        '''
        episodes = min(self.params["sac_episodes_per_gen"], numberOfLoops - len(self.Gs))
        if episodes > 0:
            self.model.learn(total_timesteps=10**9, callback=StopAfterEpisodes(episodes), reset_num_timesteps=not self.sacLearned)
            self.sacLearned = True
            if self.model.num_timesteps > self.model.learning_starts:  # The gradient step SB3 skips when the callback stops learn() (see StopAfterEpisodes)
                self.model.train(gradient_steps=self.model.gradient_steps, batch_size=self.sacParams["batch_size"])
        if not (self.params["extra_gradient_steps"] and self.sacLearned and populationSteps > 0  # 0 in surrogate generations
                and self.model.replay_buffer.size() >= self.sacParams["batch_size"]):
            return 0
        self.model.train(gradient_steps=populationSteps, batch_size=self.sacParams["batch_size"])
        return populationSteps

    def _inject_sac_actor(self) -> None:
        ''' ERL's synchronisation: a copy of SAC's actor takes the place of one new child (ERL's
            code puts it in the slot of the generation's weakest actor, which the GA has just
            refilled). Never an elite: the last place of the new population, which is a child
        '''
        slot = len(self.population) - 1
        self.population[slot] = copy.deepcopy(self.model.actor)
        self.actorIds[slot] = self._get_actor_id()
        self.fromSac[slot] = True
        self.sacInjected = True

    def _record_generation(self, generation, fitnesses, row, gradientSteps, seconds) -> None:
        # row: what was known about the evaluated population before the GA replaced it
        row = {"generation": generation, "episodes": len(self.Gs), "best_fitness": round(float(max(fitnesses)), 4),
               "mean_fitness": round(float(np.mean(fitnesses)), 4), "worst_fitness": round(float(np.min(fitnesses)), 4),
               **row, "sac_return": None if self.lastSacReturn is None else round(float(self.lastSacReturn), 4),
               "buffer_size": self.model.replay_buffer.size() if self.params["use_sac"] else 0, "gradient_steps": gradientSteps,
               "population_diversity_m": self._round(diversity.mean_pairwise_distance(self.generationPaths), 1),
               "distinct_scenarios": self.scenarios.count(), "seconds": round(seconds, 2)}
        self.generationRows.append(row)
        print(f'Generation {generation}' + (" (surrogate)" if row["evaluation"] == "surrogate" else "")
              + f': best {row["best_fitness"]:.2f}, mean {row["mean_fitness"]:.2f}, '
              f'{row["collisions"]} collisions, {row["episodes"]} episodes'
              + (f', SAC return {row["sac_return"]:.2f}' if row["sac_return"] is not None else ""))
        if self.resultsDir is not None:
            with open(self.resultsDir / "generations.csv", "a" if generation > 0 else "w", newline="") as f:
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
            realRows = [row for row in self.generationRows if row["evaluation"] == "real"]  # Surrogate fitnesses are Q values, on another scale
            for column, label in (("best_fitness", "Best"), ("mean_fitness", "Mean"), ("worst_fitness", "Worst")):
                plt.plot([row["generation"] for row in realRows], [row[column] for row in realRows], marker=".", label=label)
            sacReturns = [(row["generation"], row["sac_return"]) for row in self.generationRows if row["sac_return"] is not None]
            if sacReturns:
                plt.plot(*zip(*sacReturns), linestyle="", marker="x", color="gray", label="SAC's own episode")
            plt.title("Fitness over generations (ERL population)" + ("" if len(realRows) == len(generations) else ", real generations"))
            plt.xlabel("Generation")
            plt.ylabel("Fitness (episode return)")
            plt.legend()
            finish_figure("fitness_over_generations")
            fig, (diversityAx, scenarioAx) = plt.subplots(2, 1, sharex=True, figsize=(8, 7), layout="constrained")
            diversityAx.plot(generations, [row["population_diversity_m"] for row in self.generationRows], marker=".")
            diversityAx.set_ylabel("Mean distance between\nthe population's paths [m]")
            diversityAx.set_title("Diversity over generations (paths relative to the own ship, see diversity.py)")
            scenarioAx.step(generations, [row["distinct_scenarios"] for row in self.generationRows], where="post")
            scenarioAx.set_ylabel(f"Distinct collision scenarios\nso far (>= {diversity.SCENARIO_THRESHOLD:.0f} m apart)")
            scenarioAx.set_xlabel("Generation")
            finish_figure("diversity_over_generations")
        plt.plot(range(len(self.Gs)), self.Gs, linestyle="", marker=".", alpha=0.5, label="Total reward of episode")
        plt.axhline(self.bestReward, color="gray", linestyle="--", label=f'Best reward ({round(self.bestReward, 2)})')
        plt.title("Reward over episodes (ERL)")
        plt.xlabel("Episode")
        plt.ylabel("Total reward")
        plt.legend()
        finish_figure("reward_over_episodes")
        spearman = [(row["generation"], row["surrogate_spearman"]) for row in self.generationRows if row["surrogate_spearman"] is not None]
        if spearman:  # After the other plots, so their numbers stay the same
            plt.plot(*zip(*spearman), marker=".", linestyle="")
            plt.axhline(0, color="gray", linewidth=0.8)
            plt.ylim(-1.05, 1.05)
            plt.title(f'How well SAC\'s critic ranks the population (surrogate {self.surrogate}, states {self.params["surrogate_states"]})')
            plt.xlabel("Generation (real ones)")
            plt.ylabel("Spearman correlation, real vs surrogate fitness")
            finish_figure("surrogate_ranking")

    @staticmethod
    def _round(value, digits):  # round() that lets None through
        return None if value is None else round(value, digits)

    def _replay(self, sim, state, startSeed = None) -> None:
        if startSeed is None:
            sim.set_state(state)
        else:
            sim.set_state(state, startSeed)
