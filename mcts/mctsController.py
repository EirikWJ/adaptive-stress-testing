import random, math, json

from datetime import datetime, time
from pathlib import Path
from typing import Dict, List
from typing_extensions import runtime
from IPython.core.pylabtools import figsize

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sn

from mcts.treeNode import TreeNode
from plotOutput import finish_figure
from sim.simInterface import SimInterface
from sim.simpleBoatController import SimpleBoatController

class MCTSController:

    def __init__(self, steerable_start = None, simFactory = None, resultsDir = None, onEpisodeEnd = None, mctsParams = None) -> None:  # Currently using this one
        # mctsParams: expansion_coefficient (k), expansion_exponentioal (alpha) and exploration_coefficient (c).
        # None, or a missing key: the value in parameters.json
        self.steerable_start = steerable_start
        self.resultsDir = resultsDir  # Folder for crashStates.json. None: the working directory
        self.onEpisodeEnd = onEpisodeEnd  # Called with (sim, G) after every iteration, while the sim still holds its episode
        if simFactory is None:  # simFactory creates the sim interface to search in, e.g. MarAstSimInterface
            simFactory = lambda: SimInterface(steerable_start)
        self.simFactory = simFactory
        self.simIntefrace = simFactory()
        if getattr(self.simIntefrace, "randomise_start", False):  # The tree assumes that every iteration starts from the same state
            raise ValueError("MCTS needs the same start every iteration. Use a fixed start, or set randomise_start_each_episode to false in the parameter file")
        self.endStates = []
        self.crashStates = []
        self.bestState = None
        self.bestReward = -math.inf
        with open("parameters.json") as f:
            params = {**json.load(f), **(mctsParams or {})}
        self.k = params["expansion_coefficient"]
        self.a = params["expansion_exponentioal"]
        self.c = params["exploration_coefficient"]
        self.MCT : Dict[tuple, TreeNode] = {}

    def loop(self, numberOfLoops):  # Exploration to, creation and rollout form a leaf node in the Monte Carlo Tree
        timeStart = datetime.now()
        Gs = []
        for i in range(numberOfLoops):
            self.currentNode = None
            if (i%1000 == 0):
                print(i)
            self.simIntefrace.reset_sim()
            G = self.simulate()
            if self.onEpisodeEnd is not None:
                self.onEpisodeEnd(self.simIntefrace, G)
            if G > self.bestReward:
                self.bestState = self.simIntefrace.get_state()
                self.bestReward = G
                print(f'Score {round(G, 2)} found at iteration {i}')
            Gs.append(G)
            runTime = datetime.now() - timeStart
        self.Gs = Gs
        crashStatesPath = 'crashStates.json' if self.resultsDir is None else Path(self.resultsDir) / 'crashStates.json'
        with open(crashStatesPath, 'w') as f:
            json.dump(self.crashStates, f, ensure_ascii=False, indent=4)
        self.stats(Gs, runTime)
        return self.bestState, self.bestReward
    
    def simulate(self):  # Three polict, expansion, rollout and backprop of a leaf node
        state = self.simIntefrace.get_state()
        if tuple(state) not in list(self.MCT.keys()):
            simNode = TreeNode(state, self.c)
            self.MCT[tuple(state)] = simNode
            return self.rollout()  # return self.multipleRollouts(50)  # return self.rollout()
        node = self.MCT[tuple(state)]
        node.visit_node()
        if len(node.childrenVisits) < self.k*node.timesVisited**self.a:
            seedAction = random.random()
            newBornState = state + [seedAction]
            node.add_child(newBornState)
        nextNode = node.UCTselect()  # TODO: OBS, returns state, not just action. Might want to change
        chosenSeed = nextNode[-1]
        reward = self.simIntefrace.step(chosenSeed)
        terminal = self.simIntefrace.is_terminal()  # TODO: Swapped back
        e = self.simIntefrace.is_failure_episode()
        # self.currentNode = nextNode
        if terminal:  # If tree is big enough to have an endstate in it we cant rollout.
            endState = self.simIntefrace.get_state()
            self.endStates.append(endState)
            if e:
                self.crashStates.append(tuple(endState))
            node.visit_child(nextNode)
            node.evaluate_child(nextNode, reward)
            return reward
        # self.currentNode = nextNode
        totalReward = reward + self.simulate()
        node.visit_child(nextNode)
        node.evaluate_child(nextNode, totalReward)
        return totalReward
    
    def rollout(self) -> float:  # Rollout from a leafnode to a terminal state. Returns ecumulated reward
        actionSeed = random.random()
        reward = self.simIntefrace.step(actionSeed)
        terminal = self.simIntefrace.is_terminal()
        e = self.simIntefrace.is_failure_episode()
        if terminal:
            state = self.simIntefrace.get_state()
            self.endStates.append(state)
            if e:
                self.crashStates.append(tuple(state))
            return reward
        return reward + self.rollout()
    
    def multipleRollouts(self, rolloutAmount):  # TODO: Not very effective. Might want to look into returning avg instead? Or just scrap
        bestReward = -math.inf
        state = self.simIntefrace.get_state()
        bestActionTrace = None
        for i in range(rolloutAmount):
            reward = self.rollout()
            if reward > bestReward:
                bestActionTrace = self.simIntefrace.get_state()
                bestReward = reward
            self.simIntefrace.set_state(state)
        self.simIntefrace.set_state(bestActionTrace)
        return bestReward

    def stats(self, Gs, runTime):
        print("-"*35)
        root = list(self.MCT.values())[0]
        ranks = [[root]]
        # lastState = [[0]]
        rank = 0
        while len(ranks[rank]) > 0:
            ranks.append([])
            # lastState.append([])
            for node in ranks[rank]:
                for childNodeState in node.childrenVisits.keys():
                    if tuple(childNodeState) in self.MCT.keys():
                        child = self.MCT[tuple(childNodeState)]
                        ranks[rank+1].append(child)
                    # lastState[rank+1].append(child.state[rank])
            rank += 1
        tot = 0
        for i, rankList in enumerate(ranks[:-1]):
            tot += len(rankList)
            print(f'At depth {i:2} there are {len(rankList):3} nodes')
        print(f'Total nodes:',tot)
        print("-"*35)
        print(f'Runtime         | {runTime}')
        print(f'{"Best reward found":<25} | {round(self.bestReward, 2):4}')
        print(f'{"Nr of crash states found":<25} | {len(self.crashStates):}')
        print(f'{"Unique crash states found":<25} | {len(set(self.crashStates))}')
        childrenCounter = []
        totalChildren = 0
        for node in self.MCT.values():
            totalChildren += len(node.childrenVisits)
            childrenCounter.append(len(node.childrenVisits))
        print(f'Average nr of children in tree: {round(totalChildren/len(self.MCT),3)}')
        print(f'{"Best action trace":<25} | {self.bestState}')
        printSim = self.simFactory()
        printSim.set_state(self.bestState)
        printSim.plot()
        sn.countplot(x=childrenCounter)
        plt.title("Children per node in the search tree")
        plt.xlabel("Number of children")
        plt.ylabel("Number of nodes")
        finish_figure("tree_children")
        index = range(len(Gs))
        plt.plot(index, Gs, label = "Total reward of iteration")
        plt.axhline(self.bestReward, color = "gray", linestyle = "--", label = f'Best reward ({round(self.bestReward, 2)})')
        plt.title("Reward over iterations")
        plt.xlabel("Iteration")
        plt.ylabel("Total reward")
        plt.legend()
        finish_figure("reward_over_iterations")