import json, math

from typing import List, Tuple

from sim.simpleBoatController import SimpleBoatController

class SimInterface:

    def __init__(self, steerable_start = None) -> None:  # Initiates simulation at state zero
        self.simWorld = SimpleBoatController(steerable_start)
        with open("parameters.json") as f:
            params = json.load(f)
        action_range = params["action_range"]
        self.collision_reward = params["collision_reward"]
        self.totalRange = action_range[1] - action_range[0]
        self.minAction = action_range[0]
        self.actionTrace : List(float) = []
        self.sim_in_endstate : bool = False
        self.lastActionSeed = None
        self.positionTrace = []
        self._record_positions()

    def step(self, actionSeed) -> Tuple:  # return reward
        action = self._get_action_from_seed(actionSeed)
        p = self._get_transition_probability(actionSeed)
        e, d = self.simWorld.execute_action(action)
        self.actionTrace.append(actionSeed)
        self._record_positions()
        self.sim_in_endstate = self.simWorld.is_endstate()
        self.lastActionSeed = actionSeed
        return self.reward(p, e, d, self.sim_in_endstate)

    def is_terminal(self) -> bool:
        return self.sim_in_endstate

    def is_failure_episode(self) -> bool:
        return self.simWorld.collision_happened

    def get_state(self) -> List:
        return(self.actionTrace)
    
    def get_observation(self) -> List:  # What a DRL solver gets to see. Scaled to roughly [-1,1]
        world = self.simWorld
        lastSeed = 0.5 if self.lastActionSeed is None else self.lastActionSeed  # p depends on the last seed
        return [world.steerable_pos[0]/100, world.steerable_pos[1]/100, math.sin(world.steerable_angle),
                math.cos(world.steerable_angle), world.straight_pos[0]/100, world.straight_pos[1]/100, lastSeed]

    def set_state(self, state : Tuple) -> None:
        self.reset_sim()
        state = list(state)
        for actionSeed in state:
            self.step(actionSeed)

    def reset_sim(self) -> None:
        self.actionTrace = []
        self.lastActionSeed = None
        self.simWorld.reset_sim()
        self.positionTrace = []  # (steerable, straight) positions after every step, from the start
        self._record_positions()

    def get_relative_path(self) -> List:  # The steerable boat (the adversary) relative to the straight one, in m (100 m per unit, as L0). See diversity.py
        return [((steerable[0] - straight[0])*100, (steerable[1] - straight[1])*100) for steerable, straight in self.positionTrace]

    def _record_positions(self) -> None:  # Copies, since the boats' positions are changed in place
        self.positionTrace.append((tuple(self.simWorld.steerable_pos), tuple(self.simWorld.straight_pos)))

    def reward(self, # Reward function.
        p,  # Transition probability
        e,  # An episode accured (e.g. boats crashed or NMAC)
        d,  # Closest distance between the boats throughout the simulation
        terminal):  # Simulation has terminated
        if terminal:
            if e:
                return self.collision_reward
            else:
                return -d
        else:
            return math.log(p)

    def plot(self) -> None:
        self.simWorld.plot(self._generate_action_trace(self.actionTrace))

    def _get_transition_probability(self, action):
        if self.lastActionSeed is None:
            return 1
        else:
            return 1-abs(action - self.lastActionSeed)  # TODO: Check if this is correct
    
    def _get_action_from_seed(self, actionSeed):
        return actionSeed * self.totalRange + self.minAction
        
    def _generate_action_trace(self, actionSeedTrace):
        actionTrace = []
        for actionSeed in actionSeedTrace:
            actionTrace.append(self._get_action_from_seed(actionSeed))
        return actionTrace
