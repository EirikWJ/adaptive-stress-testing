import json, math

from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from plotOutput import finish_figure

from sim.marast.marastPath import REPO_ROOT
from sim.marast.scenario import (build_two_ship_env, get_laursen_start, get_route_bearing, get_start_area_center,
                                 has_fixed_start, sample_free_start)

from env_wrappers.multiship_env.env import AssetInfo

SWIMMER_COLORS = ("tab:green", "tab:olive", "tab:cyan", "tab:purple", "tab:brown", "tab:pink")

def _wrap_to_pi(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi

class MarAstSimInterface:
    ''' Same interface as sim.simInterface.SimInterface, but backed by MAR-AST's Ship in
        Transit simulator. The own ship follows its route with SBMPC collision avoidance.
        The action seed steers the adversary ship, held for one action period:
        - adversary_mode "route": seed in [0,1] -> heading offset on its LOS heading
        - adversary_mode "free": no route. It starts at a random position and heading (from a
          start seed) or at a fixed start, and seed in [0,1] -> turn of its commanded heading
        - adversary_mode "laursen": as in Laursen's EA-MAST (MAST black-box). No route, a fixed
          start in his frame (params["laursen"]), and the seed seeds a random generator that
          draws a desired speed and an absolute desired heading from his disturbance rules
        own_colav "none" turns the own ship's SBMPC off, so it follows its route without evading.
        Swimmers (any number) move on seeded random paths. The own ship's SBMPC avoids them.
        Only own ship vs adversary counts as a collision: a ship that hits a swimmer stops,
        which ends the episode without one.
    '''

    def __init__(self, parameterFile = "parameters_marast.json", params = None) -> None:  # Initiates simulation at state zero
        if params is None:  # params: the parameters as a dict, instead of reading parameterFile
            with open(REPO_ROOT / parameterFile) as f:
                params = json.load(f)
        self.params = params
        self.env, self.assets, self.map_gdfs = build_two_ship_env(params)
        self.ownShip = self.assets[0].ship_model
        self.adversary = self.assets[1].ship_model
        self.swimmers = [asset.ship_model for asset in self.assets[2:]]  # MovingObjectModel. Hitting one ends the episode, but is not a found collision
        self.stepsPerAction = max(1, round(params["action_period"]/params["time_step"]))
        self.maxOffset = math.radians(params["max_heading_offset_deg"])
        self.offsetSigma = math.radians(params["heading_offset_sigma_deg"])
        self.transition_model = params["transition_model"]
        self.collision_distance = params["collision_distance"]
        self.interpolate_distance = params.get("interpolate_closest_distance", False)  # Closest distance also between sim steps
        self.collision_reward = params["collision_reward"]
        self.miss_distance_scale = params["miss_distance_scale"]
        self.miss_distance = params.get("miss_distance", "closest")  # "closest": during the episode. "final": at its end (Laursen)
        self.pass_margin = params.get("pass_margin")  # None: never ends because the ships have passed (Laursen)
        self.max_sim_time = params["max_sim_time"]
        adversaryMode = params.get("adversary_mode", "route")
        self.freeAdversary = adversaryMode in ("free", "laursen")  # No route: steered by its commanded heading
        self.laursen = adversaryMode == "laursen"
        self.startSeed = None  # Start seed of the current episode. Only used by the free adversary
        self.randomise_start = False
        if self.laursen:
            self.laursenParams = params["laursen"]
            self.fixedStart = True
            navigate = self.ownShip.auto_pilot.navigate
            self.ownRoute = np.column_stack([navigate.north, navigate.east])
            self.routeBearing = get_route_bearing(self.ownRoute)  # Laursen's "north"
            self.laursenStart = get_laursen_start(self.laursenParams, self.env.map, self.ownRoute)
            self.anchor = self.laursenStart[:2]
        elif self.freeAdversary:
            self.freeParams = params["free_adversary"]
            self.maxTurn = math.radians(self.freeParams["max_turn_deg"])
            self.turnSigma = math.radians(self.freeParams["turn_sigma_deg"])
            self.fixedStart = has_fixed_start(self.freeParams)  # The same start from the parameter file every episode, no start seed
            self.randomise_start = self.freeParams["randomise_start_each_episode"] and not self.fixedStart
            self.nextStartSeed = self.freeParams["start_seed"]
            navigate = self.ownShip.auto_pilot.navigate
            self.ownRoute = np.column_stack([navigate.north, navigate.east])
            if self.fixedStart:
                self.anchor = (self.freeParams["start"]["north"], self.freeParams["start"]["east"])
            else:
                self.anchor = get_start_area_center(self.freeParams, self.ownRoute)
        else:
            navigate = self.adversary.auto_pilot.navigate
            self.anchor = (navigate.north[0], navigate.east[0])  # Start of the adversary's route
        self.reset_sim()

    def step(self, actionSeed) -> float:  # return reward
        if self.laursen:  # The seed draws a desired speed and heading, held until the next action
            speed, heading, logP = self._draw_disturbance(actionSeed)
            p = math.exp(logP)
            self.adversary.desired_speed = max(speed, 0.0)  # MAR-AST's throttle cannot reverse, so a negative speed means stop
            self.adversary.auto_pilot.commanded_heading = _wrap_to_pi(heading + self.routeBearing)
        elif self.freeAdversary:  # The seed turns the adversary, and it holds its new heading
            p = self._get_transition_probability(actionSeed)
            autopilot = self.adversary.auto_pilot
            autopilot.commanded_heading = _wrap_to_pi(autopilot.commanded_heading + self._get_action_from_seed(actionSeed))
        else:
            p = self._get_transition_probability(actionSeed)
            self.adversary.heading_offset = self._get_action_from_seed(actionSeed)
        for _ in range(self.stepsPerAction):
            self.env.step()
            self._record_positions()
            if self._check_endstate():
                break
        self.actionTrace.append(actionSeed)
        self.lastActionSeed = actionSeed
        return self.reward(p, self.is_failure_episode(), self.get_miss_distance(), self.sim_in_endstate)

    def get_miss_distance(self) -> float:  # d in the reward: the closest distance of the episode, or the distance at its end
        return self.closest_distance if self.miss_distance == "closest" else self._get_current_distance()

    def is_terminal(self) -> bool:
        return self.sim_in_endstate

    def is_failure_episode(self) -> bool:
        return self.collision_happened

    def get_state(self) -> List:
        return(self.actionTrace)

    def get_observation(self) -> List:  # What a DRL solver gets to see. Scaled to roughly [-1,1]
        own, adversary = self.ownShip, self.adversary
        positionScale, speedScale = 10000, 10
        observation = [(own.north - adversary.north)/positionScale, (own.east - adversary.east)/positionScale,
                       (adversary.north - self.anchor[0])/positionScale, (adversary.east - self.anchor[1])/positionScale,
                       math.sin(own.yaw_angle), math.cos(own.yaw_angle), own.forward_speed/speedScale,
                       math.sin(adversary.yaw_angle), math.cos(adversary.yaw_angle), adversary.forward_speed/speedScale,
                       self.closest_distance/positionScale]
        for swimmer in self.swimmers:  # Where each swimmer is relative to the adversary, so it can learn to avoid them
            observation += [(swimmer.north - adversary.north)/positionScale, (swimmer.east - adversary.east)/positionScale]
        if self.freeAdversary:  # The heading it is turning towards
            commandedHeading = adversary.auto_pilot.commanded_heading
            observation += [math.sin(commandedHeading), math.cos(commandedHeading)]
        return observation

    def set_state(self, state : Tuple, startSeed = None) -> None:  # Replays from the current start, or from startSeed if given
        self.reset_sim(self.startSeed if startSeed is None else startSeed)
        state = list(state)
        for actionSeed in state:
            self.step(actionSeed)

    def reset_sim(self, startSeed = None) -> None:  # startSeed: start of the free adversary. None gives the next one
        self.actionTrace = []
        self.lastActionSeed = None
        self.sim_in_endstate = False
        self.collision_happened = False
        self.terminal_reason = None
        self.env.reset(seed=self.params["env_seed"])
        if self.laursen:
            north, east, yaw = self.laursenStart
            self.adversary.north, self.adversary.east, self.adversary.yaw_angle = np.float64(north), np.float64(east), np.float64(yaw)
            self.adversary.auto_pilot.commanded_heading = yaw
            self.adversary.desired_speed = self.params["desired_speed"]  # Until the first action sets it
        elif self.freeAdversary:
            if self.fixedStart:  # No start seed, so action traces are stored and replayed without one
                startSeed = None
            elif startSeed is None:  # Same start every episode, or start_seed, start_seed+1, ... if randomised
                startSeed = self.nextStartSeed
                if self.randomise_start:
                    self.nextStartSeed += 1
            self.startSeed = startSeed
            north, east, yaw = sample_free_start(self.freeParams, startSeed, self.env.map, self.ownRoute)
            self.adversary.north, self.adversary.east, self.adversary.yaw_angle = np.float64(north), np.float64(east), np.float64(yaw)
            self.adversary.auto_pilot.commanded_heading = yaw
        # MAR-AST leaves some state behind between episodes. Clear it, so that an action
        # trace always replays to the same outcome:
        for asset in self.assets:  # env.reset() reuses the info object of the previous episode
            ship = asset.ship_model
            asset.info = AssetInfo(
                current_north=ship.north, current_east=ship.east, current_yaw_angle=ship.yaw_angle,
                forward_speed=ship.forward_speed, sideways_speed=ship.sideways_speed,
                name_tag=ship.name_tag, ship_length=ship.l_ship, ship_width=ship.w_ship)
            if hasattr(ship, "sbmpc"):  # The moving object has no SBMPC
                ship.sbmpc._params.P_ca_last_ = 1.0  # SBMPC remembers its last chosen offsets
                ship.sbmpc._params.Chi_ca_last_ = 0.0
                ship.sbmpc.active = False
        self.adversary.heading_offset = 0.0
        self.positionTrace = {"own": [], "adversary": [], "swimmers": [[] for _ in self.swimmers]}  # (north, east) per sim step
        self.speedTrace = {"own": [], "adversary": []}  # Forward speed [m/s] per sim step, for the plots
        self._record_positions()
        self.closest_distance = self._get_current_distance()
        self.closest_swimmer_distances = [(math.inf, math.inf) for _ in self.swimmers]  # (to own ship, to adversary). Not part of the reward
        self._update_swimmer_distances()

    def reward(self, # Reward function.
        p,  # Transition probability
        e,  # An episode accured (the ships collided)
        d,  # Miss distance between the ships [m], see get_miss_distance()
        terminal):  # Simulation has terminated
        if terminal:
            if e:
                return self.collision_reward
            else:
                return -d/self.miss_distance_scale
        else:
            return math.log(p)

    def plot(self) -> None:  # The ship paths of the episode the sim holds, with the speeds over time below
        fig, (ax, speedAx) = plt.subplots(2, 1, figsize=(9, 10), gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
        self.draw_paths(ax)
        self.draw_speeds(speedAx)
        finish_figure("ship_paths")

    def get_time_marks(self) -> tuple:
        # Every how many sim steps a time mark is drawn on the paths, and the interval in seconds: every
        # 60 s, or a multiple of 60 s that gives at most 30 marks in a long episode
        timeStep = self.params["time_step"]
        duration = (len(self.positionTrace["own"]) - 1)*timeStep
        interval = 60*max(1, math.ceil(duration/(30*60)))
        return max(1, round(interval/timeStep)), interval

    def draw_paths(self, ax, title = True, legend = True) -> None:
        ''' The ship paths on the map. Dots on both paths at the same times (every 60 s or more, see
            get_time_marks): the further apart the dots, the faster the ship. Thin grey lines join
            where the two ships were at the same time.
        '''
        self.map_gdfs[2].plot(ax=ax, color="#D8D2C4", zorder=0)  # Land
        for name, ship, color in (("Own ship", self.ownShip, "tab:blue"), ("Adversary ship", self.adversary, "tab:red")):
            trace = np.array(self.positionTrace["own" if ship is self.ownShip else "adversary"])
            navigate = ship.auto_pilot.navigate
            if not (ship is self.adversary and self.freeAdversary):  # The free adversary only has a dummy route
                ax.plot(navigate.east, navigate.north, color=color, linestyle=":", linewidth=1, label=f'{name} route')
            ax.plot(trace[:, 1], trace[:, 0], color=color, label=f'{name} path')
            ax.scatter(trace[0, 1], trace[0, 0], color=color, marker="o", zorder=5)
            ax.scatter(trace[-1, 1], trace[-1, 0], color=color, marker="x", zorder=5)
        swimmerTraces = [np.array(trace) for trace in self.positionTrace["swimmers"]]
        for i, (swimmer, trace, (toOwn, toAdversary)) in enumerate(zip(self.swimmers, swimmerTraces, self.closest_swimmer_distances)):
            color = SWIMMER_COLORS[i % len(SWIMMER_COLORS)]
            ax.plot(trace[:, 1], trace[:, 0], color=color,
                    label=f'{swimmer.name_tag} (seed {swimmer.seed}, closest: own {round(toOwn)} m, adversary {round(toAdversary)} m)')
            ax.scatter(trace[0, 1], trace[0, 0], color=color, marker="o", zorder=5)
            ax.scatter(trace[-1, 1], trace[-1, 0], color=color, marker="x", zorder=5)
        own, adversary = np.array(self.positionTrace["own"]), np.array(self.positionTrace["adversary"])
        stepsPerMark, interval = self.get_time_marks()
        marks = np.arange(0, len(own), stepsPerMark)
        for i in marks:  # Where both ships were at the same time
            ax.plot([own[i, 1], adversary[i, 1]], [own[i, 0], adversary[i, 0]], color="gray", linewidth=0.5, alpha=0.4, zorder=1)
        ax.plot([], [], color="gray", linewidth=0.5, alpha=0.6, label=f'Same time, every {interval} s (further apart dots: faster)')
        for trace, color in ((own, "tab:blue"), (adversary, "tab:red")):
            ax.scatter(trace[marks, 1], trace[marks, 0], color=color, s=10, zorder=4)
        closest = int(np.argmin(np.hypot(*(own - adversary).T)))
        ax.plot([own[closest, 1], adversary[closest, 1]], [own[closest, 0], adversary[closest, 0]],
                color="black", marker=".", label=f'Closest distance ({round(self.closest_distance)} m)')
        allPoints = np.vstack([own, adversary] + swimmerTraces)
        margin = 1500
        ax.set_xlim(allPoints[:, 1].min() - margin, allPoints[:, 1].max() + margin)
        ax.set_ylim(allPoints[:, 0].min() - margin, allPoints[:, 0].max() + margin)
        ax.set_aspect("equal")
        startText = ''
        if self.freeAdversary:
            if self.laursen:
                start = self.laursenParams["start"]
                startText = f'Laursen start ({round(start["north"], 1)}, {round(start["east"], 1)}, {round(start["heading"], 2)} rad). '
            else:
                startText = 'Fixed adversary start. ' if self.fixedStart else f'Adversary start seed {self.startSeed}. '
        if title:
            ax.set_title(f'Ship paths (o start, x end). {startText}\nEnded by: {self.terminal_reason}')
        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        if legend:
            ax.legend(fontsize="small")

    def draw_speeds(self, ax) -> None:  # Forward speed of both ships over the episode, and the time of the closest distance
        time = np.arange(len(self.speedTrace["own"]))*self.params["time_step"]
        ax.plot(time, self.speedTrace["own"], color="tab:blue", label="Own ship")
        ax.plot(time, self.speedTrace["adversary"], color="tab:red", label="Adversary ship")
        own, adversary = np.array(self.positionTrace["own"]), np.array(self.positionTrace["adversary"])
        closest = int(np.argmin(np.hypot(*(own - adversary).T)))
        ax.axvline(time[closest], color="black", linestyle="--", linewidth=1,
                   label="Collision" if self.collision_happened else f'Closest ({round(self.closest_distance)} m)')
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Speed [m/s]")
        topSpeed = max(max(self.speedTrace["own"]), max(self.speedTrace["adversary"]))
        ax.set_ylim(0, 1.1*topSpeed if topSpeed > 0 else 1)  # Not just bottom=0: a constant speed (L0 starts at full speed) lands on the top edge and is hidden
        ax.legend(fontsize="small")
        ax.grid(alpha=0.3)

    def _check_endstate(self) -> bool:
        distance = self._get_current_distance()
        closestThisStep = self._get_closest_distance_in_last_step() if self.interpolate_distance else distance
        if closestThisStep < self.closest_distance:
            self.closest_distance = closestThisStep
        self._update_swimmer_distances()
        collisionInfo = self.ownShip.stop_info["collision"]  # MAR-AST's own 50 m check, against every other asset
        ownColliders = collisionInfo[1] if isinstance(collisionInfo, list) else []  # False, or [True, names]
        if self.closest_distance < self.collision_distance or self.adversary.name_tag in ownColliders:
            self.collision_happened = True
            self.terminal_reason = "collision"
        elif self.ownShip.stop or self.adversary.stop:  # Hit a swimmer, grounding, navigation failure, reached endpoint...
            stopped = self.ownShip if self.ownShip.stop else self.adversary
            self.terminal_reason = f'{stopped.name_tag}: {", ".join(self._stop_reasons(stopped))}'
        elif self.pass_margin is not None and distance > self.closest_distance + self.pass_margin:
            self.terminal_reason = "ships have passed each other"
        elif self.ownShip.int.time >= self.max_sim_time:
            self.terminal_reason = "max simulation time"
        self.sim_in_endstate = self.terminal_reason is not None
        return self.sim_in_endstate

    def _stop_reasons(self, ship) -> List:  # MAR-AST stores a flag as either bool or [bool, detail]
        reasons = []
        for key, value in ship.stop_info.items():
            flag, detail = value if isinstance(value, list) else (value, None)
            if flag:
                reasons.append(f'{key} with {", ".join(detail)}' if key == "collision" and detail else key)
        return reasons

    def get_relative_path(self) -> List:  # The adversary's (north, east) relative to the own ship [m], every sim step of the episode. See diversity.py
        return [(adversary[0] - own[0], adversary[1] - own[1]) for own, adversary in zip(self.positionTrace["own"], self.positionTrace["adversary"])]

    def _record_positions(self) -> None:
        self.positionTrace["own"].append((float(self.ownShip.north), float(self.ownShip.east)))
        self.positionTrace["adversary"].append((float(self.adversary.north), float(self.adversary.east)))
        self.speedTrace["own"].append(float(self.ownShip.forward_speed))
        self.speedTrace["adversary"].append(float(self.adversary.forward_speed))
        for swimmer, trace in zip(self.swimmers, self.positionTrace["swimmers"]):
            trace.append((swimmer.north, swimmer.east))

    def _get_current_distance(self) -> float:
        return math.hypot(self.ownShip.north - self.adversary.north, self.ownShip.east - self.adversary.east)

    def _get_closest_distance_in_last_step(self) -> float:
        # The ships can move ~45 m towards each other in one 5 s step, so they can pass closer than
        # at either end of it. Assume both move in a straight line at constant speed during the step
        own, adversary = self.positionTrace["own"][-2:], self.positionTrace["adversary"][-2:]
        startNorth, startEast = own[0][0] - adversary[0][0], own[0][1] - adversary[0][1]  # Own ship relative to the adversary
        changeNorth = own[-1][0] - adversary[-1][0] - startNorth
        changeEast = own[-1][1] - adversary[-1][1] - startEast
        changeSquared = changeNorth**2 + changeEast**2
        fraction = 0.0 if changeSquared == 0 else min(1.0, max(0.0, -(startNorth*changeNorth + startEast*changeEast)/changeSquared))
        return math.hypot(startNorth + fraction*changeNorth, startEast + fraction*changeEast)

    def _update_swimmer_distances(self) -> None:
        self.closest_swimmer_distances = [
            (min(toOwn, math.hypot(self.ownShip.north - swimmer.north, self.ownShip.east - swimmer.east)),
             min(toAdversary, math.hypot(self.adversary.north - swimmer.north, self.adversary.east - swimmer.east)))
            for swimmer, (toOwn, toAdversary) in zip(self.swimmers, self.closest_swimmer_distances)]

    def _get_transition_probability(self, actionSeed):
        if self.transition_model == "gaussian":  # Following the route (no offset), or going straight (no turn), is the most likely behaviour
            action = self._get_action_from_seed(actionSeed)
            sigma = self.turnSigma if self.freeAdversary else self.offsetSigma
            return math.exp(-action**2/(2*sigma**2))
        if self.lastActionSeed is None:  # "smooth": Same as SimInterface, penalizes change between actions
            return 1
        return 1-abs(actionSeed - self.lastActionSeed)

    def _draw_disturbance(self, actionSeed):
        ''' Laursen: the seed seeds a random generator (as MAST black-box, where the solver passes
            a seed and the simulator samples the disturbances with it), which draws a desired speed
            [m/s] and an absolute desired heading [rad, Laursen's frame] from the normal
            distributions in laursen.disturbance. Returns (speed, heading, log p), where log p is
            the sum of the two log densities. A density can be above 1, so log p can be positive.
        '''
        rules = self.laursenParams["disturbance"]
        minStd = self.laursenParams["min_std"]  # He sets a negative std to 0, which has no density
        rng = np.random.default_rng(int(actionSeed*2**32))
        logP = 0.0
        values = []
        for mean, std in ((rules["speed_mean"], rules["speed_std"]), (rules["heading_mean"], rules["heading_std"])):
            std = max(std, minStd)
            value = rng.normal(mean, std)
            logP += -0.5*((value - mean)/std)**2 - math.log(std*math.sqrt(2*math.pi))
            values.append(value)
        return values[0], values[1], logP

    def _get_action_from_seed(self, actionSeed):  # Heading offset [rad], or turn [rad] for the free adversary
        return (2*actionSeed - 1) * (self.maxTurn if self.freeAdversary else self.maxOffset)
