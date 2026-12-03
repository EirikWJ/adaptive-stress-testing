import numpy as np

# How different the failures a solver finds are, measured the same way for every solver (see
# papers/erl-ast-spec.md, "Outputs"). An episode's path is the adversary's position relative to
# the own ship [m] over the episode (sim.get_relative_path()), so it describes the encounter
# itself (from which side and how the adversary comes) wherever on the map it happens, also with
# random starts. Paths are resampled to PATH_POINTS points evenly spread over the episode's time,
# so episodes of different length compare, and the distance between two paths is the mean
# distance between their corresponding points.

PATH_POINTS = 20
SCENARIO_THRESHOLD = 200.0  # [m] Collision paths closer than this to an earlier one are the same scenario (2.5 ship lengths)
MAX_PAIRWISE_PATHS = 300  # Mean pairwise distance over at most this many paths, evenly picked, so it stays cheap


def resample(path, points = PATH_POINTS) -> np.ndarray:  # (points, 2) array, linear between the recorded positions
    path = np.asarray(path, dtype=float)
    if len(path) == 1:
        return np.repeat(path, points, axis=0)
    recorded = np.linspace(0, 1, len(path))
    wanted = np.linspace(0, 1, points)
    return np.column_stack([np.interp(wanted, recorded, path[:, k]) for k in range(2)])


def path_distance(a, b) -> float:  # Mean distance between corresponding points of two resampled paths [m]
    return float(np.mean(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)))


def mean_pairwise_distance(paths) -> float:  # Behavioural diversity of a set of resampled paths [m]. None for fewer than two
    if len(paths) < 2:
        return None
    if len(paths) > MAX_PAIRWISE_PATHS:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, MAX_PAIRWISE_PATHS).round().astype(int)]
    stacked = np.asarray(paths)  # (n, points, 2)
    distances = np.linalg.norm(stacked[:, None] - stacked[None, :], axis=3).mean(axis=2)
    n = len(stacked)
    return float(distances[np.triu_indices(n, k=1)].mean())


class ScenarioCounter:
    ''' Counts distinct collision scenarios: a collision path is a new scenario if it is at least
        threshold [m] from every earlier scenario's first path (leader clustering, in the order the
        solver found them). Unique action traces say little here, since continuous actions make
        almost every trace unique even when the paths are the same
    '''

    def __init__(self, threshold = SCENARIO_THRESHOLD) -> None:
        self.threshold = threshold
        self.leaders = []  # The first path of every scenario

    def add(self, path) -> bool:  # True if path is a new scenario
        if self.leaders:
            distances = np.linalg.norm(np.asarray(self.leaders) - np.asarray(path)[None], axis=2).mean(axis=1)
            if distances.min() < self.threshold:
                return False
        self.leaders.append(np.asarray(path))
        return True

    def count(self) -> int:
        return len(self.leaders)
