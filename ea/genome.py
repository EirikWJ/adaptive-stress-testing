import math

import numpy as np

# Laursen's genotypes (EA-MAST, MS thesis 2024 sec. 3.3.2), in his units and frame:
#   s = [north, east, heading]: the adversary's start (m, m, rad), the own ship starts at (0, 0) going "north"
#   d = [speed_mean, speed_std, heading_mean, heading_std]: the disturbance rules (m/s, m/s, rad, rad)
#   z = s + d
# An individual is a list of floats in the order of GENES[genotype]. The GA settings (eaParams)
# come from parameters_ea_laursen.json. Nothing here touches the simulator: whether a start is on
# the map is asked through isOnMap(north, east), given by the caller.

S_GENES = ("north", "east", "heading")
D_GENES = ("speed_mean", "speed_std", "heading_mean", "heading_std")
GENES = {"s": S_GENES, "d": D_GENES, "z": S_GENES + D_GENES}
MUTATION_KIND = {"north": "coordinate", "east": "coordinate", "heading": "heading",  # Which mutation sigma each gene uses
                 "speed_mean": "disturbance", "speed_std": "disturbance", "heading_mean": "disturbance", "heading_std": "disturbance"}
HEADING_GENES = ("heading", "heading_mean")


def random_individual(genotype, eaParams, rng, isOnMap) -> list:
    ''' Laursen's random initialisation. d: means from U[mean_low, mean_high], standard
        deviations from U[std_low, std_high]. s: a distance from U[distance_low, distance_high]
        in a uniform direction from the own ship, heading back towards it (direction + pi).
    '''
    init = eaParams["init"]
    genes = {}
    if genotype in ("s", "z"):
        distance = rng.uniform(init["distance_low"], init["distance_high"])
        direction = rng.uniform(0, 2*math.pi)
        genes.update(north=distance*math.cos(direction), east=distance*math.sin(direction), heading=direction + math.pi)
    if genotype in ("d", "z"):
        genes.update(speed_mean=rng.uniform(init["mean_low"], init["mean_high"]), speed_std=rng.uniform(init["std_low"], init["std_high"]),
                     heading_mean=rng.uniform(init["mean_low"], init["mean_high"]), heading_std=rng.uniform(init["std_low"], init["std_high"]))
    return repair([genes[gene] for gene in GENES[genotype]], genotype, eaParams, isOnMap)


def tournament(fitnesses, eaParams, rng) -> int:  # Index of the fittest of tournament_size distinct individuals drawn at random
    contestants = rng.choice(len(fitnesses), size=eaParams["tournament_size"], replace=False)
    return int(max(contestants, key=lambda i: fitnesses[i]))


def crossover(parent1, parent2, eaParams, rng) -> tuple:
    ''' Uniform crossover with probability crossover_rate (else copies of the parents): each gene
        comes from either parent with probability 0.5, and the second child gets the other one
    '''
    if rng.uniform() >= eaParams["crossover_rate"]:
        return list(parent1), list(parent2)
    fromFirst = rng.uniform(size=len(parent1)) < 0.5
    child1 = [a if first else b for a, b, first in zip(parent1, parent2, fromFirst)]
    child2 = [b if first else a for a, b, first in zip(parent1, parent2, fromFirst)]
    return child1, child2


def mutate(individual, genotype, eaParams, rng) -> list:  # Gaussian: each gene with probability mutation_rate gets N(0, sigma of its kind)
    sigmas = eaParams["mutation_sigma"]
    mutated = []
    for gene, value in zip(GENES[genotype], individual):
        if rng.uniform() < eaParams["mutation_rate"]:
            value += rng.normal(0, sigmas[MUTATION_KIND[gene]])
        mutated.append(value)
    return mutated


def repair(individual, genotype, eaParams, isOnMap) -> list:
    ''' Keeps an individual within Laursen's bounds, and its start on our map:
        - speed_mean within [speed_mean_low, speed_mean_high], a negative standard deviation becomes 0
        - headings wrapped to [0, 2pi) (ours: he clips them, wrapping keeps the same direction)
        - a start closer than min_start_distance to the own ship is moved straight out to it
        - a start that is not on the map (ours: he had no map) is moved towards the own ship until
          it is, but never closer than min_start_distance
    '''
    bounds = eaParams["bounds"]
    genes = dict(zip(GENES[genotype], individual))
    for gene in HEADING_GENES:
        if gene in genes:
            genes[gene] %= 2*math.pi
    if "speed_mean" in genes:
        genes["speed_mean"] = min(max(genes["speed_mean"], bounds["speed_mean_low"]), bounds["speed_mean_high"])
        genes["speed_std"] = max(genes["speed_std"], 0.0)
        genes["heading_std"] = max(genes["heading_std"], 0.0)
    if "north" in genes:
        genes["north"], genes["east"] = repair_start(genes["north"], genes["east"], bounds["min_start_distance"], isOnMap)
    return [float(genes[gene]) for gene in GENES[genotype]]


def repair_start(north, east, minDistance, isOnMap) -> tuple:
    distance = math.hypot(north, east)
    if distance < minDistance:
        if distance == 0:  # No direction to move it out along: straight ahead
            north, east, distance = 1.0, 0.0, 1.0
        # A hair beyond the minimum, since rounding can put a start moved to exactly minDistance just inside it
        target = minDistance*(1 + 1e-9)
        north, east, distance = north*target/distance, east*target/distance, target
    if isOnMap(north, east):
        return north, east
    for shrunk in np.linspace(distance, minDistance, 101)[1:]:  # Towards the own ship in 1 % steps of the way
        if isOnMap(north*shrunk/distance, east*shrunk/distance):
            return north*shrunk/distance, east*shrunk/distance
    raise ValueError(f'No start on the map between ({north:.1f}, {east:.1f}) and the minimum distance {minDistance} from the own ship')


def to_params(individual, genotype, baseParams) -> dict:  # baseParams with the individual's genes written into laursen.start / laursen.disturbance
    params = {**baseParams, "laursen": {**baseParams["laursen"]}}
    genes = dict(zip(GENES[genotype], individual))
    if genotype in ("s", "z"):
        params["laursen"]["start"] = {gene: genes[gene] for gene in S_GENES}
    if genotype in ("d", "z"):
        params["laursen"]["disturbance"] = {gene: genes[gene] for gene in D_GENES}
    return params


def diversity(population, genotype) -> float:
    ''' Mean distance between all pairs of individuals, each gene divided by its typical range
        (coordinates 280 m, speed mean 12 m/s, standard deviations 5) and headings by pi as the
        shortest angle between them, so 0 means all individuals are the same
    '''
    scale = {"north": 280.0, "east": 280.0, "speed_mean": 12.0, "speed_std": 5.0, "heading_std": 5.0}
    genes = GENES[genotype]
    distances = []
    for i in range(len(population)):
        for j in range(i + 1, len(population)):
            squared = 0.0
            for gene, a, b in zip(genes, population[i], population[j]):
                if gene in HEADING_GENES:
                    difference = abs((a - b + math.pi) % (2*math.pi) - math.pi)/math.pi
                else:
                    difference = (a - b)/scale[gene]
                squared += difference**2
            distances.append(math.sqrt(squared))
    return float(np.mean(distances)) if distances else 0.0
