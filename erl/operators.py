import copy, math

import numpy as np
import torch

# ERL's GA operators (Khadka & Tumer 2018, papers/1805.07917v2.pdf, Algorithms 1 and 3), on
# copies of Stable-Baselines3's SAC actor. The settings come from parameters_erl.json, and rng
# is a numpy Generator, so the same seed always gives the same population.
#
# The actor's log_std layer only matters when SAC samples actions. The population always acts
# deterministically (the mean action), so changing log_std would change nothing: crossover and
# mutation leave it out, and an actor's genes are the layers in get_neuron_layers().

def get_neuron_layers(actor) -> list:  # (weight, bias) of every Linear layer the deterministic action passes through
    layers = [module for module in actor.latent_pi if isinstance(module, torch.nn.Linear)] + [actor.mu]
    return [(layer.weight, layer.bias) for layer in layers]


def tournament(fitnesses, tournamentSize, rng) -> int:  # Index of the fittest of tournamentSize individuals drawn with replacement
    contestants = rng.integers(len(fitnesses), size=tournamentSize)
    return int(max(contestants, key=lambda i: fitnesses[i]))


def crossover(receiver, donor, rng) -> None:
    ''' ERL's crossover, in place on receiver: in every layer, a random number (0 to 2 x the
        layer's neurons, as ERL) of randomly chosen neurons are copied from donor. A neuron is a
        row of the weight matrix (its incoming weights) together with its bias. ERL's code crosses
        the rows and the biases separately, which splits a neuron between the parents (see
        papers/erl-ast-spec.md, Deviations)
    '''
    with torch.no_grad():
        for (receiverWeight, receiverBias), (donorWeight, donorBias) in zip(get_neuron_layers(receiver), get_neuron_layers(donor)):
            neurons = receiverWeight.shape[0]
            for neuron in rng.integers(neurons, size=int(rng.integers(2*neurons))):
                receiverWeight[neuron] = donorWeight[neuron]
                receiverBias[neuron] = donorBias[neuron]


def mutate(actor, settings, rng) -> None:
    ''' ERL's mutation (Algorithm 3), in place: in every weight matrix, mutation_fraction of its
        size in entries (drawn with replacement) each get one of
          - with super_mutation_probability: + N(0, (super_mutation_strength |w|)^2)
          - else with reset_probability:      a new value from N(0, 1)
          - else:                             + N(0, (mutation_strength |w|)^2)
        The biases are not mutated, as in Algorithm 3, which mutates the weight matrices.
    '''
    with torch.no_grad():
        for weight, _ in get_neuron_layers(actor):
            rows, columns = weight.shape
            for _ in range(int(math.ceil(settings["mutation_fraction"]*rows*columns))):
                i, j = int(rng.integers(rows)), int(rng.integers(columns))
                draw = rng.random()
                if draw < settings["super_mutation_probability"]:
                    weight[i, j] += rng.normal(0, settings["super_mutation_strength"]*abs(float(weight[i, j])))
                elif rng.random() < settings["reset_probability"]:
                    weight[i, j] = rng.normal(0, 1)
                else:
                    weight[i, j] += rng.normal(0, settings["mutation_strength"]*abs(float(weight[i, j])))


def next_generation(population, fitnesses, settings, rng) -> tuple:
    ''' One ERL generation step (Algorithm 1, lines 9-19). Returns (new population, index in the
        old population of each new actor's parent, whether each new actor is an unchanged elite):
          - the `elites` fittest actors are kept unchanged
          - every other place gets a copy of a tournament winner, which with crossover_probability
            receives neurons from a random elite, and with mutation_probability is then mutated
        The old actors are not changed: every new actor is a copy.
    '''
    ranked = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
    eliteIndices = ranked[:settings["elites"]]
    newPopulation = [copy.deepcopy(population[i]) for i in eliteIndices]
    parents = list(eliteIndices)
    while len(newPopulation) < len(population):
        parent = tournament(fitnesses, settings["tournament_size"], rng)
        child = copy.deepcopy(population[parent])
        if eliteIndices and rng.random() < settings["crossover_probability"]:
            crossover(child, population[eliteIndices[int(rng.integers(len(eliteIndices)))]], rng)
        if rng.random() < settings["mutation_probability"]:
            mutate(child, settings, rng)
        newPopulation.append(child)
        parents.append(parent)
    isElite = [i < len(eliteIndices) for i in range(len(newPopulation))]
    return newPopulation, parents, isElite


def get_genes(actor) -> np.ndarray:  # All genes as one vector, for tests and diversity measures
    return np.concatenate([tensor.detach().numpy().ravel() for layer in get_neuron_layers(actor) for tensor in layer])
