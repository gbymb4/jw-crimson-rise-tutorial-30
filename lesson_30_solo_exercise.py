# -*- coding: utf-8 -*-
"""
Created on Fri Mar  6 15:35:14 2026

@author: taske
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# 1.  Dataset  (do not modify)
# ─────────────────────────────────────────────
TRUE_COEFFS = [2.0, -1.0, 0.5, 1.0]   # a, b, c, d

X = np.linspace(-2, 2, 100)
y = (TRUE_COEFFS[0] * X**3 + TRUE_COEFFS[1] * X**2
     + TRUE_COEFFS[2] * X   + TRUE_COEFFS[3]
     + np.random.normal(0, 0.5, 100))

# ─────────────────────────────────────────────
# 2.  Fitness Function
# ─────────────────────────────────────────────
def evaluate(individual):
    # TODO: unpack individual into a, b, c, d
    # TODO: compute y_pred = a*X**3 + b*X**2 + c*X + d
    # TODO: return (mse,)  — don't forget the tuple!
    pass


# ─────────────────────────────────────────────
# 3.  DEAP Setup
# ─────────────────────────────────────────────
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("attr_float", random.uniform, -10, 10)

# TODO: register individual with n=4 genes (one per coefficient)
# TODO: register population
# TODO: register evaluate

# ── Genetic operators ────────────────────────────────────────────────────────
# The example used cxOnePoint + mutUniformInt + selTournament.
# For this exercise, try swapping at least ONE operator for something different.
#
# Crossover options:
#   tools.cxTwoPoint          — two-point crossover
#   tools.cxUniform(indpb=.5) — each gene independently swapped
#
# Mutation options:
#   tools.mutFlipBit(indpb=.5)              — flips bits (for binary problems)
#   tools.mutShuffleIndexes(indpb=.5)       — shuffles gene positions
#   tools.mutGaussian(mu=0, sigma=1, indpb=.4) — adds Gaussian noise per gene
#
# Selection options:
#   tools.selRoulette          — fitness-proportionate selection
#   tools.selBest              — always pick the top k (greedy)
#   tools.selTournament(tournsize=5) — larger tournament = more pressure
#
# TODO: register mate, mutate, select
#       use at least one operator that differs from the example script


# ─────────────────────────────────────────────
# 4.  Run
# ─────────────────────────────────────────────
POP_SIZE = 150
N_GEN    = 80
CXPB     = 0.7
MUTPB    = 0.2

pop = toolbox.population(n=POP_SIZE)
hof = tools.HallOfFame(1)

stats = tools.Statistics(lambda ind: ind.fitness.values[0])
stats.register("min",  np.min)
stats.register("mean", np.mean)

# TODO: call algorithms.eaSimple and store pop, logbook


# ─────────────────────────────────────────────
# 5.  Results & Plot
# ─────────────────────────────────────────────
# TODO: print the true coefficients vs what the GA found
# TODO: create a 2-panel plot:
#         Left  — scatter of data, true curve, GA curve
#         Right — best MSE and mean MSE over generations


# ─────────────────────────────────────────────
# Reflection Questions (answer in comments)
# ─────────────────────────────────────────────

# Q1: Which operator did you swap out, and which did you replace it with?
#     Did the change improve or worsen convergence, and why do you think that is?
#
# YOUR ANSWER:

# Q2: With 4 coefficients instead of 2, did the GA need more generations
#     or a larger population to converge? What does this tell you about
#     how search difficulty scales with the number of genes?
#
# YOUR ANSWER:

# Q3: Look at the recovered coefficients. Which one was hardest to find
#     accurately? Can you explain why based on the shape of the polynomial?
#
# YOUR ANSWER: