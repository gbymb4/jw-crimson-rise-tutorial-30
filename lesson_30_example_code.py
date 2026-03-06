# -*- coding: utf-8 -*-
"""
Created on Fri Mar  6 15:35:01 2026

@author: taske
"""

"""
Session 30 – Example Script
Genetic Algorithms with DEAP: Evolving Weights for Linear Regression
=====================================================================

Problem:  Given data generated from  y = 3x + 1.5 + noise,
          find weights [w, b] that minimise MSE.
True answer: w ≈ 3.0,  b ≈ 1.5

Run:  pip install deap matplotlib numpy
      python session30_example.py
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# ─────────────────────────────────────────────
# 1.  Generate Dataset
# ─────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

TRUE_W = 3.0
TRUE_B = 1.5

X = np.linspace(-3, 3, 80)
y = TRUE_W * X + TRUE_B + np.random.normal(0, 0.8, 80)

# ─────────────────────────────────────────────
# 2.  Define Fitness and Individual
# ─────────────────────────────────────────────
# weights=(-1.0,) tells DEAP to MINIMISE the value we return
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

# ─────────────────────────────────────────────
# 3.  Build Toolbox
# ─────────────────────────────────────────────
toolbox = base.Toolbox()

# Each gene is a random float in [-10, 10]
toolbox.register("attr_float", random.uniform, -10, 10)

# An individual has 2 genes: [w, b]
toolbox.register("individual", tools.initRepeat,
                 creator.Individual, toolbox.attr_float, n=2)

# A population is a list of individuals
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# ─────────────────────────────────────────────
# 4.  Fitness Function
# ─────────────────────────────────────────────
def evaluate(individual):
    w, b = individual
    y_pred = w * X + b
    mse = np.mean((y - y_pred) ** 2)
    return (mse,)   # must return a tuple!

toolbox.register("evaluate", evaluate)

# ─────────────────────────────────────────────
# 5.  Genetic Operators
# ─────────────────────────────────────────────
# Crossover: one-point crossover
toolbox.register("mate", tools.cxOnePoint)

# Mutation: randomly shuffle a gene back to a new random value
toolbox.register("mutate", tools.mutUniformInt,
                 low=-10, up=10, indpb=0.5)

# Selection: tournament — pick the best out of 3 random individuals
toolbox.register("select", tools.selTournament, tournsize=3)

# ─────────────────────────────────────────────
# 6.  Run the GA
# ─────────────────────────────────────────────
POP_SIZE = 100
N_GEN    = 60
CXPB     = 0.7   # crossover probability
MUTPB    = 0.2   # mutation probability

pop = toolbox.population(n=POP_SIZE)
hof = tools.HallOfFame(1)   # keeps the single best individual ever seen

stats = tools.Statistics(lambda ind: ind.fitness.values[0])
stats.register("min",  np.min)
stats.register("mean", np.mean)

pop, logbook = algorithms.eaSimple(
    pop, toolbox,
    cxpb=CXPB, mutpb=MUTPB, ngen=N_GEN,
    stats=stats, halloffame=hof,
    verbose=True,
)

# ─────────────────────────────────────────────
# 7.  Results
# ─────────────────────────────────────────────
best_w, best_b = hof[0]
print(f"\nTrue values :  w = {TRUE_W},  b = {TRUE_B}")
print(f"GA found    :  w = {best_w:.4f},  b = {best_b:.4f}")
print(f"MSE         :  {evaluate(hof[0])[0]:.4f}")

# ─────────────────────────────────────────────
# 8.  Visualisation
# ─────────────────────────────────────────────
gen   = logbook.select("gen")
mins  = logbook.select("min")
means = logbook.select("mean")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Session 30 – GA for Linear Regression", fontweight="bold")

# Plot 1: data + regression lines
x_line = np.linspace(X.min(), X.max(), 200)
ax1.scatter(X, y, alpha=0.5, color="steelblue", s=25, label="Noisy data")
ax1.plot(x_line, TRUE_W * x_line + TRUE_B, "g--", lw=2,
         label=f"True  (w={TRUE_W}, b={TRUE_B})")
ax1.plot(x_line, best_w * x_line + best_b, "r-", lw=2,
         label=f"GA    (w={best_w:.2f}, b={best_b:.2f})")
ax1.set_title("Regression Lines")
ax1.set_xlabel("x"); ax1.set_ylabel("y")
ax1.legend(); ax1.grid(True, alpha=0.3)

# Plot 2: fitness over generations
ax2.plot(gen, mins,  "r-",  lw=2, label="Best MSE")
ax2.plot(gen, means, "b--", lw=1.5, label="Mean MSE")
ax2.set_title("Fitness Over Generations")
ax2.set_xlabel("Generation"); ax2.set_ylabel("MSE")
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("session30_example_results.png", dpi=130, bbox_inches="tight")
plt.show()
print("Plot saved → session30_example_results.png")
