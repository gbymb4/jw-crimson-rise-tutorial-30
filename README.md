# Deep Learning with PyTorch – Session 30
## Genetic Algorithms & Evolutionary Optimization
### An introduction to bio-inspired, gradient-free optimization — plus a bridge to Reinforcement Learning

---

### Session Objective
By the end of this session, you will:
- Understand what Genetic Algorithms are and when to use them over gradient descent
- Implement a full GA pipeline in Python using the **DEAP** framework
- Use a GA to evolve weights for a regression problem **without backpropagation**
- Understand where Reinforcement Learning fits in relation to GAs
- Be ready to tackle the Knapsack 0-1 problem in Session 31

---

### Session Timeline (1 Hour)

| Time | Activity |
|------|----------|
| 0:00 – 0:05 | 1. Welcome & Paradigm Shift |
| 0:05 – 0:20 | 2. Genetic Algorithm Core Concepts |
| 0:20 – 0:35 | 3. DEAP Framework Walkthrough |
| 0:35 – 0:50 | 4. GA for Regression – Live Build |
| 0:50 – 1:00 | 5. Reflection & RL Bridge |

---

### Part 1: The Paradigm Shift — Why Not Just Use Gradients? (5 min)

So far in this course, every optimizer you've used — SGD, Adam, RMSProp — relies on one thing: **the gradient**. You compute how the loss changes with respect to weights, and you step downhill. This is incredibly powerful for neural networks, but it has blind spots.

**When Gradient Descent Struggles:**
- The loss function is not differentiable (e.g., discrete choices, combinatorial problems)
- The search space has many local minima and the landscape is highly non-convex
- You don't have a loss function at all — just a score or simulation result
- The problem is not about weights at all (scheduling, routing, game strategies)

This is where bio-inspired optimization enters. **Genetic Algorithms (GAs)** borrow from evolutionary biology: survival of the fittest, reproduction, and mutation. No derivatives required — just a way to score a candidate solution.

#### Gradient Descent vs. Genetic Algorithms

| Aspect | Gradient Descent (Deep Learning) | Genetic Algorithm |
|--------|----------------------------------|-------------------|
| Search strategy | Follow the gradient downhill | Evolve a population of solutions |
| Requires derivatives? | Yes — backprop | No — only fitness score needed |
| Good for | Differentiable, smooth loss surfaces | Discrete, non-differentiable, noisy |
| Risk | Local minima, vanishing gradients | Slow convergence, large populations |
| Example use | Train neural network weights | Optimize hyperparameters, scheduling |

#### Where Does Reinforcement Learning Fit?

GAs and RL are often mentioned together as "non-gradient" approaches, but they solve different problems. Today we focus entirely on GAs. RL will be the subject of Block 8.

| | Genetic Algorithms | Reinforcement Learning |
|---|---|---|
| Core idea | Evolve a population | Learn from rewards over time |
| When to use | Optimization, combinatorics | Sequential decision-making |
| Data needed | Problem-defined fitness | Environment interactions |
| Today? | ✅ We build this | 🔜 Introduced, next block |

> **Key Insight:** Genetic Algorithms shine when: (1) the problem is discrete or combinatorial, (2) you only need a fitness score — not a gradient, (3) parallelism is available (populations evolve naturally in parallel). Neural networks trained with backprop are almost always faster for continuous optimization tasks — but GAs are irreplaceable for the problems they're designed for.

---

### Part 2: Genetic Algorithm Core Concepts (15 min)

A Genetic Algorithm maintains a **population** of candidate solutions. Each solution is called an **individual**, and its quality is measured by a **fitness function**. Over generations, better individuals reproduce, passing their traits to offspring — which are also subject to random mutation.

#### The 5-Step GA Loop

1. **Initialize** — Create a random population of N individuals
2. **Evaluate** — Score every individual with your fitness function
3. **Select** — Choose parents (better fitness = higher chance of selection)
4. **Crossover (Recombination)** — Combine two parents to create offspring
5. **Mutate** — Apply small random changes to offspring

Repeat steps 2–5 for G generations, or until a convergence criterion is met.

#### Key Vocabulary

| Term | Meaning |
|------|---------|
| Individual | One candidate solution (e.g., a set of weights, a route, a selection of items) |
| Population | The full set of individuals in one generation |
| Chromosome | The encoded representation of an individual (often a list of floats or bits) |
| Gene | A single value within a chromosome |
| Fitness | The score that evaluates how good an individual is — higher is better (by convention) |
| Selection | Tournament, roulette wheel, or rank-based selection of parents |
| Crossover | One-point, two-point, or uniform blending of two parent chromosomes |
| Mutation | Small random perturbation applied to genes (prevents premature convergence) |
| Generation | One complete cycle of evaluate → select → crossover → mutate |

#### The Fitness Function is Everything

Unlike neural networks where the loss function is fixed (MSE, cross-entropy, etc.), in a GA **you define the fitness function**. This is both the freedom and the responsibility of evolutionary optimization.

> **Design Tip:** Fitness functions should be: (1) fast to compute — you evaluate it for every individual in every generation, (2) smooth enough to reward partial progress — an all-or-nothing fitness makes the GA behave like random search, and (3) clearly maximized, not minimized — DEAP works with maximization by convention (use negative MSE for regression).

---

### Part 3: The DEAP Framework (15 min)

**DEAP** (Distributed Evolutionary Algorithms in Python) is the standard Python framework for evolutionary computation. It provides building blocks for populations, fitness functions, genetic operators, and algorithms — without forcing a rigid structure on you.

```bash
pip install deap
```

**DEAP's Core Building Blocks:**
- `creator` — Dynamically creates Fitness and Individual classes
- `toolbox` — A container that registers your operators (evaluate, mate, mutate, select)
- `algorithms` — Ready-made loops like `eaSimple` (you can also write your own)
- `tools` — Statistics, Hall of Fame, selection operators

#### Minimal DEAP Skeleton

```python
from deap import base, creator, tools, algorithms
import random

# 1. Define fitness (maximizing a single objective)
creator.create('FitnessMax', base.Fitness, weights=(1.0,))
creator.create('Individual', list, fitness=creator.FitnessMax)

# 2. Register toolbox operations
toolbox = base.Toolbox()
toolbox.register('attr_float', random.uniform, -5, 5)      # gene generator
toolbox.register('individual', tools.initRepeat,
                  creator.Individual, toolbox.attr_float, n=3)  # 3 genes
toolbox.register('population', tools.initRepeat, list, toolbox.individual)

# 3. Register genetic operators
toolbox.register('evaluate', your_fitness_function)
toolbox.register('mate', tools.cxBlend, alpha=0.5)         # crossover
toolbox.register('mutate', tools.mutGaussian, mu=0, sigma=0.2, indpb=0.2)
toolbox.register('select', tools.selTournament, tournsize=3)

# 4. Run evolution
pop = toolbox.population(n=100)
result, log = algorithms.eaSimple(pop, toolbox,
                                   cxpb=0.7,   # crossover probability
                                   mutpb=0.2,  # mutation probability
                                   ngen=50,    # generations
                                   verbose=True)
```

#### Understanding the `weights` Parameter

The `weights` tuple in `creator.create('FitnessMax', ..., weights=(1.0,))` controls direction and objectives:
- `weights=(1.0,)` — maximize one objective
- `weights=(-1.0,)` — minimize one objective (treat as maximizing the negative)
- `weights=(1.0, -1.0)` — multi-objective: maximize first, minimize second

For our regression task, since we want to minimize MSE, we will use `weights=(-1.0,)` and return the MSE directly — DEAP will maximize the negative MSE, which is equivalent to minimizing MSE.

---

### Part 4: GA for Regression — Evolving Model Weights (15 min)

Here's a concrete, practical task: use a Genetic Algorithm to find the weights of a simple linear regression model — **without computing a single gradient**.

> **The Setup:** We have a noisy dataset generated from `y = 3x + 1.5 + noise`. We want to find the slope (w) and intercept (b) that minimize the Mean Squared Error. Normally you'd use gradient descent or least squares. We'll use a GA instead — to understand the mechanics of evolutionary search.

#### Why Regression with a GA?

This is deliberately a simple problem where you can verify correctness (true answer: w≈3, b≈1.5). That makes it an ideal teaching vehicle — you can clearly see if the GA is converging to the right region, how fast it gets there, and what happens when you change population size or mutation rate.

#### Full Example Script

See the accompanying file: **`session30_example.py`**

The example script covers the complete GA pipeline for regression including:
- Dataset generation with configurable noise
- DEAP toolbox setup with `FitnessMin` and `Individual`
- Custom `evaluate()` function returning negative MSE
- Tournament selection, blend crossover, Gaussian mutation
- Training loop with generation-by-generation statistics
- Visualization: fitness curve, best individual's regression line, parameter evolution
- Comparison against `sklearn` `LinearRegression` baseline

#### Key Parameters to Experiment With

| Parameter | Suggested Range | Effect |
|-----------|----------------|--------|
| `POP_SIZE` | 50 – 500 | Larger populations explore more but are slower per generation |
| `N_GEN` | 20 – 200 | More generations = more evolution time |
| `CXPB` | 0.5 – 0.9 | Crossover probability; too low = no recombination |
| `MUTPB` | 0.1 – 0.4 | Mutation probability; too high = random search |
| `sigma` (mutGaussian) | 0.01 – 1.0 | Step size; too large = random walk, too small = slow refinement |
| `tournsize` (selTournament) | 2 – 7 | Higher = more selection pressure toward best individuals |

#### What You Should Observe

- **Generation 0:** Random scatter of w and b values across the search space
- **Generations 1–10:** Rapid initial convergence as clearly unfit individuals are eliminated
- **Generations 10–50:** Slower refinement as the population converges near the optimum
- **Final answer:** w close to 3.0, b close to 1.5 — matching the ground truth

> **Debugging Checklist:**
> - GA not converging? → Increase `POP_SIZE` or `N_GEN`
> - All individuals identical too early? → Mutation rate is too low (premature convergence)
> - Loss bouncing randomly? → Mutation `sigma` is too large
> - Return value error? → DEAP requires fitness to return a **tuple**: `return (mse,)` not `return mse`

---

### Part 5: Reflection & Bridge to Reinforcement Learning (10 min)

You've just trained a model without computing a single gradient. This is a fundamentally different relationship with optimization — you don't need to know how the solution works internally, only how to **score** it.

#### What the GA Actually Learned

- The population collectively **explored** the (w, b) space
- Individuals with lower MSE were selected more often as parents
- Crossover **recombined** promising weight combinations
- Mutation **prevented** the population from collapsing to a single point
- After enough generations, the population converged near the true (w=3, b=1.5)

#### Limitations You Should Notice

- It took far more function evaluations than gradient descent for this simple problem
- Solution quality depends heavily on hyperparameters (population size, mutation rate)
- Scaling to thousands of parameters (like a neural network) is computationally expensive
- Results are stochastic — run it twice and you get slightly different outcomes

#### When GAs Win

- **Combinatorial problems:** Knapsack (Session 31!), Travelling Salesman, job scheduling
- **Neural architecture search:** Evolve the structure of a network, not just weights
- **Hyperparameter optimization:** Treat learning rate, batch size, etc. as genes
- **Game strategy:** Evolve a controller or policy for a game or robot

#### Bridge to Reinforcement Learning

RL takes the idea of "scoring a solution" even further. Instead of evolving a population, RL trains a single agent that takes actions in an environment and learns from delayed rewards.

**Key difference:** GAs evolve a population across generations — RL trains one agent across episodes.

Next block (Sessions 25–28) will cover Q-learning, policy gradients, and OpenAI Gym. Today's GA intuition — defining a reward/fitness, exploring the space, refining toward better solutions — directly maps to RL thinking.

---

### Solo Exercise

See the accompanying file: **`session30_exercise.py`**

Your solo exercise builds on the regression GA with progressively harder challenges:

1. **Polynomial Regression with a GA** — extend from linear (2 genes) to polynomial (3–5 genes)
2. **Tune and compare** — experiment with population sizes and mutation rates, log the results
3. **Multi-start analysis** — run the GA 5 times, compare convergence speed and final fitness
4. **Bonus: Noisy Fitness** — add noise to the fitness evaluation, observe the effect on convergence
5. **Reflection questions** — answer questions about your observations in comments

**Submission Checklist:**
- Working GA for polynomial regression with at least 3 coefficients
- Plot showing fitness over generations for at least 2 different hyperparameter configurations
- Multi-start comparison showing variance across runs
- Written answers to the 3 reflection questions in your script's comments

---

### Key Comparisons

| Aspect | Backprop (Sessions 1–24) | Genetic Algorithm (Session 30) | RL (Block 8 Preview) |
|--------|--------------------------|-------------------------------|----------------------|
| Optimization target | Neural network weights | Any encodable solution | Policy / value function |
| Requires gradient? | Yes | No | Varies (policy gradient: yes) |
| Population? | No (single model) | Yes (N individuals) | No (single agent) |
| Memory of past? | Via weights | Via selection pressure | Via replay buffer |
| Best for | Supervised learning | Combinatorics, NAS | Sequential decisions |

---

### Why This Matters

Evolutionary algorithms power:
- **Neural architecture search (NAS)** — Google, DeepMind, and OpenAI have all used evolutionary methods to discover novel architectures
- **Prompt optimization** — recent work uses GAs to evolve prompts for language models without gradient access
- **Drug discovery** — evolving molecular structures toward desired properties
- **Robotics** — evolving morphology and controllers simultaneously
- **Trading strategies** — evolving rule-based systems against historical data

The connection between evolutionary algorithms and RL is also deep: both deal with reward/fitness signals, delayed feedback, and the exploration-exploitation tradeoff. Understanding GAs makes RL concepts click much faster.

---

### Reflection Questions

**As You Experiment:**
- How does doubling the population size affect convergence speed vs. computation time?
- What does "premature convergence" look like in the fitness plot?
- Can you find a mutation rate that's clearly too high? What does the fitness curve look like?

**Connecting to Previous Sessions:**
- How is the bottleneck in an autoencoder (Session 29) similar to a chromosome? Both compress information into a small representation.
- In your autoencoder, could you use a GA to optimize the latent dimension size?
- What would the "chromosome" look like for the Knapsack problem? *(Hint: binary string)*

**Looking Ahead:**
- If the fitness function took 10 seconds to evaluate, how would that change your strategy?
- What would the "chromosome" look like for training a neural network? *(Hint: flattened weights)*
- How does tournament selection relate to the concept of selection pressure in natural evolution?

---

### Remember

**Autoencoders are unique because:**
- Self-supervised: No labels needed!
- Learn compression automatically
- Bridge between supervised and generative AI

**Genetic Algorithms are unique because:**
- No derivatives needed — only a fitness function
- Naturally explore in parallel across a population
- Robust to noisy, discontinuous, and multi-modal fitness landscapes
- Transfer well to completely different problem domains (weights, routes, schedules, architectures)

**The best learning happens when you:**
- Experiment aggressively with population size and mutation rate
- Visualize the population's spread across parameter space over generations
- Try to "break" the GA (too much mutation, too little) and understand why it fails
- Compare results with and without elitism (keeping the best individual each generation)

Let's evolve some solutions! 🧬🚀