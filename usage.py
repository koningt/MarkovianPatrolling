"""Minimal example of how to use patroloptim.

Optimizes the three patrol strategies from the thesis (NH, OHA and MMV) on one
street network and compares them against a few attack strategies.
"""

import logging
from functools import partial

import networkx as nx
import torch
import torch.nn.functional as F

from patroloptim import PatrolGame

logging.basicConfig(level=logging.INFO, format="%(message)s")

# Load a street network (saved with osmnx) as a simple undirected graph
G = nx.Graph(nx.read_graphml("example_graphs/tobermory.graphml").to_undirected())

# Patrol of 50 time steps, attack of 5 time steps
game = PatrolGame(G, d_p=50, d_a=5)
n_windows = game.d_p - game.d_a + 1

# Homogeneous attack: every (start time, vertex) pair is equally likely
attack_hom = torch.full((n_windows, game.n), 1 / (n_windows * game.n))

################################################################################
# Optimize the patrol strategies
################################################################################
strategies = {}

# 1 = Nash heuristic: patroller and attacker optimize at the same time
strategies["NH"] = game.optimize_nash_heuristic(iterations=2000, log_every=500)

# 2 = Optimized for a homogeneous attacker
strategies["OHA"] = game.optimize_defender(
    partial(game.interception_probability, Y=attack_hom),
    attack_hom,
    iterations=500,
    log_every=100,
)

# 3 = Maximize the minimum visit probability
strategies["MMV"] = game.optimize_defender(
    game.min_visit_probability,
    attack_hom,
    iterations=2000,
    lr_defender=0.01,
    log_every=500,
)

################################################################################
# Compare the strategies against different attackers
################################################################################
# A random attack: draw logits from N(0, 1) and normalize over all entries
torch.manual_seed(17072024)
attack_random = F.softmax(torch.randn(n_windows * game.n), dim=0).view(
    n_windows, game.n
)

attacks = {
    "Nash attack": strategies["NH"].Y,
    "Homogeneous attack": attack_hom,
    "Random attack": attack_random,
}

print(f"\n{'':<5}{'Min visit':>12}" + "".join(f"{name:>20}" for name in attacks))
for name, result in strategies.items():
    min_visit = game.min_visit_probability(result.kappa, result.Q).item()
    probabilities = [
        game.interception_probability(result.kappa, result.Q, Y).item()
        for Y in attacks.values()
    ]
    print(
        f"{name:<5}{min_visit:>12.4f}" + "".join(f"{p:>20.4f}" for p in probabilities)
    )

# The attacker's best response to a patrol strategy, e.g. MMV
best_attack = game.optimize_attacker(
    strategies["MMV"].kappa, strategies["MMV"].Q, iterations=1000, log_every=None
)
print(
    f"\nBest attack against MMV: interception probability {best_attack.loss_values[-1]:.4f}"
)
