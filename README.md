# At a crossroads

<!-- [![tests](assets/tests_badge.svg)](../../actions) -->

Supporting code for the BSc thesis
[*At a crossroads: optimizing Markovian patrol strategies for perimeter defense*](https://resolver.tudelft.nl/uuid:84b31581-36d8-4665-9310-28e633c47c3e).

A patroller moves through a graph, such as a street network, following a Markov chain. An attacker picks a vertex and a moment to attack, and needs a few time steps to finish. The patroller intercepts the attack if it visits that vertex in time. This code computes the interception probability exactly, and differentiably, with PyTorch. It then uses gradient descent to optimize the patrol, the attack, or both.

## Installation

Requires Python 3.10 or newer and [UV](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/koningt/MarkovianPatrolling.git
cd MarkovianPatrolling
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Quick start

```python
from patroloptim import PatrolGame
from plot_strategy import load_street_network, plot_strategy

streets, G = load_street_network("example_graphs/tobermory.graphml")
game = PatrolGame(G, d_p=50, d_a=5)  # patrol of 50 time steps, attack of 5

result = game.optimize_nash_heuristic(iterations=20_000)
print(game.interception_probability(result.kappa, result.Q, result.Y))

plot_strategy(streets, game, result, path="tobermory.png")
```

See `usage.py` for the other strategies.

## Documentation

`patroloptim.py` contains the `PatrolGame` class, which holds the graph, the patrol duration `d_p` and the attack duration `d_a`.

| Method | Computes | Thesis |
|---|---|---|
| `interception_probability(kappa, Q, Y)` | Probability that the attack is intercepted | Eq. 3.21 |
| `min_visit_probability(kappa, Q)` | Lowest visit probability over all vertices and attack windows | Eq. 4.3 |
| `optimize_nash_heuristic()` | Patrol and attack, optimized against each other (NH) | Eq. 4.1 |
| `optimize_defender(objective, Y)` | Best patrol for an objective, such as OHA or MMV | Eqs. 4.2, 4.3 |
| `optimize_attacker(kappa, Q)` | Best attack against a fixed patrol | |

The optimizers return a `StrategyResult` with `kappa`, `Q`, `Y` and the objective value at every iteration (`loss_values`).

| Code | Thesis | Shape |
|---|---|---|
| `kappa` | starting distribution ϰ | `(n,)` |
| `Q` | transition matrix **Q** | `(n, n)` |
| `Y` | attack distribution **Y** (transposed) | `(d_p - d_a + 1, n)` |
| `d_p`, `d_a` | patrol and attack duration | |

`plot_strategy.py` draws a strategy on the street map. To download another street network, use OSMnx:

```python
import osmnx as ox
ox.save_graphml(ox.graph_from_place("Tobermory, Scotland", network_type="drive"), "tobermory.graphml")
```

## Example results

Strategies with $d_p = 50$ and $d_a = 5$, after $N$ iterations. From left to right, each map shows:
- how likely the patrol is to visit each vertex during an attack window;
- how likely each vertex is to be attacked;
- how likely an attack on that vertex is to be intercepted.

### Tobermory

![Tobermory street map with the patrol visit, attack and interception probability per vertex](https://markovpatrolimg.numericalengineer.com/tobermory.webp)

### Hell's Kitchen

![Hell's Kitchen street map with the patrol visit, attack and interception probability per vertex](https://markovpatrolimg.numericalengineer.com/hells_kitchen.webp)

## Repository layout

```
MarkovianPatrolling/
├─ README.md
├─ pyproject.toml
├─ patroloptim.py         # the game and the optimizers
├─ usage.py               # example of all strategies
├─ tests/
│  └─ test_patroloptim.py
└─ example_graphs/
   ├─ hells_kitchen.graphml
   └─ tobermory.graphml
```

## Tests

```bash
uv pip install pytest
python -m pytest tests
```

## Citation

```bibtex
@thesis{koning2024,
  author = {Tyren Koning},
  title  = {At a crossroads: optimizing Markovian patrol strategies for perimeter defense},
  school = {Delft University of Technology},
  type   = {BSc thesis},
  year   = {2024},
  url    = {https://resolver.tudelft.nl/uuid:84b31581-36d8-4665-9310-28e633c47c3e}
}
```