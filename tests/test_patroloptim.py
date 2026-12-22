"""Unit and smoke tests for patroloptim.

Run from the repository root with ``pytest``. The core check compares the
matrix method of Chapter 3 against a brute-force enumeration of all patrols
(Algorithm 1 in the thesis) on small graphs.
"""

import itertools
from functools import partial

import networkx as nx
import pytest
import torch
import torch.nn.functional as F

from patroloptim import PatrolGame, StrategyResult, compute_matrix_powers

DTYPE = torch.float64

GRAPHS = {
    "path": nx.path_graph(4),
    "star": nx.Graph([(0, 1), (1, 2), (1, 3)]),  # graph of Figure 5.1
    "cycle": nx.cycle_graph(5),
}

# (d_p, d_a) pairs covering d_a = 1, 1 < d_a < d_p and d_a = d_p.
DURATIONS = [(4, 1), (4, 2), (5, 3), (4, 4)]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def random_strategies(
    game: PatrolGame, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random valid (kappa, Q, Y) for ``game``, with Q zero on non-edges."""
    gen = torch.Generator().manual_seed(seed)
    n, n_windows = game.n, game.d_p - game.d_a + 1
    kappa = F.softmax(torch.randn(n, generator=gen, dtype=DTYPE), dim=0)
    Q_logits = torch.randn(n, n, generator=gen, dtype=DTYPE)
    Q = F.softmax(Q_logits.masked_fill(~game.edge_mask, -torch.inf), dim=1)
    Y = F.softmax(torch.randn(n_windows * n, generator=gen, dtype=DTYPE), dim=0).view(
        n_windows, n
    )
    return kappa, Q, Y


def brute_force_window_probabilities(
    game: PatrolGame, kappa: torch.Tensor, Q: torch.Tensor
) -> torch.Tensor:
    """Window visit probabilities by enumerating every patrol of length d_p."""
    n, n_windows = game.n, game.d_p - game.d_a + 1
    result = torch.zeros(n_windows, n, dtype=DTYPE)
    for walk in itertools.product(range(n), repeat=game.d_p):
        prob = kappa[walk[0]].item()
        for a, b in itertools.pairwise(walk):
            prob *= Q[a, b].item()
        if prob == 0.0:
            continue
        for t in range(n_windows):
            for v in set(walk[t : t + game.d_a]):
                result[t, v] += prob
    return result


def make_game(graph_name: str, d_p: int, d_a: int) -> PatrolGame:
    return PatrolGame(GRAPHS[graph_name], d_p=d_p, d_a=d_a, dtype=DTYPE)


# --------------------------------------------------------------------------- #
# compute_matrix_powers
# --------------------------------------------------------------------------- #
def test_matrix_powers_values_and_length():
    M = torch.tensor([[0.5, 0.5], [0.2, 0.8]], dtype=DTYPE)
    powers = compute_matrix_powers(M, 4)

    assert len(powers) == 5
    for k, P in enumerate(powers):
        torch.testing.assert_close(P, torch.linalg.matrix_power(M, k))
        assert P.dtype == M.dtype


@pytest.mark.parametrize(
    ("matrix", "max_power"),
    [
        (torch.eye(3), 0),  # power too small
        (torch.ones(3), 2),  # not two-dimensional
        (torch.ones(2, 3), 2),  # not square
    ],
)
def test_matrix_powers_invalid_input(matrix, max_power):
    with pytest.raises(ValueError):
        compute_matrix_powers(matrix, max_power)


# --------------------------------------------------------------------------- #
# PatrolGame construction and graph helpers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("d_p", "d_a"), [(3, 4), (3, 0), (3, -1)])
def test_invalid_durations_raise(d_p, d_a):
    with pytest.raises(ValueError):
        PatrolGame(GRAPHS["path"], d_p=d_p, d_a=d_a)


def test_edge_mask_includes_edges_and_self_loops():
    game = make_game("path", 4, 2)
    expected = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [False, True, True, True],
            [False, False, True, True],
        ]
    )
    assert game.n == 4
    assert torch.equal(game.edge_mask, expected)


# --------------------------------------------------------------------------- #
# Core probabilities (Chapter 3)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("graph_name", GRAPHS)
@pytest.mark.parametrize(("d_p", "d_a"), DURATIONS)
def test_window_probabilities_match_brute_force(graph_name, d_p, d_a):
    game = make_game(graph_name, d_p, d_a)
    kappa, Q, _ = random_strategies(game)

    expected = brute_force_window_probabilities(game, kappa, Q)
    actual = game.construct_window_probabilities(kappa, Q)

    assert actual.shape == (d_p - d_a + 1, game.n)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("graph_name", GRAPHS)
@pytest.mark.parametrize(("d_p", "d_a"), DURATIONS)
def test_interception_probability_matches_brute_force(graph_name, d_p, d_a):
    game = make_game(graph_name, d_p, d_a)
    kappa, Q, Y = random_strategies(game, seed=1)

    expected = (brute_force_window_probabilities(game, kappa, Q) * Y).sum()
    actual = game.interception_probability(kappa, Q, Y)

    assert actual.shape == ()
    torch.testing.assert_close(actual, expected)


def test_attack_duration_one_is_plain_state_distribution():
    """With d_a = 1 the window probabilities are kappa Q^t."""
    game = make_game("cycle", 4, 1)
    kappa, Q, _ = random_strategies(game)

    expected = torch.stack([kappa @ torch.linalg.matrix_power(Q, t) for t in range(4)])
    torch.testing.assert_close(game.construct_window_probabilities(kappa, Q), expected)


def test_attack_duration_two_matches_closed_form():
    """Eq. (3.5): for two time steps the visit probabilities are kappa (I + Q - Q_D)."""
    game = make_game("star", 2, 2)
    kappa, Q, _ = random_strategies(game)

    Q_D = torch.diag(torch.diagonal(Q))
    expected = kappa @ (torch.eye(game.n, dtype=DTYPE) + Q - Q_D)
    torch.testing.assert_close(
        game.construct_window_probabilities(kappa, Q)[0], expected
    )


def test_window_probabilities_are_probabilities():
    game = make_game("cycle", 5, 3)
    kappa, Q, _ = random_strategies(game)
    W = game.construct_window_probabilities(kappa, Q)

    assert (W >= 0).all() and (W <= 1 + 1e-12).all()
    # Every window visits at least one vertex, so each row sums to at least one.
    assert (W.sum(dim=1) >= 1 - 1e-12).all()


@pytest.mark.parametrize("seed", range(5))
def test_min_visit_is_lower_bound_on_interception(seed):
    game = make_game("path", 5, 2)
    kappa, Q, Y = random_strategies(game, seed=seed)

    min_visit = game.min_visit_probability(kappa, Q)

    torch.testing.assert_close(
        min_visit, game.construct_window_probabilities(kappa, Q).min()
    )
    assert min_visit <= game.interception_probability(kappa, Q, Y) + 1e-12


def test_interception_probability_gradients():
    """Analytical gradients agree with finite differences (float64)."""
    game = make_game("star", 4, 2)
    kappa, Q, Y = random_strategies(game)
    inputs = tuple(x.clone().requires_grad_() for x in (kappa, Q, Y))

    assert torch.autograd.gradcheck(game.interception_probability, inputs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_is_preserved(dtype):
    game = PatrolGame(GRAPHS["path"], d_p=4, d_a=2, dtype=dtype)
    kappa, Q, Y = (x.to(dtype) for x in random_strategies(make_game("path", 4, 2)))

    assert game.interception_probability(kappa, Q, Y).dtype == dtype


def test_wrongly_shaped_attack_raises():
    game = make_game("path", 4, 2)
    kappa, Q, _ = random_strategies(game)
    Y_too_long = torch.full((10, game.n), 1 / (10 * game.n), dtype=DTYPE)

    with pytest.raises(ValueError):
        game.interception_probability(kappa, Q, Y_too_long)


# --------------------------------------------------------------------------- #
# Parametrisation helpers
# --------------------------------------------------------------------------- #
def test_joint_softmax_is_one_distribution():
    game = make_game("path", 4, 2)
    out = game._joint_softmax(torch.randn(3, 4, dtype=DTYPE))

    assert out.shape == (3, 4)
    assert (out >= 0).all()
    torch.testing.assert_close(out.sum(), torch.tensor(1.0, dtype=DTYPE))


def test_initial_strategies_are_uniform():
    game = make_game("path", 4, 2)
    kappa, Q = game._defender_strategy(*game.initialize_defender())
    Y = game._joint_softmax(game.initialize_attacker())

    torch.testing.assert_close(kappa, torch.full((4,), 0.25, dtype=DTYPE))
    degrees = game.edge_mask.sum(dim=1, keepdim=True).to(DTYPE)
    torch.testing.assert_close(Q, game.edge_mask.to(DTYPE) / degrees)
    torch.testing.assert_close(Y, torch.full((3, 4), 1 / 12, dtype=DTYPE))


def test_defender_strategy_masks_non_edges_and_their_gradients():
    game = make_game("path", 4, 2)
    kappa_logits = torch.randn(4, dtype=DTYPE, requires_grad=True)
    Q_logits = torch.randn(4, 4, dtype=DTYPE, requires_grad=True)

    kappa, Q = game._defender_strategy(kappa_logits, Q_logits)
    (Q * torch.randn(4, 4, dtype=DTYPE)).sum().backward()

    torch.testing.assert_close(kappa.sum(), torch.tensor(1.0, dtype=DTYPE))
    torch.testing.assert_close(Q.sum(dim=1), torch.ones(4, dtype=DTYPE))
    assert (Q[~game.edge_mask] == 0).all()
    assert (Q_logits.grad[~game.edge_mask] == 0).all()  # ty: ignore[not-subscriptable]
    assert torch.isfinite(Q_logits).all()


# --------------------------------------------------------------------------- #
# Optimizers (smoke tests)
# --------------------------------------------------------------------------- #
ITERATIONS = 50


def assert_valid_patrol(game: PatrolGame, result: StrategyResult) -> None:
    assert result.kappa.shape == (game.n,)
    assert result.Q.shape == (game.n, game.n)
    torch.testing.assert_close(result.kappa.sum(), torch.tensor(1.0, dtype=DTYPE))
    torch.testing.assert_close(result.Q.sum(dim=1), torch.ones(game.n, dtype=DTYPE))
    assert (result.Q[~game.edge_mask] == 0).all()
    assert not result.kappa.requires_grad and not result.Q.requires_grad


def assert_valid_attack(game: PatrolGame, result: StrategyResult) -> None:
    assert result.Y.shape == (game.d_p - game.d_a + 1, game.n)
    torch.testing.assert_close(result.Y.sum(), torch.tensor(1.0, dtype=DTYPE))
    assert not result.Y.requires_grad


def assert_valid_history(result: StrategyResult) -> None:
    assert result.loss_values.shape == (ITERATIONS,)
    assert torch.isfinite(result.loss_values).all()


def test_optimize_nash_heuristic_smoke():
    game = make_game("cycle", 5, 2)
    result = game.optimize_nash_heuristic(
        iterations=ITERATIONS, lr_attacker=0.05, lr_defender=0.05, log_every=None
    )

    assert_valid_patrol(game, result)
    assert_valid_attack(game, result)
    assert_valid_history(result)


@pytest.mark.parametrize("objective_name", ["homogeneous", "min_visit"])
def test_optimize_defender_improves_objective(objective_name):
    game = make_game("path", 5, 2)
    n_windows = game.d_p - game.d_a + 1
    Y = torch.full((n_windows, game.n), 1 / (n_windows * game.n), dtype=DTYPE)
    if objective_name == "homogeneous":
        objective = partial(game.interception_probability, Y=Y)
    else:
        objective = game.min_visit_probability

    result = game.optimize_defender(objective, Y, iterations=ITERATIONS, log_every=None)

    assert_valid_patrol(game, result)
    assert_valid_history(result)
    final = objective(result.kappa, result.Q)
    assert final > result.loss_values[0]


def test_optimize_attacker_lowers_interception():
    game = make_game("path", 5, 2)
    kappa, Q, _ = random_strategies(game)

    result = game.optimize_attacker(
        kappa, Q, iterations=ITERATIONS, lr_attacker=0.05, log_every=None
    )

    assert_valid_attack(game, result)
    assert_valid_history(result)
    final = game.interception_probability(kappa, Q, result.Y)
    assert final < result.loss_values[0]
    # The attacker can never push below the smallest window visit probability.
    assert final >= game.min_visit_probability(kappa, Q) - 1e-12


def test_optimize_attacker_does_not_modify_patrol():
    game = make_game("path", 5, 2)
    kappa, Q, _ = random_strategies(game)
    kappa_in, Q_in = kappa.clone().requires_grad_(), Q.clone().requires_grad_()

    game.optimize_attacker(kappa_in, Q_in, iterations=5, log_every=None)

    assert kappa_in.grad is None and Q_in.grad is None
    torch.testing.assert_close(kappa_in.detach(), kappa)
    torch.testing.assert_close(Q_in.detach(), Q)


def test_optimizer_logging(caplog):
    game = make_game("path", 4, 2)
    n_windows = game.d_p - game.d_a + 1
    Y = torch.full((n_windows, game.n), 1 / (n_windows * game.n), dtype=DTYPE)
    with caplog.at_level("INFO", logger="patroloptim"):
        game.optimize_defender(game.min_visit_probability, Y, iterations=5, log_every=2)

    messages = [r.getMessage() for r in caplog.records]
    assert [m.split(":")[0] for m in messages] == [
        "Iteration 0",
        "Iteration 2",
        "Iteration 4",
    ]


def test_strategy_result_move_device():
    result = StrategyResult(
        kappa=torch.ones(2),
        Q=torch.eye(2),
        Y=torch.ones(1, 2),
        loss_values=torch.zeros(3),
    )
    result.move_device(torch.device("cpu"))

    for tensor in (result.kappa, result.Q, result.Y, result.loss_values):
        assert tensor.device.type == "cpu"
