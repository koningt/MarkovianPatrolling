from collections.abc import Callable

import networkx as nx
import torch
import torch.nn.functional as F
from torch import optim

DEFAULT_DEVICE = torch.device("cpu")
LOSS_FUNCTION_TYPE = Callable[
    [
        int,
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    torch.Tensor,
]


def compute_matrix_powers(matrix: torch.Tensor, max_power: int) -> list[torch.Tensor]:
    """_summary_

    Args:
        matrix (torch.Tensor): _description_
        max_power (int): _description_

    Raises:
        RuntimeError: _description_
        RuntimeError: _description_
        RuntimeError: _description_

    Returns:
        list[torch.Tensor]: _description_
    """
    if max_power < 0:
        raise RuntimeError("powers needs to be >= 1")

    matrix_shape = matrix.shape
    if len(matrix_shape) != 2:
        raise RuntimeError("input matrix must have dimension 2")

    if matrix_shape[0] != matrix_shape[1]:
        raise RuntimeError("input matrix must be square")

    matrix_powers = [torch.eye(matrix_shape[0], device=matrix.device), matrix]
    for _ in range(1, max_power):
        matrix_powers.append(matrix_powers[-1] @ matrix)

    return matrix_powers


def construct_window_probabilities(
    d_p: int,
    d_a: int,
    kappa: torch.Tensor,
    Q: torch.Tensor,
) -> torch.Tensor:
    max_power = max(d_p - d_a, d_a)
    Q_powers = compute_matrix_powers(Q, max_power)
    Q_sigma = torch.hstack(Q_powers[:d_a])

    # Adjust Z based on powers
    Z = torch.eye(Q.shape[0] * d_a, device=Q.device)
    for i in range(1, d_a):
        Qi_D = (torch.diagonal(Q_powers[i])).repeat(d_a - i)
        Z = torch.diagonal_scatter(Z, Qi_D, Q.shape[0] * i)

    # Solve for A and compute P
    P_sigma = torch.linalg.solve_triangular(
        Z, Q_sigma, upper=True, left=False, unitriangular=True
    )
    P_da = P_sigma.view(Q.shape[0], d_a, Q.shape[0]).sum(1)
    Q_t = torch.stack([Q_powers[i] for i in range(d_p - d_a + 1)])

    # return torch.matmul(torch.matmul(kappa.unsqueeze(0), Q_t), P_da)
    return kappa.unsqueeze(0) @ Q_t @ P_da


def interception_probability(
    d_p: int,
    d_a: int,
    Q: torch.Tensor,
    kappa: torch.Tensor,
    Y: torch.Tensor,
) -> torch.Tensor:
    """
    Calculates the interception probability for a patrolling game with:
    - Markov transition matrix:     Q
    - Starting position:            kappa
    - Attacker's strategy:          Y
    - Number of time steps:         d_p
    - Attack duration:              d_a
    - Number of nodes:              n

    All operations work with the PyTorch autograd framework, so the output is
    differentiable with respect to the input tensors.
    """
    window_probabilities = construct_window_probabilities(d_p, d_a, kappa, Q)

    # return torch.matmul(window_probabilities, Y[: d_p - d_a + 1].unsqueeze(-1)).sum()
    return (window_probabilities @ Y[: d_p - d_a + 1].unsqueeze(-1)).sum()


def min_visit_probability(
    d_p: int,
    d_a: int,
    Q: torch.Tensor,
    kappa: torch.Tensor,
) -> torch.Tensor:
    """
    Calculates the lowest visit probability over all vertices for all
    d_a sized intervals.
    - Markov transition matrix:     Q
    - Starting position:            kappa
    - Attacker's strategy:          Y
    - Number of time steps:         d_p
    - Attack duration:              d_a
    - Number of nodes:              n

    All operations work with the PyTorch autograd framework, so the output is
    differentiable with respect to the input tensors.

    The attack duration is the total number of time steps it takes. So, if
    d_a=1, the patroller takes 0 steps during the attack (can only
    intercept at the starting position).
    """
    window_probabilities = construct_window_probabilities(d_p, d_a, kappa, Q)

    return window_probabilities.min()


def get_hook(tensor):
    def hook(grad):
        return grad * tensor  # Only keep gradients where A is non-zero

    return hook


def optimize_gameBOTH(
    G: nx.Graph,
    d_p: int,
    d_a: int,
    iterations: int = 10000,
    device: torch.device = DEFAULT_DEVICE,
):
    n = G.number_of_nodes()
    A = torch.tensor(
        nx.adjacency_matrix(G).todense(), dtype=torch.float32, device=device
    )
    A.fill_diagonal_(1.0)
    A.requires_grad = True

    edge_mask = A != 0

    # Initialize variables
    kappa = torch.tensor(
        [1.0 for _ in range(n)],
        requires_grad=True,
        dtype=torch.float32,
        device=device,
    )

    Q_logits = torch.tensor(
        [[1.0 for _ in range(n)] for _ in range(n)],
        dtype=torch.float32,
        device=device,
    )
    Q_logits[~edge_mask] = -float("inf")
    Q_logits.requires_grad = True
    Q_logits.register_hook(get_hook(edge_mask))

    Y = torch.tensor(
        [[1.0 for _ in range(n)] for _ in range(d_p - d_a + 1)],
        requires_grad=True,
        dtype=torch.float32,
        device=device,
    )

    # I_n = torch.eye(n, dtype=torch.float32, device=device)
    # I_sigma = I_n.repeat(d_a, 1)
    # Z = torch.eye(n * d_a, device=device)

    # Define optimizer
    optimizer = optim.NAdam([kappa, Q_logits, Y], lr=0.0003)

    # Perform gradient descent
    for i in range(iterations):
        kappa = F.softmax(kappa, dim=0)
        Q = F.softmax(Q_logits, dim=1)

        attack_flattened = Y.view(-1)
        attack_softmax = F.softmax(attack_flattened, dim=0)
        attack_prob = attack_softmax.view(Y.size())

        # Compute function f()
        output = interception_probability(
            d_p,
            d_a,
            Q,
            kappa,
            attack_prob,
        )

        # Backpropagation
        output.backward()

        # Manually negate gradients for defender (for ascent)
        with torch.no_grad():
            for param in [kappa, Q_logits]:
                param.grad = -param.grad  # ty: ignore[unsupported-operator]

        optimizer.step()

        # Print progress
        if i % 100 == 0:
            print(f"Iteration {i}: f={output.item()}")

        optimizer.zero_grad()

    return (
        F.softmax(kappa, dim=0).detach(),
        F.softmax(Q_logits, dim=1).detach(),
        F.softmax(Y.view(-1), dim=0).view(Y.size()).detach(),
    )


def optimize_gameDEFEND(
    G: nx.Graph,
    d_p: int,
    d_a: int,
    Y: torch.Tensor,
    loss_func: LOSS_FUNCTION_TYPE,
    iterations: int = 10000,
    device: torch.device = DEFAULT_DEVICE,
    lr: float = 0.05,
):
    n: int = G.number_of_nodes()
    A = torch.tensor(
        nx.adjacency_matrix(G).todense(), dtype=torch.float32, device=device
    )
    A.fill_diagonal_(1.0)
    A.requires_grad = True

    edge_mask = A != 0

    # Initialize variables
    kappa = torch.tensor(
        [1.0 for _ in range(n)],
        requires_grad=True,
        dtype=torch.float32,
        device=device,
    )

    Q_logits = torch.tensor(
        [[1.0 for _ in range(n)] for _ in range(n)],
        dtype=torch.float32,
        device=device,
    )
    Q_logits[~edge_mask] = -float("inf")
    Q_logits.requires_grad = True
    Q_logits.register_hook(get_hook(edge_mask))

    # I_n = torch.eye(n, dtype=torch.float32, device=device)
    # I_sigma = I_n.repeat(d_a, 1)
    # Z = torch.eye(n * d_a, device=device)

    # Define optimizer for defender
    optimizer_defender = optim.NAdam([kappa, Q_logits], lr=lr)

    for i in range(iterations):  # Adjust number of iterations as needed
        kappa = F.softmax(kappa, dim=0)
        Q = F.softmax(Q_logits, dim=1)

        # Use provided 'attack' tensor, assuming it's already in the correct
        # shape and softmax applied
        # attack_prob = Y

        output = -loss_func(
            d_p,
            d_a,
            Q,
            kappa,
            Y,
            # I_n,
            # I_sigma,
        )

        # Backpropagation
        output.backward()

        # Step optimizer
        optimizer_defender.step()

        # Print progress
        if i % 100 == 0:
            print(f"Iteration {i}: f={-output.item()}")

        optimizer_defender.zero_grad()

    return F.softmax(kappa, dim=0).detach(), F.softmax(Q_logits, dim=1).detach()


def optimize_gameATTACK(
    G: nx.Graph,
    d_p: int,
    d_a: int,
    kappa: torch.Tensor,
    Q_logits: torch.Tensor,
    iterations: int = 10000,
    device: torch.device = DEFAULT_DEVICE,
):
    n = G.number_of_nodes()

    # Initialize 'attack' variable
    Y = torch.tensor(
        [[1.0 for _ in range(n)] for _ in range(d_p - d_a + 1)],
        requires_grad=True,
        dtype=torch.float32,
        device=device,
    )
    attack_flattened = Y.view(-1)
    attack_softmax = F.softmax(attack_flattened, dim=0)
    Y = attack_softmax.view(Y.size())

    # I_n = torch.eye(n, dtype=torch.float32, device=device)
    # I_sigma = I_n.repeat(d_a, 1)
    # Z = torch.eye(n * d_a, device=device)

    # Define optimizer for attacker
    optimizer_attacker = optim.NAdam([Y], lr=0.005)

    for i in range(iterations):  # Adjust number of iterations as needed
        # Compute function f()
        output = interception_probability(d_p, d_a, Q_logits, kappa, Y)

        # Backpropagation
        output.backward()

        # Step optimizer
        optimizer_attacker.step()

        # Print progress
        if i % 100 == 0:
            print(f"Iteration {i}: f={output.item()}")

        optimizer_attacker.zero_grad()

        attack_flattened = Y.view(-1)
        attack_softmax = F.softmax(attack_flattened, dim=0)
        Y = attack_softmax.view(Y.size())

    return Y.detach()
