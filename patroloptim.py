import logging
from collections.abc import Callable, Sequence
from functools import cached_property

import networkx as nx
import torch
import torch.nn.functional as F
from torch import optim

logger = logging.getLogger(__name__)

DEFAULT_DEVICE = torch.device("cpu")

# A defender objective maps a patrol strategy (kappa, Q) to a scalar to maximize.
DefenderObjective = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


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
    if max_power <= 0:
        raise ValueError("powers needs to be >= 1")

    matrix_shape = matrix.shape
    if len(matrix_shape) != 2:
        raise ValueError("input matrix must have dimension 2")

    if matrix_shape[0] != matrix_shape[1]:
        raise ValueError("input matrix must be square")

    matrix_powers = [
        torch.eye(matrix_shape[0], device=matrix.device, dtype=matrix.dtype),
        matrix,
    ]
    for _ in range(1, max_power):
        matrix_powers.append(matrix_powers[-1] @ matrix)

    return matrix_powers


class PatrolGame:
    """_summary_"""

    def __init__(
        self,
        G: nx.Graph,
        d_p: int,
        d_a: int,
        device: torch.device = DEFAULT_DEVICE,
        dtype: torch.dtype = torch.float32,
    ):
        if d_p < d_a or d_a <= 0:
            raise ValueError("1 <= d_a <= d_p must hold")

        self.G = G
        self.d_p = d_p
        self.d_a = d_a
        self.device = device
        self.dtype = dtype

    @cached_property
    def adjacency_matrix(self) -> torch.Tensor:
        """Returns the adjacency matrix of the graph G as a PyTorch tensor.
        The identity matrix is added to allow for self loops (i.e. the patroller remaining
        in place for two time steps in a row).

        Returns:
            _type_: _description_
        """
        A = torch.tensor(
            nx.adjacency_matrix(self.G).todense(),
            dtype=self.dtype,
            device=self.device,
        )
        A.fill_diagonal_(1.0)
        return A

    @cached_property
    def n(self) -> int:
        """_summary_

        Returns:
            int: _description_
        """
        return self.G.number_of_nodes()

    @cached_property
    def edge_mask(self) -> torch.Tensor:
        """_summary_

        Returns:
            torch.Tensor: _description_
        """
        return self.adjacency_matrix != 0

    def _joint_softmax(self, mat: torch.Tensor) -> torch.Tensor:
        """_summary_

        Args:
            mat (torch.Tensor): _description_

        Returns:
            torch.Tensor: _description_
        """
        return F.softmax(mat.view(-1)).view(mat.shape)

    def construct_window_probabilities(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        """_summary_

        Args:
            kappa (torch.Tensor): _description_
            Q (torch.Tensor): _description_

        Returns:
            torch.Tensor: _description_
        """
        max_power = max(self.d_p - self.d_a, self.d_a)
        Q_powers = compute_matrix_powers(Q, max_power)
        Q_sigma = torch.hstack(Q_powers[: self.d_a])

        # Adjust Z based on powers
        Z = torch.eye(Q.shape[0] * self.d_a, device=self.device, dtype=self.dtype)
        for i in range(1, self.d_a):
            Qi_D = (torch.diagonal(Q_powers[i])).repeat(self.d_a - i)
            Z = torch.diagonal_scatter(Z, Qi_D, Q.shape[0] * i)

        # Solve for A and compute P
        P_sigma = torch.linalg.solve_triangular(
            Z, Q_sigma, upper=True, left=False, unitriangular=True
        )
        P_da = P_sigma.view(Q.shape[0], self.d_a, Q.shape[0]).sum(1)
        Q_t = torch.stack([Q_powers[i] for i in range(self.d_p - self.d_a + 1)])

        # return kappa.unsqueeze(0) @ Q_t @ P_da
        return (kappa.unsqueeze(0) @ Q_t @ P_da).squeeze(1)

    def interception_probability(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
        Y: torch.Tensor,
    ) -> torch.Tensor:
        """_summary_

        Args:
            Q (torch.Tensor): _description_
            kappa (torch.Tensor): _description_
            Y (torch.Tensor): _description_

        Returns:
            torch.Tensor: _description_
        """
        # """
        # Calculates the interception probability for a patrolling game with:
        # - Markov transition matrix:     Q
        # - Starting position:            kappa
        # - Attacker's strategy:          Y
        # - Number of time steps:         d_p
        # - Attack duration:              d_a
        # - Number of nodes:              n

        # All operations work with the PyTorch autograd framework, so the output is
        # differentiable with respect to the input tensors.
        # """

        # Todo: ensure Y has the correct shape rather than silently truncating

        window_probabilities = self.construct_window_probabilities(kappa, Q)

        # return (window_probabilities @ Y[: self.d_p - self.d_a + 1].unsqueeze(-1)).sum()
        return (window_probabilities * Y[: self.d_p - self.d_a + 1]).sum()

    def min_visit_probability(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        """_summary_

        Args:
            Q (torch.Tensor): _description_
            kappa (torch.Tensor): _description_
            lr_defender (float, optional): _description_. Defaults to 0.0003.
            lr_attacker (float, optional): _description_. Defaults to 0.0003.

        Returns:
            torch.Tensor: _description_
        """
        # """
        # Calculates the lowest visit probability over all vertices for all
        # d_a sized intervals.
        # - Markov transition matrix:     Q
        # - Starting position:            kappa
        # - Attacker's strategy:          Y
        # - Number of time steps:         d_p
        # - Attack duration:              d_a
        # - Number of nodes:              n

        # All operations work with the PyTorch autograd framework, so the output is
        # differentiable with respect to the input tensors.

        # The attack duration is the total number of time steps it takes. So, if
        # d_a=1, the patroller takes 0 steps during the attack (can only
        # intercept at the starting position).
        # """
        window_probabilities = self.construct_window_probabilities(kappa, Q)

        return window_probabilities.min()

    def initialize_defender(self) -> tuple[torch.Tensor, torch.Tensor]:
        """_summary_

        Returns:
            tuple[torch.Tensor, torch.Tensor]: _description_
        """
        kappa_logits = torch.ones(
            (self.n),
            requires_grad=True,
            dtype=self.dtype,
            device=self.device,
        )
        Q_logits = torch.ones(
            (self.n, self.n), dtype=self.dtype, device=self.device, requires_grad=True
        )
        # Q_logits[~self.edge_mask] = -float("inf")
        # Q_logits.requires_grad = True
        # Q_logits.register_hook(get_hook(self.edge_mask))

        return kappa_logits, Q_logits

    def initialize_attacker(self) -> torch.Tensor:
        """_summary_

        Returns:
            torch.Tensor: _description_
        """
        return torch.ones(
            (self.d_p - self.d_a + 1, self.n),
            requires_grad=True,
            dtype=self.dtype,
            device=self.device,
        )

    def _defender_strategy(
        self, kappa_logits: torch.Tensor, Q_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map unconstrained logits to a valid patrol strategy (kappa, Q).

        Non-edges are masked out-of-place, so the parameters stay finite and
        receive zero gradient on non-edges.
        """
        kappa = F.softmax(kappa_logits, dim=0)
        Q = F.softmax(Q_logits.masked_fill(~self.edge_mask, -torch.inf), dim=1)
        return kappa, Q

    def _run(
        self,
        optimizers: Sequence[optim.Optimizer],
        objective_fn: Callable[[], torch.Tensor],
        iterations: int,
        log_every: int | None,
    ) -> None:
        for step in range(iterations):
            for optimizer in optimizers:
                optimizer.zero_grad()

            value = objective_fn()
            value.backward()

            for optimizer in optimizers:
                optimizer.step()

            if log_every and step % log_every == 0:
                logger.info("Iteration %d: objective=%.6g", step, value.item())

    def optimize_nash_heuristic(
        self,
        iterations: int = 10000,
        lr_attacker: float = 0.0003,
        lr_defender: float = 0.0003,
        log_every: int | None = 100,
    ):
        kappa_logits, Q_logits = self.initialize_defender()
        Y_logits = self.initialize_attacker()

        optimizers = [
            optim.NAdam([kappa_logits, Q_logits], lr=lr_defender, maximize=True),
            optim.NAdam([Y_logits], lr=lr_attacker),
        ]

        def objective() -> torch.Tensor:
            kappa, Q = self._defender_strategy(kappa_logits, Q_logits)
            return self.interception_probability(
                kappa, Q, self._joint_softmax(Y_logits)
            )

        self._run(optimizers, objective, iterations, log_every)

        with torch.no_grad():
            kappa, Q = self._defender_strategy(kappa_logits, Q_logits)
            return kappa, Q, self._joint_softmax(Y_logits)

    def optimize_defender(
        self,
        objective: DefenderObjective,
        iterations: int = 10000,
        lr_defender: float = 0.05,
        log_every: int | None = 100,
    ):
        kappa_logits, Q_logits = self.initialize_defender()
        optimizer_defender = optim.NAdam(
            [kappa_logits, Q_logits], lr=lr_defender, maximize=True
        )

        self._run(
            [optimizer_defender],
            lambda: objective(*self._defender_strategy(kappa_logits, Q_logits)),
            iterations,
            log_every,
        )

        with torch.no_grad():
            return self._defender_strategy(kappa_logits, Q_logits)

    def optimize_attacker(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
        iterations: int = 10000,
        lr_attacker: float = 0.005,
        log_every: int | None = 100,
    ):
        kappa, Q = kappa.detach(), Q.detach()  # the patrol is fixed here
        Y_logits = self.initialize_attacker()
        optimizer_attacker = optim.NAdam([Y_logits], lr=lr_attacker)

        self._run(
            [optimizer_attacker],
            lambda: self.interception_probability(
                kappa, Q, self._joint_softmax(Y_logits)
            ),
            iterations,
            log_every,
        )

        with torch.no_grad():
            return self._joint_softmax(Y_logits)
