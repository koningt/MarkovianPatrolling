import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import networkx as nx
import torch
import torch.nn.functional as F
from torch import optim

logger = logging.getLogger(__name__)

DEFAULT_DEVICE = torch.device("cpu")

# A defender objective maps a patrol strategy (kappa, Q) to a scalar to maximize.
DefenderObjective = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class StrategyResult:
    """Result of an optimization run of the patrolling game.

    Attributes:
        kappa (torch.Tensor): Starting distribution of the patrol, shape ``(n,)``.
            Placeholder for :meth:`PatrolGame.optimize_attacker`.
        Q (torch.Tensor): Transition matrix of the patrol, shape ``(n, n)``.
            Placeholder for :meth:`PatrolGame.optimize_attacker`.
        Y (torch.Tensor): Attack distribution, shape ``(d_p - d_a + 1, n)``.
            Entry ``[t, v]`` is the probability that the attack on vertex ``v``
            starts at time ``t``; this is the transpose of Y in the thesis.
            Placeholder for :meth:`PatrolGame.optimize_defender`.
        loss_values (torch.Tensor): Objective value at every iteration, shape
            ``(iterations,)``.
    """

    kappa: torch.Tensor
    Q: torch.Tensor
    Y: torch.Tensor
    loss_values: torch.Tensor

    def move_device(self, device: torch.device) -> None:
        """Move all tensors of the result to another device, in place.

        Args:
            device (torch.device): Device to move the tensors to.
        """
        self.kappa = self.kappa.to(device)
        self.Q = self.Q.to(device)
        self.Y = self.Y.to(device)
        self.loss_values = self.loss_values.to(device)


def compute_matrix_powers(matrix: torch.Tensor, max_power: int) -> list[torch.Tensor]:
    """Compute the matrix powers I, M, M^2, ..., M^max_power.

    Args:
        matrix (torch.Tensor): Square matrix M of shape ``(n, n)``.
        max_power (int): Highest power to compute; must be at least 1.

    Raises:
        ValueError: If ``max_power`` is smaller than 1.
        ValueError: If ``matrix`` is not two-dimensional.
        ValueError: If ``matrix`` is not square.

    Returns:
        list[torch.Tensor]: ``max_power + 1`` matrices, where element ``k`` is
        M^k. The identity has the same dtype and device as ``matrix``.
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
    """Markovian patrolling game on a graph (Chapters 2 to 4 of the thesis).

    The patroller follows a time-homogeneous Markov chain on the vertices of
    ``G``, with starting distribution kappa and transition matrix Q. The
    attacker chooses a vertex and a start time with distribution Y. All
    computations support PyTorch autograd, so every output is differentiable
    with respect to kappa, Q and Y.

    Vertex ``i`` corresponds to the ``i``-th node in ``G.nodes``.

    Args:
        G (nx.Graph): Graph on which the game is played.
        d_p (int): Patrol duration in time steps, including the starting point.
        d_a (int): Attack duration in time steps.
        device (torch.device, optional): Device for all tensors. Defaults to CPU.
        dtype (torch.dtype, optional): Floating point type for all tensors.
            Defaults to ``torch.float32``.

    Raises:
        ValueError: If ``1 <= d_a <= d_p`` does not hold.
    """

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
        """Adjacency matrix of ``G`` with self-loops added, as a tensor.

        The identity matrix is added to allow for self loops (i.e. the patroller
        remaining in place for two time steps in a row), so this is A + I rather
        than the adjacency matrix A from the thesis.

        Returns:
            torch.Tensor: Matrix of shape ``(n, n)`` with ones on the diagonal.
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
        """Number of vertices n = |V| of ``G``.

        Returns:
            int: Number of vertices.
        """
        return self.G.number_of_nodes()

    @cached_property
    def edge_mask(self) -> torch.Tensor:
        """Moves the patroller is allowed to make.

        Returns:
            torch.Tensor: Boolean tensor of shape ``(n, n)``. Entry ``[i, j]`` is
            True if the patroller may move from vertex ``i`` to vertex ``j``
            (an edge or a self-loop), so Q may only be non-zero there.
        """
        return self.adjacency_matrix != 0

    def _joint_softmax(self, mat: torch.Tensor) -> torch.Tensor:
        """Apply a softmax over all entries of a tensor jointly.

        Used to turn the attacker's logits into one distribution over all
        (start time, vertex) pairs.

        Args:
            mat (torch.Tensor): Logits of any shape.

        Returns:
            torch.Tensor: Tensor with the same shape as ``mat``, with
            non-negative entries that sum to one.
        """
        return F.softmax(mat.view(-1), dim=0).view(mat.shape)

    def construct_window_probabilities(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the visit probability of every vertex in every attack window.

        Row ``t`` is the vector kappa Q^t P_{d_a} from Eq. (3.21): entry
        ``[t, v]`` is the probability that the patrol visits vertex ``v`` at
        least once during time steps ``t, ..., t + d_a - 1``. P_{d_a} is found by
        solving the block system P_Sigma Z = Q_Sigma from Section 3.3 and summing
        the blocks of P_Sigma (Eq. 3.20).

        Args:
            kappa (torch.Tensor): Starting distribution, shape ``(n,)``.
            Q (torch.Tensor): Row-stochastic transition matrix, shape ``(n, n)``.

        Returns:
            torch.Tensor: Window visit probabilities, shape ``(d_p - d_a + 1, n)``.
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

        return (kappa.unsqueeze(0) @ Q_t @ P_da).squeeze(1)

    def interception_probability(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
        Y: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the interception probability U of the game (Eq. 3.21).

        Args:
            kappa (torch.Tensor): Starting distribution, shape ``(n,)``.
            Q (torch.Tensor): Row-stochastic transition matrix, shape ``(n, n)``.
            Y (torch.Tensor): Attack distribution, shape ``(d_p - d_a + 1, n)``;
                the transpose of Y in the thesis. Rows beyond ``d_p - d_a + 1``
                are currently ignored.

        Returns:
            torch.Tensor: Scalar tensor with the probability that the attack is
            intercepted. Differentiable with respect to all inputs.
        """
        if Y.shape != (self.d_p - self.d_a + 1, self.n):
            raise ValueError("Y must have shape (d_p - d_a + 1, n)")

        window_probabilities = self.construct_window_probabilities(kappa, Q)

        return (window_probabilities * Y[: self.d_p - self.d_a + 1]).sum()

    def min_visit_probability(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the lowest visit probability over all vertices and attack windows.

        This is the objective of the MMV strategy (Eq. 4.3). It is also a lower
        bound on the interception probability for any attack distribution.

        The attack duration counts time steps, so with ``d_a = 1`` the patroller
        takes no steps during the attack and can only intercept at the vertex
        where the window starts.

        Args:
            kappa (torch.Tensor): Starting distribution, shape ``(n,)``.
            Q (torch.Tensor): Row-stochastic transition matrix, shape ``(n, n)``.

        Returns:
            torch.Tensor: Scalar tensor with the minimum visit probability.
        """
        window_probabilities = self.construct_window_probabilities(kappa, Q)

        return window_probabilities.min()

    def initialize_defender(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Create the initial logits of the patrol strategy.

        All logits are one, so after :meth:`_defender_strategy` kappa is uniform
        and every row of Q is uniform over the allowed moves.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``kappa_logits`` of shape ``(n,)``
            and ``Q_logits`` of shape ``(n, n)``, both requiring grad.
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

        return kappa_logits, Q_logits

    def initialize_attacker(self) -> torch.Tensor:
        """Create the initial logits of the attack strategy.

        All logits are one, so after :meth:`_joint_softmax` every (start time,
        vertex) pair is equally likely.

        Returns:
            torch.Tensor: ``Y_logits`` of shape ``(d_p - d_a + 1, n)``, requiring
            grad.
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

        Args:
            kappa_logits (torch.Tensor): Logits of the starting distribution,
                shape ``(n,)``.
            Q_logits (torch.Tensor): Logits of the transition matrix, shape
                ``(n, n)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: kappa of shape ``(n,)``, summing to
            one, and Q of shape ``(n, n)``, row-stochastic and zero on non-edges.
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
    ) -> torch.Tensor:
        """Run the optimization loop shared by all players.

        Each optimizer sets its own direction through ``maximize``, so the same
        loop handles descent, ascent and simultaneous descent-ascent.

        Args:
            optimizers (Sequence[optim.Optimizer]): One optimizer per player.
            objective_fn (Callable[[], torch.Tensor]): Function without arguments
                that builds the strategies from the current logits and returns
                the scalar objective.
            iterations (int): Number of optimization steps.
            log_every (int | None): Log the objective every ``log_every``
                iterations. ``None`` or ``0`` disables logging.

        Returns:
            torch.Tensor: Objective value at every iteration, measured before
            that iteration's step, shape ``(iterations,)``.
        """
        loss_values = torch.empty(iterations, device=self.device, dtype=self.dtype)

        for step in range(iterations):
            for optimizer in optimizers:
                optimizer.zero_grad()

            value = objective_fn()
            value.backward()

            for optimizer in optimizers:
                optimizer.step()

            if log_every and step % log_every == 0:
                logger.info("Iteration %d: objective=%.6g", step, value.item())

            loss_values[step] = value.detach()

        return loss_values

    def optimize_nash_heuristic(
        self,
        iterations: int = 10000,
        lr_attacker: float = 0.0003,
        lr_defender: float = 0.0003,
        log_every: int | None = 100,
    ) -> StrategyResult:
        """Find the Nash heuristic (NH) strategies by gradient descent-ascent.

        The defender maximizes and the attacker minimizes the interception
        probability at the same time (Eq. 4.1). Convergence to a Nash
        equilibrium is not guaranteed (Section 4.1.1).

        Args:
            iterations (int, optional): Number of optimization steps.
                Defaults to 10000.
            lr_attacker (float, optional): Learning rate of the attacker.
                Defaults to 0.0003.
            lr_defender (float, optional): Learning rate of the defender.
                Defaults to 0.0003.
            log_every (int | None, optional): Log the objective every
                ``log_every`` iterations; ``None`` disables logging.
                Defaults to 100.

        Returns:
            StrategyResult: Final kappa, Q and Y, and the interception
            probability at every iteration.
        """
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

        loss_values = self._run(optimizers, objective, iterations, log_every)

        with torch.no_grad():
            kappa, Q = self._defender_strategy(kappa_logits, Q_logits)
            return StrategyResult(kappa, Q, self._joint_softmax(Y_logits), loss_values)

    def optimize_defender(
        self,
        objective: DefenderObjective,
        Y: torch.Tensor,
        iterations: int = 10000,
        lr_defender: float = 0.05,
        log_every: int | None = 100,
    ) -> StrategyResult:
        """Optimize the patrol strategy for a given objective by gradient ascent.

        Pass ``partial(game.interception_probability, Y=Y)`` with a fixed
        attack distribution for the OHA strategy (Eq. 4.2), or
        ``game.min_visit_probability`` for the MMV strategy (Eq. 4.3).

        Args:
            objective (DefenderObjective): Function mapping ``(kappa, Q)`` to the
                scalar to maximize.
            Y (torch.Tensor): Attack distribution, shape ``(d_p - d_a + 1, n)``.
                Entry ``[t, v]`` is the probability that the attack on vertex ``v``
                starts at time ``t``; this is the transpose of Y in the thesis.
            iterations (int, optional): Number of optimization steps.
                Defaults to 10000.
            lr_defender (float, optional): Learning rate of the defender.
                Defaults to 0.05.
            log_every (int | None, optional): Log the objective every
                ``log_every`` iterations; ``None`` disables logging.
                Defaults to 100.

        Returns:
            StrategyResult: Optimized kappa and Q, and the objective at every
            iteration. Y is the unaltered input argument.
        """
        kappa_logits, Q_logits = self.initialize_defender()
        optimizer_defender = optim.NAdam(
            [kappa_logits, Q_logits], lr=lr_defender, maximize=True
        )

        loss_values = self._run(
            [optimizer_defender],
            lambda: objective(*self._defender_strategy(kappa_logits, Q_logits)),
            iterations,
            log_every,
        )

        with torch.no_grad():
            kappa, Q = self._defender_strategy(kappa_logits, Q_logits)
            return StrategyResult(kappa, Q, Y.detach(), loss_values)

    def optimize_attacker(
        self,
        kappa: torch.Tensor,
        Q: torch.Tensor,
        iterations: int = 10000,
        lr_attacker: float = 0.005,
        log_every: int | None = 100,
    ) -> StrategyResult:
        """Find the attacker's best response to a fixed patrol by gradient descent.

        Args:
            kappa (torch.Tensor): Starting distribution of the patrol, shape
                ``(n,)``. Detached, so it is not changed.
            Q (torch.Tensor): Transition matrix of the patrol, shape ``(n, n)``.
                Detached, so it is not changed.
            iterations (int, optional): Number of optimization steps.
                Defaults to 10000.
            lr_attacker (float, optional): Learning rate of the attacker.
                Defaults to 0.005.
            log_every (int | None, optional): Log the objective every
                ``log_every`` iterations; ``None`` disables logging.
                Defaults to 100.

        Returns:
            StrategyResult: Optimized Y and the interception probability at every
            iteration. kappa and Q are the unaltered input arguments.
        """
        kappa, Q = kappa.detach(), Q.detach()  # the patrol is fixed here
        Y_logits = self.initialize_attacker()
        optimizer_attacker = optim.NAdam([Y_logits], lr=lr_attacker)

        loss_values = self._run(
            [optimizer_attacker],
            lambda: self.interception_probability(
                kappa, Q, self._joint_softmax(Y_logits)
            ),
            iterations,
            log_every,
        )

        with torch.no_grad():
            return StrategyResult(
                kappa,
                Q,
                self._joint_softmax(Y_logits),
                loss_values,
            )
