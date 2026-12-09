from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np
from cmath import inf


class SolutionMethod(IntEnum):
    PRIMAL_SIMPLEX = 0
    PRIMAL_DUAL_SIMPLEX = 1
    BARRIER = 2

class HomogeneitySolver(IntEnum):
    NONE = 0            # Option 1: Ignore inter-fractional homogeneity
    ROW_GENERATION = 1  # Option 2: Adding the specific primal solution and checking again
    DUAL_EMBEDDING = 2  # Option 3: Dynamic Dual LP Embedding

@dataclass
class GammaParameters:
    max_dist: float = 10.0
    gamma_constant: float = 0.15
    alpha_0: float = 0.0292761
    alpha_1: float = -0.0013514
    alpha_2: float = 0.0128265

@dataclass
class ProjectionParameters:
    delta: float = 0.05
    sigma: float = 0.05

@dataclass
class OptimizationParameters:
    eps: float = 1e-6
    debug: bool = False
    debug_n: int = 200
    solution_method: SolutionMethod = SolutionMethod.PRIMAL_DUAL_SIMPLEX # Run with [Primal-simplex, Primal-dual-simplex, Barrier] barrier if it takes too long
    homogeneity_solver: HomogeneitySolver = HomogeneitySolver.ROW_GENERATION
    row_generation: bool = True
    n_most_violated_constraints: int = 100 # Run with [5, 10] priority 2
    max_constraint_addition: int = np.inf #or 2000 priority 1
    n_most_violated_constraints_inter: int = 100
    max_row_generation_iterations: int = 50
    N: int = 2  # number of fractions (any integer >= 1)
    lam: float = 0.5
    mu_F: float = 1.3 # 1.1, 1.15, 1.2,... priority 3
    mu: float = 1.2
    d_bar_organ_1: float = 60
    d_bar_organ_2: float = 50
    d_bar_organ_3: float = 60
    # Per-fraction organ limits depend on N, so they are computed after init
    # (a class-level default would freeze them at the default N).
    d_bar_F_organ_1: float = field(init=False)
    d_bar_F_organ_2: float = field(init=False)
    d_bar_F_organ_3: float = field(init=False)

    def __post_init__(self):
        if int(self.N) != self.N or self.N < 1:
            raise ValueError(f"N must be a positive integer, got {self.N}")
        self.d_bar_F_organ_1 = self.d_bar_organ_1 / self.N * 1.1
        self.d_bar_F_organ_2 = self.d_bar_organ_2 / self.N * 1.1
        self.d_bar_F_organ_3 = self.d_bar_organ_3 / self.N * 1.1
