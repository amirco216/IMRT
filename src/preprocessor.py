import utils
import numpy as np
from config import GammaParameters, ProjectionParameters
from logger_config import get_logger
from tabulate import tabulate
from scipy.sparse import csc_matrix

logger = get_logger(__name__)


class Preprocessor:
    def __init__(self, filepath: str, N: int):
        """
        N is the number of fractions. Per-fraction quantities are stored with the fraction
        as the first index (0-based): phi_bar[f], phi_underbar[f], M_3c1[f], M_3c2[f] belong
        to fraction f+1.
        """
        if int(N) != N or N < 1:
            raise ValueError(f"N must be a positive integer, got {N}")
        self._N = int(N)
        self._D, self._phi_hat, self._voxel_positions, self._tumor_voxels, self._H_1_voxels, self._H_2_voxels, self._H_3_voxels = utils.load_liver_data_mat(
            filepath)
        self._voxel_distance_matrix = utils.compute_voxel_distance_matrix(self._voxel_positions)
        self._gamma_matrix = utils.apply_gamma_to_matrix(self._voxel_distance_matrix, GammaParameters)
        self._phi_underbar_0 = utils.compute_phi_underbar_0(self._phi_hat, ProjectionParameters.delta)
        self._phi_bar_0 = utils.compute_phi_bar_0(self._phi_hat, ProjectionParameters.delta)

        # Fraction 1: spatial (gamma) projection of the delta-box around phi_hat.
        # Fraction f+1: widen fraction f by sigma (temporal step), clipped to [0, 1].
        logger.preprocess(f"Computing projection bounds for N={N} fractions...")
        underbars = [utils.compute_phi_underbar_1(self._phi_underbar_0, self._gamma_matrix)]
        bars = [utils.compute_phi_bar_1(self._phi_bar_0, self._gamma_matrix)]
        for _ in range(1, N):
            underbars.append(utils.compute_phi_underbar_next(underbars[-1], ProjectionParameters.sigma))
            bars.append(utils.compute_phi_bar_next(bars[-1], ProjectionParameters.sigma))
        self._phi_underbar = np.vstack(underbars)  # shape (N, T)
        self._phi_bar = np.vstack(bars)            # shape (N, T)
        logger.preprocess("Projection bounds computed successfully\n")

        logger.preprocess("Computing constraint 3c coefficient matrices (one per fraction, batched float32)...")
        self._M_3c1 = []
        self._M_3c2 = []
        for f in range(N):
            self._M_3c1.append(utils.compute_constraint_3c_1_coefficient_matrix(
                self._phi_bar[f], self._phi_underbar[f], self._gamma_matrix))
            self._M_3c2.append(utils.compute_constraint_3c_2_coefficient_matrix(
                self._phi_bar[f], self._phi_underbar[f], self._gamma_matrix))
            logger.preprocess(f"3c1/3c2 matrices for fraction {f + 1} computed.")
        logger.test("Constraint 3c coefficient matrices computed successfully\n")

    def check_phi_bounds(self):
        logger.test("Checking projection bounds...")
        assert np.all(self._phi_underbar_0 <= self._phi_bar_0), "phi_underbar_0 <= phi_bar_0"
        for f in range(self._N):
            assert np.all(self._phi_underbar[f] <= self._phi_bar[f]), f"phi_underbar_{f + 1} <= phi_bar_{f + 1}"
        logger.test("Projection bounds checked successfully\n")

    def _named_projections(self):
        named = [("phi_hat", self._phi_hat),
                 ("phi_underbar_0", self._phi_underbar_0),
                 ("phi_bar_0", self._phi_bar_0)]
        for f in range(self._N):
            named.append((f"phi_underbar_{f + 1}", self._phi_underbar[f]))
            named.append((f"phi_bar_{f + 1}", self._phi_bar[f]))
        return named

    def print_min_max_projections(self):
        logger.preprocess("Printing min and max projections...")
        table = []
        for name, arr in self._named_projections():
            table.append([f"min{{{name}}}", np.min(arr).round(3)])
            table.append([f"max{{{name}}}", np.max(arr).round(3)])
        print(tabulate(table, headers=["Projection", "Value"], tablefmt="grid"))
        print()

    def print_sample_projections(self):
        logger.preprocess("Printing projections on a random voxel...")
        v = np.random.randint(0, self._phi_hat.shape[0])
        table = [[f"{name}[{v}]", arr[v].round(3)] for name, arr in self._named_projections()]
        print(tabulate(table, headers=["Projection", "Value"], tablefmt="grid"))
        print()

    @property
    def N(self) -> int:
        return self._N

    @property
    def D(self) -> csc_matrix:
        return self._D

    @property
    def phi_hat(self) -> np.ndarray:
        return self._phi_hat

    @property
    def voxel_positions(self) -> csc_matrix:
        return self._voxel_positions

    @property
    def tumor_voxels(self) -> np.ndarray:
        return self._tumor_voxels

    @property
    def H_1_voxels(self) -> np.ndarray:
        return self._H_1_voxels

    @property
    def H_2_voxels(self) -> np.ndarray:
        return self._H_2_voxels

    @property
    def H_3_voxels(self) -> np.ndarray:
        return self._H_3_voxels

    @property
    def voxel_distance_matrix(self) -> np.ndarray:
        return self._voxel_distance_matrix

    @property
    def gamma_matrix(self) -> np.ndarray:
        return self._gamma_matrix

    @property
    def phi_underbar_0(self) -> np.ndarray:
        return self._phi_underbar_0

    @property
    def phi_bar_0(self) -> np.ndarray:
        return self._phi_bar_0

    @property
    def phi_underbar(self) -> np.ndarray:
        """Lower bounds, shape (N, T); row f is fraction f+1."""
        return self._phi_underbar

    @property
    def phi_bar(self) -> np.ndarray:
        """Upper bounds, shape (N, T); row f is fraction f+1."""
        return self._phi_bar

    @property
    def M_3c1(self) -> list[csc_matrix]:
        """M_3c1[f] is the coefficient matrix of constraint 3c1 for fraction f+1"""
        return self._M_3c1

    @property
    def M_3c2(self) -> list[csc_matrix]:
        """M_3c2[f] is the coefficient matrix of constraint 3c2 for fraction f+1"""
        return self._M_3c2
