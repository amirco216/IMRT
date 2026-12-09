from preprocessor import Preprocessor
from config import OptimizationParameters, ProjectionParameters, HomogeneitySolver
import time
import gurobipy as gp
from gurobipy import GRB
import numpy as np
from scipy.sparse import csc_matrix, hstack, eye, diags
import os
import logging
from utils import check_inter_homogeneity_worker, solve_adversarial_mcf, create_A, create_c
from joblib import Parallel, delayed
from tqdm import tqdm
logger = logging.getLogger(__name__)


class Model:
    def __init__(self, preprocessor: Preprocessor, optimization_parameters: OptimizationParameters,
                 projection_parameters: ProjectionParameters,debug: bool = False):
        self._preprocessor = preprocessor
        self._optimization_parameters = optimization_parameters
        self._projection_parameters = projection_parameters
        self._debug = debug
        self._debug_n = self._optimization_parameters.debug_n
        self._D = self._preprocessor.D  # D is a matrix of shape (number_of_voxels, number_of_beamlets), number_of_voxels includes healthy organ as well as tumor voxels
        self._m = self._D.shape[0]  # m is the total number of voxels
        self._n = self._D.shape[1]  # n is the number of beamlets
        self._T = self._preprocessor.phi_hat.shape[0]  # T is the number of tumor voxels
        self._H_1 = self._preprocessor.H_1_voxels.shape[0]  # H_1 is the number of voxels in organ 1
        self._H_2 = self._preprocessor.H_2_voxels.shape[0]  # H_2 is the number of voxels in organ 2
        self._H_3 = self._preprocessor.H_3_voxels.shape[0]  # H_3 is the number of voxels in organ 3
        self._N = self._optimization_parameters.N  # N is the number of fractions (any positive integer)
        self._mu_F = self._optimization_parameters.mu_F  # mu_F - fractional homogeneity parameter
        self._mu = self._optimization_parameters.mu  # mu - homogeneity parameter
        self._n_most_violated_constraints = self._optimization_parameters.n_most_violated_constraints
        self._n_most_violated_constraints_inter = self._optimization_parameters.n_most_violated_constraints_inter
        self._max_constraint_addition = self._optimization_parameters.max_constraint_addition
        self._A, self._edges = create_A(self._N)
        # Yoni Code: self._d_bar_F = self._optimization_parameters.d   # d_bar_F is the maximum fractional radiation dose
        self.d_bar_F_organ_1 = self._optimization_parameters.d_bar_F_organ_1  # d_bar_F_organ_1 is the maximum fractional radiation dose for organ 1
        self.d_bar_F_organ_2 = self._optimization_parameters.d_bar_F_organ_2  # d_bar_F_organ_2 is the maximum fractional radiation dose for organ 2
        self.d_bar_F_organ_3 = self._optimization_parameters.d_bar_F_organ_3  # d_bar_F_organ_3 is the maximum fractional radiation dose for organ 3
        # Create Gurobi environment
        self._env = gp.Env(empty=True)
        self._env.setParam(GRB.Param.OutputFlag, 1)
        self._env.start()

        # Create model using this environment
        self._model = gp.Model(env=self._env)
        self._folder_name = f"{self._optimization_parameters.solution_method.name}_{self._n_most_violated_constraints}_{self._optimization_parameters.homogeneity_solver.name}"
        if debug:
            os.makedirs(f"results/mu_F_{self._mu_F}_mu_{self._mu}_H3_debug/{self._folder_name}",
                        exist_ok=True)
        else:
            os.makedirs(f"results/mu_F_{self._mu_F}_mu_{self._mu}_H3/{self._folder_name}", exist_ok=True)
        # Write Gurobi logs to file (but NOT to console)
        if debug:
            self._model.setParam(GRB.Param.LogFile,
                                 f"results/mu_F_{self._mu_F}_mu_{self._mu}_H3_debug/{self._folder_name}/gurobi.log")
        else:
            self._model.setParam(GRB.Param.LogFile,
                                 f"results/mu_F_{self._mu_F}_mu_{self._mu}_H3/{self._folder_name}/gurobi.log")
        self._model.setParam(GRB.Param.DualReductions, 0)
        self._model.setParam(GRB.Param.Method, self._optimization_parameters.solution_method.value)

        self._x = self.initialize_beamlet_intensity_variables()
        self._d_underbar_F = self.initialize_minimum_fractional_dose_variable()
        self._d_underbar = self.initialize_minimum_total_dose_variable()

        self._dose_tumor_voxels, self._dose_healthy_voxels_organ_1, self._dose_healthy_voxels_organ_2, self._dose_healthy_voxels_organ_3 = self.initialize_fractional_dose_variables()

        self._model_status = None
        self._solver_time = None

        n_tumor = self._n_tumor()
        self._indices = np.arange(n_tumor, dtype=int)
        # For every tumor voxel v: one array per fraction of the voxels whose 3c constraint was already added
        self._voxels_already_considered_c1 = {f"{v}": [np.array([], dtype=int) for _ in range(self._N)]
                                              for v in range(n_tumor)}
        self._voxels_already_considered_c2 = {f"{v}": [np.array([], dtype=int) for _ in range(self._N)]
                                              for v in range(n_tumor)}
        if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.DUAL_EMBEDDING:
            self._voxels_already_considered_inter = {f"{v}": np.array([], dtype=int) for v in range(n_tumor)}
        else:
            self._voxels_already_considered_inter = None

    def _n_tumor(self) -> int:
        """Number of tumor voxels in the model (debug_n in debug mode)."""
        return self._debug_n if self._debug else self._T

    def _organs(self) -> list[tuple]:
        """
        One entry per healthy organ: (organ number, dose variables of shape (N, size),
        first row of the organ in D, number of voxels in the model, d_bar_F, d_bar).
        """
        full_sizes = [self._H_1, self._H_2, self._H_3]
        doses = [self._dose_healthy_voxels_organ_1, self._dose_healthy_voxels_organ_2,
                 self._dose_healthy_voxels_organ_3]
        d_bar_F = [self.d_bar_F_organ_1, self.d_bar_F_organ_2, self.d_bar_F_organ_3]
        d_bar = [self._optimization_parameters.d_bar_organ_1, self._optimization_parameters.d_bar_organ_2,
                 self._optimization_parameters.d_bar_organ_3]
        organs = []
        start = self._T
        for k in range(3):
            size = self._debug_n if self._debug else full_sizes[k]
            organs.append((k + 1, doses[k], start, size, d_bar_F[k], d_bar[k]))
            start += full_sizes[k]
        return organs

    def initialize_beamlet_intensity_variables(self):
        x = self._model.addMVar(shape=(self._N, self._n), lb=0.0, name="x")
        logger.model(f"Initialized {self._N}x{self._n} beamlet intensity variables")
        return x

    def initialize_minimum_fractional_dose_variable(self):
        d_underbar_F = self._model.addVar(name="d_underbar_F")
        return d_underbar_F

    def initialize_minimum_total_dose_variable(self):
        d_underbar = self._model.addVar(name="d_underbar")
        return d_underbar

    def initialize_fractional_dose_variables(self):
        if self._debug:
            dose_tumor_voxels = self._model.addMVar(shape=(self._N, self._debug_n), lb=0.0,
                                                    name="fractional_dose_tumor_voxels")
            dose_healthy_voxels_organ_1 = self._model.addMVar(shape=(self._N, self._debug_n), lb=0.0,
                                                              name="fractional_dose_healthy_voxels_organ_1")
            dose_healthy_voxels_organ_2 = self._model.addMVar(shape=(self._N, self._debug_n), lb=0.0,
                                                              name="fractional_dose_healthy_voxels_organ_2")
            dose_healthy_voxels_organ_3 = self._model.addMVar(shape=(self._N, self._debug_n), lb=0.0,
                                                              name="fractional_dose_healthy_voxels_organ_3")
            logger.model(
                f"Initialized {self._N}x{self._debug_n} fractional dose auxiliary variables for tumor voxels and {self._N}x{self._debug_n} fractional dose auxiliary variables for healthy voxels in organ 1 and {self._N}x{self._debug_n} fractional dose auxiliary variables for healthy voxels in organ 2")
        else:
            dose_tumor_voxels = self._model.addMVar(shape=(self._N, self._T), lb=0.0,
                                                    name="fractional_dose_tumor_voxels")
            dose_healthy_voxels_organ_1 = self._model.addMVar(shape=(self._N, self._H_1), lb=0.0,
                                                              name="fractional_dose_healthy_voxels_organ_1")
            dose_healthy_voxels_organ_2 = self._model.addMVar(shape=(self._N, self._H_2), lb=0.0,
                                                              name="fractional_dose_healthy_voxels_organ_2")
            dose_healthy_voxels_organ_3 = self._model.addMVar(shape=(self._N, self._H_3), lb=0.0,
                                                              name="fractional_dose_healthy_voxels_organ_3")
        logger.model(
            f"Initialized {self._N}x{self._T} fractional dose auxiliary variables for tumor voxels and {self._N}x{self._H_1} fractional dose auxiliary variables for healthy voxels in organ 1 and {self._N}x{self._H_2} fractional dose auxiliary variables for healthy voxels in organ 2 and {self._N}x{self._H_3} fractional dose auxiliary variables for healthy voxels in organ 3")
        return dose_tumor_voxels, dose_healthy_voxels_organ_1, dose_healthy_voxels_organ_2, dose_healthy_voxels_organ_3

    def fractional_dose_constraint(self) -> None:
        """
        Initializes fractional dose constraints: dose[f] = D x[f] for every fraction f,
        for the tumor and each healthy organ.
        """
        n_tumor = self._n_tumor()
        groups = [("tumor", self._dose_tumor_voxels, 0, n_tumor)]
        groups += [(f"healthy_organ_{k}", dose, start, size) for k, dose, start, size, _, _ in self._organs()]

        for label, dose, start, size in groups:
            A = hstack([-1 * eye(size), csc_matrix(self._D[start:start + size])], format="csc")
            for f in range(self._N):
                y = gp.MVar.fromlist(dose[f].tolist() + self._x[f].tolist())
                self._model.addMConstr(A, y, GRB.EQUAL, np.zeros(size),
                                       name=f"fractional_dose_constraint_{label}_{f + 1}")

    def initialize_constraint_3b(self):
        """
        Initializes the constraint 3b for every fraction independently:
        phi_underbar[f] * dose_tumor[f] >= d_underbar_F.
        """
        n_tumor = self._n_tumor()
        A1_col = -1 * csc_matrix(np.ones((n_tumor, 1)))
        for f in range(self._N):
            A = hstack([A1_col, diags(self._preprocessor.phi_underbar[f][:n_tumor])], format="csc")
            y = gp.MVar.fromlist([self._d_underbar_F] + self._dose_tumor_voxels[f].tolist())
            self._model.addMConstr(A, y, GRB.GREATER_EQUAL, np.zeros(n_tumor), name=f"constraint_3b_{f + 1}")

    def initialize_constraint_3c1(self):
        """
        Initializes the constraint 3c1 (all rows, every fraction).
        """
        n_tumor = self._n_tumor()
        logger.model(f"Building constraint 3c1 for {n_tumor} tumor voxels...")
        for v in range(n_tumor):
            if v % 1000 == 0:
                logger.model(f"Constraint 3c1 progress: {v}/{n_tumor} voxels processed")
            indices = np.concatenate((np.array([v]), self._indices))
            for f in range(self._N):
                A1 = self._preprocessor.phi_bar[f][v] * csc_matrix(np.ones((n_tumor, 1)))
                A2 = -self._mu_F * diags(self._preprocessor.M_3c1[f][:, v][:n_tumor].toarray().flatten())
                A = hstack([A1, A2], format="csc")
                y = self._dose_tumor_voxels[f][indices]
                self._model.addMConstr(A, y, GRB.LESS_EQUAL, np.zeros(n_tumor), name=f"constraint_3c1_{f + 1}_{v}")
        logger.model("Constraint 3c1 completed.")

    def initialize_constraint_3c2(self):
        """
        Initializes the constraint 3c2 (all rows, every fraction).
        """
        n_tumor = self._n_tumor()
        logger.model(f"Building constraint 3c2 for {n_tumor} tumor voxels...")
        for v in range(n_tumor):
            if v % 1000 == 0:
                logger.model(f"Constraint 3c2 progress: {v}/{n_tumor} voxels processed")
            indices = np.concatenate((np.array([v]), self._indices))
            for f in range(self._N):
                A1 = self._preprocessor.M_3c2[f][:, v][:n_tumor]
                A2 = -self._mu_F * diags(self._preprocessor.phi_bar[f][:n_tumor])
                A = hstack([A1, A2], format="csc")
                y = self._dose_tumor_voxels[f][indices]
                self._model.addMConstr(A, y, GRB.LESS_EQUAL, np.zeros(n_tumor), name=f"constraint_3c2_{f + 1}_{v}")
        logger.model("Constraint 3c2 completed.")

    def initialize_constraint_3d(self):
        """
        Initializes the constraint 3d: sum_f phi_underbar[f] * dose_tumor[f] >= d_underbar.
        """
        n_tumor = self._n_tumor()
        blocks = [-1 * csc_matrix(np.ones((n_tumor, 1)))]
        blocks += [diags(self._preprocessor.phi_underbar[f][:n_tumor]) for f in range(self._N)]
        A = hstack(blocks, format="csc")

        var_list = [self._d_underbar]
        for f in range(self._N):
            var_list += self._dose_tumor_voxels[f].tolist()
        y = gp.MVar.fromlist(var_list)

        self._model.addMConstr(A, y, GRB.GREATER_EQUAL, np.zeros(n_tumor), name="constraint_3d")

    def initialize_constraint_3e(self):
        """
        Initializes the constraint 3e: per-fraction dose limit of every healthy organ.
        """
        for k, dose, _, size, d_bar_F, _ in self._organs():
            I = eye(size)
            for f in range(self._N):
                self._model.addMConstr(I, dose[f], GRB.LESS_EQUAL, d_bar_F * np.ones(size),
                                       name=f"constraint_3e_organ_{k}_{f + 1}")

    def initialize_constraint_3f(self):
        """
        Initializes the constraint 3f: total dose (summed over all fractions) limit of every healthy organ.
        """
        for k, dose, _, size, _, d_bar in self._organs():
            A = hstack([eye(size)] * self._N, format="csc")
            var_list = []
            for f in range(self._N):
                var_list += dose[f].tolist()
            y = gp.MVar.fromlist(var_list)
            self._model.addMConstr(A, y, GRB.LESS_EQUAL, d_bar * np.ones(size), name=f"constraint_3f_{k}")

    def initialize_objective(self):
        """
        Initializes the objective.
        """
        self._model.setObjective(self._d_underbar + self._optimization_parameters.lam * self._d_underbar_F,
                                 GRB.MAXIMIZE)

    def build_full_model(self) -> None:
        """
        Builds the model in full.
        """
        logger.model("Building model constraints...")
        logger.model("Adding fractional dose constraints...")
        self.fractional_dose_constraint()
        logger.model("Adding constraint 3b...")
        self.initialize_constraint_3b()
        logger.model("Adding constraint 3c1...")
        self.initialize_constraint_3c1()
        logger.model("Adding constraint 3c2...")
        self.initialize_constraint_3c2()
        logger.model("Adding constraint 3d...")
        self.initialize_constraint_3d()
        logger.model("Adding constraint 3e...")
        self.initialize_constraint_3e()
        logger.model("Adding constraint 3f...")
        self.initialize_constraint_3f()
        logger.model("Setting objective function...")
        self.initialize_objective()
        logger.model("Model building completed.")

    def solve_full_model(self) -> None:
        """
        Solves the full model.
        """
        logger.model(f"Solving model...")
        self._model.optimize()
        self._model_status = self._model.Status
        if self._model_status == GRB.OPTIMAL:
            logger.model("Optimal solution found.")
            self._model.write("my_model.sol")  # Saves the solution (variable values)
            self._model.write("my_model.lp")  # Saves the model in readable LP format

        elif self._model_status == GRB.INFEASIBLE:
            logger.model("Model is infeasible. Computing IIS...")
            self._model.computeIIS()
            self._model.write("my_model.ilp")
            self._model.write("my_model.lp")

        else:
            logger.model(f"Solver ended with status code: {self._model_status}")

    def build_model_without_homogeneity_constraints(self) -> None:
        """
        Builds the model without homogeneity constraints.
        """
        logger.model("Building model constraints...")
        logger.model("Adding fractional dose constraints...")
        self.fractional_dose_constraint()
        logger.model("Adding constraint 3b...")
        self.initialize_constraint_3b()
        logger.model("Adding constraint 3d...")
        self.initialize_constraint_3d()
        logger.model("Adding constraint 3e...")
        self.initialize_constraint_3e()
        logger.model("Adding constraint 3f...")
        self.initialize_constraint_3f()
        logger.model("Setting objective function...")
        self.initialize_objective()
        logger.model("Model building completed.")

    def _add_most_violated_rows(self, A, y, candidates: np.ndarray, name: str) -> np.ndarray:
        """
        Evaluates the rows A @ y <= 0 at the current solution and adds the (up to
        n_most_violated_constraints) most violated ones to the model.
        Row i of A belongs to voxel candidates[i]; returns the voxels whose row was added.
        """
        tol = 1e-6  # Tolerance to prevent infinite loops from floating-point inaccuracies
        constraint_lhs = (A @ y.X).flatten()
        violated = np.where(constraint_lhs > tol)[0]
        l = min(self._n_most_violated_constraints, violated.shape[0])
        most_violated = violated[np.argsort(constraint_lhs[violated])[-l:]] if l > 0 else violated
        r = most_violated.shape[0]
        if r > 0:
            self._model.addMConstr(A[most_violated], y, GRB.LESS_EQUAL, np.zeros(r), name=name)
        return candidates[most_violated]

    def evaluate_constraint_3c1(self) -> int:
        """
        Given the current solution, evaluates constraint 3c1 and adds the most violated rows to the model
        (per voxel, per fraction).
        """
        number_of_constraints_added = 0
        added_per_fraction = np.zeros(self._N, dtype=int)
        n_tumor = self._n_tumor()
        logger.model(f"Building constraint 3c1 for {n_tumor} tumor voxels...")

        for v in range(n_tumor):
            if v % 1000 == 0:
                logger.model(f"Constraint 3c1 progress: {v}/{n_tumor} voxels processed")
            considered = self._voxels_already_considered_c1[f"{v}"]
            for f in range(self._N):
                candidates = np.setdiff1d(self._indices, considered[f])
                A1 = self._preprocessor.phi_bar[f][v] * csc_matrix(np.ones((candidates.shape[0], 1)))
                A2 = -self._mu_F * diags(self._preprocessor.M_3c1[f][candidates, v].toarray().flatten())
                A = hstack([A1, A2], format="csc")
                y = self._dose_tumor_voxels[f][np.concatenate((np.array([v]), candidates))]

                added = self._add_most_violated_rows(A, y, candidates, name=f"constraint_3c1_{f + 1}_{v}")
                # Only mark the specific constraints we actually added to the model
                considered[f] = np.concatenate((considered[f], added))
                number_of_constraints_added += added.shape[0]
                added_per_fraction[f] += added.shape[0]

        logger.model(f"Constraint 3c1 completed. Added {number_of_constraints_added} rows; per fraction: "
                     f"{dict(zip(range(1, self._N + 1), added_per_fraction.tolist()))}")
        return number_of_constraints_added

    def evaluate_constraint_3c2(self) -> int:
        """
        Given the current solution, evaluates constraint 3c2 and adds the most violated rows to the model
        (per voxel, per fraction).
        """
        number_of_constraints_added = 0
        added_per_fraction = np.zeros(self._N, dtype=int)
        n_tumor = self._n_tumor()
        logger.model(f"Building constraint 3c2 for {n_tumor} tumor voxels...")

        for v in range(n_tumor):
            if v % 1000 == 0:
                logger.model(f"Constraint 3c2 progress: {v}/{n_tumor} voxels processed")
            considered = self._voxels_already_considered_c2[f"{v}"]
            for f in range(self._N):
                candidates = np.setdiff1d(self._indices, considered[f])
                A1 = self._preprocessor.M_3c2[f][candidates, v]
                A2 = -self._mu_F * diags(self._preprocessor.phi_bar[f][candidates])
                A = hstack([A1, A2], format="csc")
                y = self._dose_tumor_voxels[f][np.concatenate((np.array([v]), candidates))]

                added = self._add_most_violated_rows(A, y, candidates, name=f"constraint_3c2_{f + 1}_{v}")
                considered[f] = np.concatenate((considered[f], added))
                number_of_constraints_added += added.shape[0]
                added_per_fraction[f] += added.shape[0]

        logger.model(f"Constraint 3c2 completed. Added {number_of_constraints_added} rows; per fraction: "
                     f"{dict(zip(range(1, self._N + 1), added_per_fraction.tolist()))}")
        return number_of_constraints_added

    def evaluate_inter_fraction_homogeneity(self, solver_method, iteration) -> tuple[int,int]:
        """
        Evaluates the inter-fractional homogeneity constraint across all pairs of tumor voxels.
        Adds the most violated constraints (up to 10 per voxel) using a parallelized approach.
        """

        # Initialize the counter to fix the UnboundLocalError
        number_of_constraints_added = 0
        number_of_vars_added = 0
        # Extract optimization parameters
        tol = self._optimization_parameters.eps
        mu = self._mu
        max_per_voxel = self._n_most_violated_constraints
        N = self._N

        master_env = self._env
        master_env.setParam('OutputFlag', 0)

        n_tumor = self._n_tumor()
        logger.model(f"Evaluating inter-fractional homogeneity for {n_tumor} voxels...")
        all_voxels_list = list(range(n_tumor))

        # 1. Extract Gurobi solution values into pure NumPy arrays, shape (N, n_tumor)
        # This is critical for parallel safety and avoids Gurobi pickling errors
        d_val = np.array(self._dose_tumor_voxels.X, dtype=float).reshape(N, -1)

        phi_bar = self._preprocessor.phi_bar            # (N, T)
        phi_underbar = self._preprocessor.phi_underbar  # (N, T)
        gamma_matrix = self._preprocessor.gamma_matrix
        sigma = self._projection_parameters.sigma

        # Determine core count (defaulting to 8 if OMP_NUM_THREADS is not set)
        num_cores = int(os.environ.get("OMP_NUM_THREADS", 8))

        if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.ROW_GENERATION:
            # Each worker returns up to max_per_voxel violations for its specific voxel 'v'
            parallel_results = Parallel(n_jobs=num_cores, backend="loky")(
                delayed(check_inter_homogeneity_worker)(
                    v, all_voxels_list, d_val, phi_bar, phi_underbar,
                    gamma_matrix, sigma, mu, N, tol,
                    None, max_per_voxel, self._A, self._edges
                ) for v in tqdm(all_voxels_list, desc="Checking MCF Violations")
            )

            # Flatten the list of lists. This now contains the top violations for EVERY voxel.
            top_violations = [violation for v_list in parallel_results for violation in v_list]
            # We re-solve the MCF subproblems ONLY for the violations we are actually adding
            # to extract the dual variables (phi_star) needed to build the linear cut.
            for val, v, u in top_violations:
                _, phi_v_star, phi_u_star = solve_adversarial_mcf(
                    d_v=d_val[:, v], d_u=d_val[:, u], mu=mu, N=N, gamma_vu=gamma_matrix[v, u], sigma=sigma,
                    phi_bar_v=phi_bar[:, v], phi_underbar_v=phi_underbar[:, v],
                    phi_bar_u=phi_bar[:, u], phi_underbar_u=phi_underbar[:, u],
                    A=self._A, edges=self._edges, env=master_env, extract_primal=True
                )

                # Robust cut: sum_f phi_v*[f] d_f(v) - mu * sum_f phi_u*[f] d_f(u) <= 0
                lhs = (phi_v_star @ self._dose_tumor_voxels[:, v]
                       - mu * (phi_u_star @ self._dose_tumor_voxels[:, u]))
                self._model.addConstr(lhs <= 0, name=f"inter_frac_homogeneity_{v}_{u}")
                number_of_constraints_added += 1

        if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.DUAL_EMBEDDING:
            parallel_results = Parallel(n_jobs=num_cores, backend="loky")(
                delayed(check_inter_homogeneity_worker)(
                    v, all_voxels_list, d_val, phi_bar, phi_underbar,
                    gamma_matrix, sigma, mu, N, tol,
                    self._voxels_already_considered_inter[f"{v}"], max_per_voxel, self._A, self._edges
                ) for v in tqdm(all_voxels_list, desc="Checking MCF Violations")
            )
            all_violations = [violation for violations_for_v in parallel_results for violation in violations_for_v]

            # Sort globally by the magnitude of the violation (the first element 'val'), highest first
            all_violations.sort(key=lambda item: item[0], reverse=True)

            # Cut the list to the total maximum number of constraints to add this iteration
            # (max_constraint_addition may be np.inf, which is not a valid slice index)
            total_limit = self._max_constraint_addition
            total_limit = None if not np.isfinite(total_limit) else int(total_limit)
            top_global_violations = all_violations[:total_limit]
            num_edges = len(self._edges)
            for val, v, u in top_global_violations:
                self._voxels_already_considered_inter[f"{v}"] = np.append(
                    self._voxels_already_considered_inter[f"{v}"], u)

                # Numeric cost vector c of the MCF for this (v, u) pair
                c = create_c(phi_bar[:, v], phi_underbar[:, v],
                             phi_bar[:, u], phi_underbar[:, u],
                             gamma_matrix[v, u], sigma, N, self._edges)

                # Flow variables of the embedded dual (one per edge)
                z = self._model.addMVar(shape=num_edges, lb=0.0, vtype=GRB.CONTINUOUS, name=f"z_{v}_{u}")

                # Flow conservation: rows 0..N-1 are voxel v's fractions, rows N..2N-1 are voxel u's
                self._model.addConstr(self._A[:N] @ z == self._dose_tumor_voxels[:, v], name=f"cons_flow_v_{v}_{u}")
                self._model.addConstr(self._A[N:] @ z == -mu * self._dose_tumor_voxels[:, u],
                                      name=f"cons_flow_u_{v}_{u}")
                # Master safety constraint
                self._model.addConstr(c @ z <= 0, name=f"safe_inter_{v}_{u}")

                number_of_constraints_added += (2 * N) + 1
                number_of_vars_added += num_edges
        if number_of_constraints_added:
            logger.model(f"Inter-fractional homogeneity update complete. Added {number_of_constraints_added} rows (constraints) and {number_of_vars_added} columns (variables).")
        master_env.setParam('OutputFlag', 1)
        return number_of_constraints_added, number_of_vars_added

    def row_generation_model_solver(self) -> tuple:
        """
        Solves the model using a row generation approach.
        Adds the most violated constraints iteratively until all are satisfied.
        """
        logger.model("Starting row generation solver...")

        max_iterations = self._optimization_parameters.max_row_generation_iterations
        iteration = 0
        objective_value_per_iteration = []
        c1_constraints_added_per_iteration = []
        c2_constraints_added_per_iteration = []
        inter_constraints_added_per_iteration = []
        inter_vars_added_per_iteration = []
        total_constraints_added = 0
        found_feasible_solution = False

        start_time = time.time()
        while iteration < max_iterations:
            it_time=time.time()
            self._model.update()
            logger.model(f"--- Row Generation Iteration {iteration + 1} ---")
            if iteration == 0:
                logger.model("Initial solve - no homogeneity constraints added.")
            logger.model(
                f"Invoking Gurobi solver - solution method: {self._optimization_parameters.solution_method.name}...")
            logger.model(f"Model has {self._model.NumVars} variables and {self._model.NumConstrs} constraints.")
            logger.model(
                f"At most {self._optimization_parameters.n_most_violated_constraints} violated constraints will be added per voxel, per fraction, per iteration.")
            self._model.optimize()
            self._model_status = self._model.Status

            if self._model_status == GRB.OPTIMAL:
                logger.model(
                    f"Iteration {iteration + 1} completed: Optimal solution found. Evaluating for violations...")
            elif self._model_status == GRB.INFEASIBLE:
                logger.model("Model became infeasible. Aborting.")
                break
            else:
                logger.model(f"Solver status code: {self._model_status}. Aborting.")
                break
            logger.model(f"Gurobi solver Iteration {iteration+1} in {time.time()-it_time} seconds")
            # Evaluate and add violated constraints
            c1_time = time.time()
            c1_constraints_added_per_iteration.append(self.evaluate_constraint_3c1())  # Internally updates count
            logger.model(f"Checking for violations and adding constraints to constraint c1 in iteration {iteration+1} in {time.time()-c1_time} seconds")
            c2_time = time.time()
            c2_constraints_added_per_iteration.append(self.evaluate_constraint_3c2())  # Internally updates count
            logger.model(f"Checking for violations and adding constraints to constraint c2 in iteration {iteration+1} in {time.time()-c2_time} seconds")

            if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.NONE:
            # Option 1: Completely ignore the inter-fractional constraints
                logger.model("Skipping inter-fractional homogeneity check (Method: NONE)")
                inter_constraints_added_per_iteration.append(0)
                inter_vars_added_per_iteration.append(0)
            else:
            # Option 2: Cutting-plane method
                inter_time = time.time()
                number_of_constraints_added_inter, number_of_vars_added_inter = self.evaluate_inter_fraction_homogeneity(solver_method=self._optimization_parameters.homogeneity_solver,
                                                     iteration=iteration)
                inter_constraints_added_per_iteration.append(number_of_constraints_added_inter)
                inter_vars_added_per_iteration.append(number_of_vars_added_inter)
                logger.model(f"Checking for violations and adding constraints to constraint inter in iteration {iteration+1} in {time.time()-inter_time} seconds")
            # Sum all three constraint types (rows only; every fraction is already included in each count).
            # Inter-fraction variables are tracked separately in inter_vars_added_per_iteration; they are
            # only ever added together with inter-fraction constraints, so the stopping test is unaffected.
            added_this_iter = (c1_constraints_added_per_iteration[-1] +
                               c2_constraints_added_per_iteration[-1] +
                               inter_constraints_added_per_iteration[-1])

            total_constraints_added += added_this_iter

            if self._model_status == GRB.OPTIMAL:
                objective_value_per_iteration.append(self._model.ObjVal)
            else:
                objective_value_per_iteration.append(None)

            if self._model_status == GRB.OPTIMAL:
                logger.model(
                    f"Iteration {iteration + 1}: {added_this_iter} constraints added. Objective value: {self._model.ObjVal}")
            else:
                logger.warning(
                    f"Iteration {iteration + 1}: {added_this_iter} constraints added. Objective value not available.")

            # Stop if no new constraints were added
            if added_this_iter == 0:
                found_feasible_solution = True
                logger.model("No more violated constraints found. Terminating row generation.")
                break
            logger.model(f"Iteration {iteration + 1} solved in: {time.time()-it_time} seconds")
            iteration += 1

        # Final solve to finalize solution
        logger.model("Final solve with all constraints...")
        self._model.optimize()
        self._model_status = self._model.Status

        if self._model_status == GRB.OPTIMAL:
            logger.model("Row generation: Optimal solution found.")
            if self._debug:
                self._model.write(
                    f"results/mu_F_{self._optimization_parameters.mu_F}_mu_{self._optimization_parameters.mu}_H3_debug/{self._folder_name}/debug_rowgen_model.sol")
            else:
                self._model.write(
                    f"results/mu_F_{self._optimization_parameters.mu_F}_mu_{self._optimization_parameters.mu}_H3/{self._folder_name}/rowgen_model.sol")
        elif self._model_status == GRB.INFEASIBLE:
            logger.model("Row generation model is infeasible. Computing IIS...")
            self._model.computeIIS()
            if self._debug:
                self._model.write(
                    f"results/mu_F_{self._optimization_parameters.mu_F}_mu_{self._optimization_parameters.mu}_H3_debug/{self._folder_name}/debug_rowgen_model.ilp")
            else:
                self._model.write(
                    f"results/mu_F_{self._optimization_parameters.mu_F}_mu_{self._optimization_parameters.mu}_H3/{self._folder_name}/rowgen_model.ilp")
        else:
            logger.model(f"Solver ended with status code: {self._model_status}")

        self._solver_time = time.time() - start_time

        # UPDATED: Return the new tracking list as well
        return (found_feasible_solution, total_constraints_added, objective_value_per_iteration,
                c1_constraints_added_per_iteration, c2_constraints_added_per_iteration,
                inter_constraints_added_per_iteration, inter_vars_added_per_iteration)
    def get_solution(self) -> dict[str, np.ndarray] | None:
        """
        Returns the solution (one dose vector per group and fraction).
        """
        if self._model_status == GRB.OPTIMAL:
            solution = {"beamlet_intensities": self._x.X}
            groups = [("tumor", self._dose_tumor_voxels)] + [(f"organ{k}", dose) for k, dose, *_ in self._organs()]
            for f in range(self._N):
                for label, dose in groups:
                    solution[f"{label}_voxels_bio-adjusted_dosages_fraction_{f + 1}"] = dose[f].X
            solution["d_underbar_F"] = self._d_underbar_F.X
            solution["d_underbar"] = self._d_underbar.X
            return solution