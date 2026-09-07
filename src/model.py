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
        self._N = self._optimization_parameters.N  # N is the number of fractions (this implementation supports only N=2)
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

        if self._debug:
            self._indices = np.arange(self._debug_n, dtype=int)
            self._voxels_already_considered_c1 = {f"{v}": (np.array([], dtype=int), np.array([], dtype=int)) for v in
                                                  range(self._debug_n)}
            self._voxels_already_considered_c2 = {f"{v}": (np.array([], dtype=int), np.array([], dtype=int)) for v in
                                                  range(self._debug_n)}
            if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.DUAL_EMBEDDING:
                self._voxels_already_considered_inter = {f"{v}": np.array([], dtype=int) for v in
                                                  range(self._debug_n)}
            else:
                self._voxels_already_considered_inter = None
        else:
            self._indices = np.arange(self._T, dtype=int)
            self._voxels_already_considered_c1 = {f"{v}": (np.array([], dtype=int), np.array([], dtype=int)) for v in
                                                  range(self._T)}
            self._voxels_already_considered_c2 = {f"{v}": (np.array([], dtype=int), np.array([], dtype=int)) for v in
                                                  range(self._T)}
            if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.DUAL_EMBEDDING:
                self._voxels_already_considered_inter = {f"{v}": np.array([], dtype=int) for v in
                                                  range(self._T)}
            else:
                self._voxels_already_considered_inter = None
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
        Initializes fractional dose constraints.
        """
        # We start with tumor voxels
        if self._debug:
            I_tumor = -1 * eye(self._debug_n)
            D_tumor_sparse = csc_matrix(self._D[:self._debug_n])
        else:
            I_tumor = -1 * eye(self._T)
            D_tumor_sparse = csc_matrix(self._D[:self._T])
        blocks = [I_tumor, D_tumor_sparse]

        A_tumor = hstack(blocks, format="csc")

        tumor_var_list_1 = self._dose_tumor_voxels[0].tolist() + self._x[0].tolist()
        y_tumor_1 = gp.MVar.fromlist(tumor_var_list_1)
        tumor_var_list_2 = self._dose_tumor_voxels[1].tolist() + self._x[1].tolist()
        y_tumor_2 = gp.MVar.fromlist(tumor_var_list_2)

        if self._debug:
            self._model.addMConstr(A_tumor, y_tumor_1, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_tumor_1")
            self._model.addMConstr(A_tumor, y_tumor_2, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_tumor_2")
        else:
            self._model.addMConstr(A_tumor, y_tumor_1, GRB.EQUAL, np.zeros(self._T),
                                   name="fractional_dose_constraint_tumor_1")
            self._model.addMConstr(A_tumor, y_tumor_2, GRB.EQUAL, np.zeros(self._T),
                                   name="fractional_dose_constraint_tumor_2")

        # Now we do the same for healthy voxels in organ 1
        if self._debug:
            I_healthy_organ_1 = -1 * eye(self._debug_n)
            D_healthy_organ_1_sparse = csc_matrix(self._D[self._T:self._T + self._debug_n])
        else:
            I_healthy_organ_1 = -1 * eye(self._H_1)
            D_healthy_organ_1_sparse = csc_matrix(self._D[self._T:self._T + self._H_1])
        blocks = [I_healthy_organ_1, D_healthy_organ_1_sparse]

        A_healthy_organ_1 = hstack(blocks, format="csc")

        healthy_organ_1_var_list_1 = self._dose_healthy_voxels_organ_1[0].tolist() + self._x[0].tolist()
        y_healthy_organ_1_1 = gp.MVar.fromlist(healthy_organ_1_var_list_1)
        healthy_organ_1_var_list_2 = self._dose_healthy_voxels_organ_1[1].tolist() + self._x[1].tolist()
        y_healthy_organ_1_2 = gp.MVar.fromlist(healthy_organ_1_var_list_2)

        if self._debug:
            self._model.addMConstr(A_healthy_organ_1, y_healthy_organ_1_1, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_healthy_organ_1_1")
            self._model.addMConstr(A_healthy_organ_1, y_healthy_organ_1_2, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_healthy_organ_1_2")
        else:
            self._model.addMConstr(A_healthy_organ_1, y_healthy_organ_1_1, GRB.EQUAL, np.zeros(self._H_1),
                                   name="fractional_dose_constraint_healthy_organ_1_1")
            self._model.addMConstr(A_healthy_organ_1, y_healthy_organ_1_2, GRB.EQUAL, np.zeros(self._H_1),
                                   name="fractional_dose_constraint_healthy_organ_1_2")

        # Now we do the same for healthy voxels in organ 2
        if self._debug:
            I_healthy_organ_2 = -1 * eye(self._debug_n)
            D_healthy_organ_2_sparse = csc_matrix(self._D[self._T + self._H_1:self._T + self._H_1 + self._debug_n])
            blocks = [I_healthy_organ_2, D_healthy_organ_2_sparse]
        else:
            I_healthy_organ_2 = -1 * eye(self._H_2)
            D_healthy_organ_2_sparse = csc_matrix(self._D[self._T + self._H_1:self._T + self._H_1 + self._H_2])
            blocks = [I_healthy_organ_2, D_healthy_organ_2_sparse]

        A_healthy_organ_2 = hstack(blocks, format="csc")

        healthy_organ_2_var_list_1 = self._dose_healthy_voxels_organ_2[0].tolist() + self._x[0].tolist()
        y_healthy_organ_2_1 = gp.MVar.fromlist(healthy_organ_2_var_list_1)
        healthy_organ_2_var_list_2 = self._dose_healthy_voxels_organ_2[1].tolist() + self._x[1].tolist()
        y_healthy_organ_2_2 = gp.MVar.fromlist(healthy_organ_2_var_list_2)

        if self._debug:
            self._model.addMConstr(A_healthy_organ_2, y_healthy_organ_2_1, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_healthy_organ_2_1")
            self._model.addMConstr(A_healthy_organ_2, y_healthy_organ_2_2, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_healthy_organ_2_2")
        else:
            self._model.addMConstr(A_healthy_organ_2, y_healthy_organ_2_1, GRB.EQUAL, np.zeros(self._H_2),
                                   name="fractional_dose_constraint_healthy_organ_2_1")
            self._model.addMConstr(A_healthy_organ_2, y_healthy_organ_2_2, GRB.EQUAL, np.zeros(self._H_2),
                                   name="fractional_dose_constraint_healthy_organ_2_2")
        # now we do the same for healthy voxels in organ 3
        if self._debug:
            I_healthy_organ_3 = -1 * eye(self._debug_n)
            D_healthy_organ_3_sparse = csc_matrix(
                self._D[self._T + self._H_1 + self._H_2:self._T + self._H_1 + self._H_2 + self._debug_n])
            blocks = [I_healthy_organ_3, D_healthy_organ_3_sparse]
        else:
            I_healthy_organ_3 = -1 * eye(self._H_3)
            D_healthy_organ_3_sparse = csc_matrix(
                self._D[self._T + self._H_1 + self._H_2:self._T + self._H_1 + self._H_2 + self._H_3])
            blocks = [I_healthy_organ_3, D_healthy_organ_3_sparse]

        A_healthy_organ_3 = hstack(blocks, format="csc")
        healthy_organ_3_var_list_1 = self._dose_healthy_voxels_organ_3[0].tolist() + self._x[0].tolist()
        y_healthy_organ_3_1 = gp.MVar.fromlist(healthy_organ_3_var_list_1)
        healthy_organ_3_var_list_2 = self._dose_healthy_voxels_organ_3[1].tolist() + self._x[1].tolist()
        y_healthy_organ_3_2 = gp.MVar.fromlist(healthy_organ_3_var_list_2)
        if self._debug:
            self._model.addMConstr(A_healthy_organ_3, y_healthy_organ_3_1, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_healthy_organ_3_1")
            self._model.addMConstr(A_healthy_organ_3, y_healthy_organ_3_2, GRB.EQUAL, np.zeros(self._debug_n),
                                   name="fractional_dose_constraint_healthy_organ_3_2")
        else:
            self._model.addMConstr(A_healthy_organ_3, y_healthy_organ_3_1, GRB.EQUAL, np.zeros(self._H_3),
                                   name="fractional_dose_constraint_healthy_organ_3_1")
            self._model.addMConstr(A_healthy_organ_3, y_healthy_organ_3_2, GRB.EQUAL, np.zeros(self._H_3),
                                   name="fractional_dose_constraint_healthy_organ_3_2")

    def initialize_constraint_3b(self):
        """
        Initializes the constraint 3b for both fractions independently.
        """
        if self._debug:
            A1_col = -1 * csc_matrix(np.ones((self._debug_n, 1)))

            # Matrix for Fraction 1
            A2_frac1 = csc_matrix(np.diag(self._preprocessor.phi_underbar_1[:self._debug_n]))
            A_1 = hstack([A1_col, A2_frac1], format="csc")

            # Matrix for Fraction 2
            A2_frac2 = csc_matrix(np.diag(self._preprocessor.phi_underbar_2[:self._debug_n]))
            A_2 = hstack([A1_col, A2_frac2], format="csc")

        else:
            A1_col = -1 * csc_matrix(np.ones((self._T, 1)))

            # Matrix for Fraction 1
            A2_frac1 = csc_matrix(np.diag(self._preprocessor.phi_underbar_1))
            A_1 = hstack([A1_col, A2_frac1], format="csc")

            # Matrix for Fraction 2
            A2_frac2 = csc_matrix(np.diag(self._preprocessor.phi_underbar_2))
            A_2 = hstack([A1_col, A2_frac2], format="csc")

        # Define variables for both fractions
        var_list_1 = [self._d_underbar_F] + self._dose_tumor_voxels[0].tolist()
        y_1 = gp.MVar.fromlist(var_list_1)

        var_list_2 = [self._d_underbar_F] + self._dose_tumor_voxels[1].tolist()
        y_2 = gp.MVar.fromlist(var_list_2)

        # Add constraints using the respective matrices
        if self._debug:
            self._model.addMConstr(A_1, y_1, GRB.GREATER_EQUAL, np.zeros(self._debug_n), name="constraint_3b_1")
            self._model.addMConstr(A_2, y_2, GRB.GREATER_EQUAL, np.zeros(self._debug_n), name="constraint_3b_2")
        else:
            self._model.addMConstr(A_1, y_1, GRB.GREATER_EQUAL, np.zeros(self._T), name="constraint_3b_1")
            self._model.addMConstr(A_2, y_2, GRB.GREATER_EQUAL, np.zeros(self._T), name="constraint_3b_2")

    def initialize_constraint_3c1(self):
        """
        Initializes the constraint 3c1.
        """
        if self._debug:
            logger.model(f"Building constraint 3c1 for {self._debug_n} tumor voxels...")
        else:
            logger.model(f"Building constraint 3c1 for {self._T} tumor voxels...")

        if self._debug:
            for v in range(self._debug_n):
                if v%1000 ==0:
                    logger.model(f"Constraint 3c1 progress: {v}/{self._debug_n} voxels processed")
                indices = np.concatenate((np.array([v]), self._indices))
                # ======== Fraction 1 =========
                A1 = self._preprocessor.phi_bar_1[v] * csc_matrix(np.ones((self._debug_n, 1)))
                A2 = -self._mu_F * diags(self._preprocessor.M_3c1_1[:, v][:self._debug_n].toarray().flatten())

                blocks = [A1, A2]
                A = hstack(blocks, format="csc")

                y_1 = self._dose_tumor_voxels[0][indices]

                self._model.addMConstr(A, y_1, GRB.LESS_EQUAL, np.zeros(self._debug_n), name=f"constraint_3c1_1_{v}")

                # ======== Fraction 2 =========
                B1 = self._preprocessor.phi_bar_2[v] * csc_matrix(np.ones((self._debug_n, 1)))
                B2 = -self._mu_F * diags(self._preprocessor.M_3c1_2[:, v][:self._debug_n].toarray().flatten())

                blocks = [B1, B2]
                B = hstack(blocks, format="csc")

                y_2 = self._dose_tumor_voxels[1][indices]

                self._model.addMConstr(B, y_2, GRB.LESS_EQUAL, np.zeros(self._debug_n), name=f"constraint_3c1_2_{v}")
            logger.model("Constraint 3c1 completed.")

        else:

            for v in range(self._T):
                if v % 1000 == 0:  # Log progress every 100 voxels
                    logger.model(f"Constraint 3c1 progress: {v}/{self._T} voxels processed")
                indices = np.concatenate((np.array([v]), self._indices))
                # ======== Fraction 1 =========
                A1 = self._preprocessor.phi_bar_1[v] * csc_matrix(np.ones((self._T, 1)))
                A2 = -self._mu_F * diags(self._preprocessor.M_3c1_1[:, v].toarray().flatten())

                blocks = [A1, A2]
                A = hstack(blocks, format="csc")

                y_1 = self._dose_tumor_voxels[0][indices]

                self._model.addMConstr(A, y_1, GRB.LESS_EQUAL, np.zeros(self._T), name=f"constraint_3c1_1_{v}")

                # ======== Fraction 2 =========
                B1 = self._preprocessor.phi_bar_2[v] * csc_matrix(np.ones((self._T, 1)))
                B2 = -self._mu_F * diags(self._preprocessor.M_3c1_2[:, v].toarray().flatten())

                blocks = [B1, B2]
                B = hstack(blocks, format="csc")

                y_2 = self._dose_tumor_voxels[1][indices]

                self._model.addMConstr(B, y_2, GRB.LESS_EQUAL, np.zeros(self._T), name=f"constraint_3c1_2_{v}")
            logger.model("Constraint 3c1 completed.")

    def initialize_constraint_3c2(self):
        """
        Initializes the constraint 3c2.
        """
        if self._debug:
            logger.model(f"Building constraint 3c2 for {self._debug_n} tumor voxels...")
        else:
            logger.model(f"Building constraint 3c2 for {self._T} tumor voxels...")

        if self._debug:
            for v in range(self._debug_n):
                logger.model(f"Constraint 3c2 progress: {v}/{self._debug_n} voxels processed")
                indices = np.concatenate((np.array([v]), self._indices))
                # ======== Fraction 1 =========
                A1 = self._preprocessor.M_3c2_1[:, v][:self._debug_n]
                A2 = -self._mu_F * diags(self._preprocessor.phi_bar_1[:self._debug_n])

                blocks = [A1, A2]
                A = hstack(blocks, format="csc")

                y_1 = self._dose_tumor_voxels[0][indices]

                self._model.addMConstr(A, y_1, GRB.LESS_EQUAL, np.zeros(self._debug_n), name=f"constraint_3c2_1_{v}")

                # ======== Fraction 2 =========
                B1 = self._preprocessor.M_3c2_2[:, v][:self._debug_n]
                B2 = -self._mu_F * diags(self._preprocessor.phi_bar_2[:self._debug_n])

                blocks = [B1, B2]
                B = hstack(blocks, format="csc")

                y_2 = self._dose_tumor_voxels[1][indices]

                self._model.addMConstr(B, y_2, GRB.LESS_EQUAL, np.zeros(self._debug_n), name=f"constraint_3c2_2_{v}")
            logger.model("Constraint 3c2 completed.")
        else:
            for v in range(self._T):
                if v % 1000 == 0:  # Log progress every 1000 voxels
                    logger.model(f"Constraint 3c2 progress: {v}/{self._T} voxels processed")
                indices = np.concatenate((np.array([v]), self._indices))
                # ======== Fraction 1 =========
                A1 = self._preprocessor.M_3c2_1[:, v]
                A2 = -self._mu_F * diags(self._preprocessor.phi_bar_1)

                blocks = [A1, A2]
                A = hstack(blocks, format="csc")

                y_1 = self._dose_tumor_voxels[0][indices]

                self._model.addMConstr(A, y_1, GRB.LESS_EQUAL, np.zeros(self._T), name=f"constraint_3c2_1_{v}")

                # ======== Fraction 2 =========
                B1 = self._preprocessor.M_3c2_2[:, v]
                B2 = -self._mu_F * diags(self._preprocessor.phi_bar_2)

                blocks = [B1, B2]
                B = hstack(blocks, format="csc")

                y_2 = self._dose_tumor_voxels[1][indices]

                self._model.addMConstr(B, y_2, GRB.LESS_EQUAL, np.zeros(self._T), name=f"constraint_3c2_2_{v}")
            logger.model("Constraint 3c2 completed.")

    def initialize_constraint_3d(self):
        """
        Initializes the constraint 3d.
        """
        if self._debug:
            A1 = -1 * csc_matrix(np.ones((self._debug_n, 1)))
            A2 = diags(self._preprocessor.phi_underbar_1[:self._debug_n])
            A3 = diags(self._preprocessor.phi_underbar_2[:self._debug_n])
            blocks = [A1, A2, A3]
        else:
            A1 = -1 * csc_matrix(np.ones((self._T, 1)))
            A2 = diags(self._preprocessor.phi_underbar_1)
            A3 = diags(self._preprocessor.phi_underbar_2)
            blocks = [A1, A2, A3]
        A = hstack(blocks, format="csc")

        var_list = [self._d_underbar] + self._dose_tumor_voxels[0].tolist() + self._dose_tumor_voxels[1].tolist()
        y = gp.MVar.fromlist(var_list)

        if self._debug:
            self._model.addMConstr(A, y, GRB.GREATER_EQUAL, np.zeros(self._debug_n), name="constraint_3d")
        else:
            self._model.addMConstr(A, y, GRB.GREATER_EQUAL, np.zeros(self._T), name="constraint_3d")

    def initialize_constraint_3e(self):
        """
        Initializes the constraint 3e.
        """
        if self._debug:
            A_organ_1 = eye(self._debug_n)
            A_organ_2 = eye(self._debug_n)
            A_organ_3 = eye(self._debug_n)
        else:
            A_organ_1 = eye(self._H_1)
            A_organ_2 = eye(self._H_2)
            A_organ_3 = eye(self._H_3)

        # ======== Organ 1 =========
        y_1 = self._dose_healthy_voxels_organ_1[0]
        y_2 = self._dose_healthy_voxels_organ_1[1]

        if self._debug:
            self._model.addMConstr(A_organ_1, y_1, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_1 * np.ones(self._debug_n),
                                   name="constraint_3e_1")
            self._model.addMConstr(A_organ_1, y_2, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_1 * np.ones(self._debug_n),
                                   name="constraint_3e_2")
        else:
            self._model.addMConstr(A_organ_1, y_1, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_1 * np.ones(self._H_1),
                                   name="constraint_3e_1")
            self._model.addMConstr(A_organ_1, y_2, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_1 * np.ones(self._H_1),
                                   name="constraint_3e_2")

        # ======== Organ 2 =========
        z_1 = self._dose_healthy_voxels_organ_2[0]
        z_2 = self._dose_healthy_voxels_organ_2[1]

        if self._debug:
            self._model.addMConstr(A_organ_2, z_1, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_2 * np.ones(self._debug_n),
                                   name="constraint_3e_3")
            self._model.addMConstr(A_organ_2, z_2, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_2 * np.ones(self._debug_n),
                                   name="constraint_3e_4")
        else:
            self._model.addMConstr(A_organ_2, z_1, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_2 * np.ones(self._H_2),
                                   name="constraint_3e_3")
            self._model.addMConstr(A_organ_2, z_2, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_2 * np.ones(self._H_2),
                                   name="constraint_3e_4")
        # ======== Organ 3 =========
        w_1 = self._dose_healthy_voxels_organ_3[0]
        w_2 = self._dose_healthy_voxels_organ_3[1]

        if self._debug:
            self._model.addMConstr(A_organ_3, w_1, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_3 * np.ones(self._debug_n),
                                   name="constraint_3e_5")
            self._model.addMConstr(A_organ_3, w_2, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_3 * np.ones(self._debug_n),
                                   name="constraint_3e_6")
        else:
            self._model.addMConstr(A_organ_3, w_1, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_3 * np.ones(self._H_3),
                                   name="constraint_3e_5")
            self._model.addMConstr(A_organ_3, w_2, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_F_organ_3 * np.ones(self._H_3),
                                   name="constraint_3e_6")

    def initialize_constraint_3f(self):
        """
        Initializes the constraint 3f.
        """
        if self._debug:
            I_organ_1 = eye(self._debug_n)
            I_organ_2 = eye(self._debug_n)
            I_organ_3 = eye(self._debug_n)
        else:
            I_organ_1 = eye(self._H_1)
            I_organ_2 = eye(self._H_2)
            I_organ_3 = eye(self._H_3)

        A_organ_1 = hstack([I_organ_1, I_organ_1], format="csc")
        A_organ_2 = hstack([I_organ_2, I_organ_2], format="csc")
        A_organ_3 = hstack([I_organ_3, I_organ_3], format="csc")

        # ======== Organ 1 =========
        y = self._dose_healthy_voxels_organ_1[0].tolist() + self._dose_healthy_voxels_organ_1[1].tolist()

        if self._debug:
            self._model.addMConstr(A_organ_1, y, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_organ_1 * np.ones(self._debug_n),
                                   name="constraint_3f_1")
        else:
            self._model.addMConstr(A_organ_1, y, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_organ_1 * np.ones(self._H_1),
                                   name="constraint_3f_1")

        # ======== Organ 2 =========
        z = self._dose_healthy_voxels_organ_2[0].tolist() + self._dose_healthy_voxels_organ_2[1].tolist()

        if self._debug:
            self._model.addMConstr(A_organ_2, z, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_organ_2 * np.ones(self._debug_n),
                                   name="constraint_3f_2")
        else:
            self._model.addMConstr(A_organ_2, z, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_organ_2 * np.ones(self._H_2),
                                   name="constraint_3f_2")
        # ======== Organ 3 =========
        w = self._dose_healthy_voxels_organ_3[0].tolist() + self._dose_healthy_voxels_organ_3[1].tolist()

        if self._debug:
            self._model.addMConstr(A_organ_3, w, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_organ_3 * np.ones(self._debug_n),
                                   name="constraint_3f_3")
        else:
            self._model.addMConstr(A_organ_3, w, GRB.LESS_EQUAL,
                                   self._optimization_parameters.d_bar_organ_3 * np.ones(self._H_3),
                                   name="constraint_3f_3")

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

    def evaluate_constraint_3c1(self) -> int:
        """
        Given the current solution, evaluates it and adds the most violated constraints to the model.
        """
        number_of_constraints_added = 0
        tol = 1e-6  # Tolerance to prevent infinite loops from floating-point inaccuracies

        if self._debug:
            logger.model(f"Building constraint 3c1 for {self._debug_n} tumor voxels...")
            iterable_range = range(self._debug_n)
        else:
            logger.model(f"Building constraint 3c1 for {self._T} tumor voxels...")
            iterable_range = range(self._T)

        for v in iterable_range:
            if not self._debug and v % 1000 == 0:
                logger.model(f"Constraint 3c1 progress: {v}/{self._T} voxels processed")
            elif self._debug and v % 1000 == 0:
                logger.model(f"Constraint 3c1 progress: {v}/{self._debug_n} voxels processed")

            v1_old, v2_old = self._voxels_already_considered_c1[f"{v}"]

            # ======== Fraction 1 =========
            indices_to_consider_1 = np.setdiff1d(self._indices, v1_old)
            k1 = indices_to_consider_1.shape[0]
            A1 = self._preprocessor.phi_bar_1[v] * csc_matrix(np.ones((k1, 1)))
            A2 = -self._mu_F * diags(self._preprocessor.M_3c1_1[indices_to_consider_1, v].toarray().flatten())

            blocks = [A1, A2]
            A = hstack(blocks, format="csc")

            indices = np.concatenate((np.array([v]), indices_to_consider_1))
            y_1 = self._dose_tumor_voxels[0][indices]
            y_1_value = y_1.X

            constraint_lhs_1 = (A @ y_1_value).flatten()  # constraint lhs

            mask_1 = constraint_lhs_1 > tol  # mask of positive constraint lhs
            violated_indices_1 = np.where(mask_1)[0]
            violated_lhs_1 = constraint_lhs_1[violated_indices_1]

            l_1 = min(self._n_most_violated_constraints, violated_lhs_1.shape[0])
            top_l_indices_1 = np.argsort(violated_lhs_1)[-l_1:]
            most_violated_indices_1 = violated_indices_1[top_l_indices_1]

            # FIX: Only mark the specific constraints we actually added to the model
            v1_new = np.concatenate((v1_old, indices_to_consider_1[most_violated_indices_1]))

            r_1 = most_violated_indices_1.shape[0]

            if r_1 > 0:
                number_of_constraints_added += r_1
                self._model.addMConstr(A[most_violated_indices_1], y_1, GRB.LESS_EQUAL, np.zeros(r_1),
                                       name=f"constraint_3c1_1_{v}")

            # ======== Fraction 2 =========
            indices_to_consider_2 = np.setdiff1d(self._indices, v2_old)
            k2 = indices_to_consider_2.shape[0]
            B1 = self._preprocessor.phi_bar_2[v] * csc_matrix(np.ones((k2, 1)))
            B2 = -self._mu_F * diags(self._preprocessor.M_3c1_2[indices_to_consider_2, v].toarray().flatten())

            blocks = [B1, B2]
            B = hstack(blocks, format="csc")

            indices = np.concatenate((np.array([v]), indices_to_consider_2))
            y_2 = self._dose_tumor_voxels[1][indices]
            y_2_value = y_2.X

            constraint_lhs_2 = (B @ y_2_value).flatten()  # constraint lhs

            mask_2 = constraint_lhs_2 > tol  # mask of positive constraint lhs
            violated_indices_2 = np.where(mask_2)[0]
            violated_lhs_2 = constraint_lhs_2[violated_indices_2]

            l_2 = min(self._n_most_violated_constraints, violated_lhs_2.shape[0])
            top_l_indices_2 = np.argsort(violated_lhs_2)[-l_2:]
            most_violated_indices_2 = violated_indices_2[top_l_indices_2]

            # FIX: Only mark the specific constraints we actually added to the model
            v2_new = np.concatenate((v2_old, indices_to_consider_2[most_violated_indices_2]))

            r_2 = most_violated_indices_2.shape[0]

            if r_2 > 0:
                number_of_constraints_added += r_2
                self._model.addMConstr(B[most_violated_indices_2], y_2, GRB.LESS_EQUAL, np.zeros(r_2),
                                       name=f"constraint_3c1_2_{v}")

            self._voxels_already_considered_c1[f"{v}"] = (v1_new, v2_new)

        logger.model("Constraint 3c1 completed.")
        return number_of_constraints_added

    def evaluate_constraint_3c2(self) -> int:
        """
        Initializes the constraint 3c2.
        """
        number_of_constraints_added = 0
        tol = 1e-6  # Tolerance to prevent infinite loops from floating-point inaccuracies

        if self._debug:
            logger.model(f"Building constraint 3c2 for {self._debug_n} tumor voxels...")
            iterable_range = range(self._debug_n)
        else:
            logger.model(f"Building constraint 3c2 for {self._T} tumor voxels...")
            iterable_range = range(self._T)

        for v in iterable_range:
            if not self._debug and v % 1000 == 0:
                logger.model(f"Constraint 3c2 progress: {v}/{self._T} voxels processed")
            elif self._debug and v % 1000 == 0:
                logger.model(f"Constraint 3c2 progress: {v}/{self._debug_n} voxels processed")

            v1_old, v2_old = self._voxels_already_considered_c2[f"{v}"]

            # ======== Fraction 1 =========
            indices_to_consider_1 = np.setdiff1d(self._indices, v1_old)
            A1 = self._preprocessor.M_3c2_1[indices_to_consider_1, v]
            A2 = -self._mu_F * diags(self._preprocessor.phi_bar_1[indices_to_consider_1])

            blocks = [A1, A2]
            A = hstack(blocks, format="csc")

            indices = np.concatenate((np.array([v]), indices_to_consider_1))
            y_1 = self._dose_tumor_voxels[0][indices]
            y_1_value = y_1.X

            constraint_lhs_1 = (A @ y_1_value).flatten()  # constraint lhs

            mask_1 = constraint_lhs_1 > tol  # mask of positive constraint lhs
            violated_indices_1 = np.where(mask_1)[0]
            violated_lhs_1 = constraint_lhs_1[violated_indices_1]

            l_1 = min(self._optimization_parameters.n_most_violated_constraints, violated_lhs_1.shape[0])
            top_l_indices_1 = np.argsort(violated_lhs_1)[-l_1:]
            most_violated_indices_1 = violated_indices_1[top_l_indices_1]

            # FIX: Only mark the specific constraints we actually added to the model
            v1_new = np.concatenate((v1_old, indices_to_consider_1[most_violated_indices_1]))

            r_1 = most_violated_indices_1.shape[0]

            if r_1 > 0:
                number_of_constraints_added += r_1
                self._model.addMConstr(A[most_violated_indices_1], y_1, GRB.LESS_EQUAL, np.zeros(r_1),
                                       name=f"constraint_3c2_1_{v}")

            # ======== Fraction 2 =========
            indices_to_consider_2 = np.setdiff1d(self._indices, v2_old)
            B1 = self._preprocessor.M_3c2_2[indices_to_consider_2, v]
            B2 = -self._mu_F * diags(self._preprocessor.phi_bar_2[indices_to_consider_2])

            blocks = [B1, B2]
            B = hstack(blocks, format="csc")

            indices = np.concatenate((np.array([v]), indices_to_consider_2))
            y_2 = self._dose_tumor_voxels[1][indices]
            y_2_value = y_2.X

            constraint_lhs_2 = (B @ y_2_value).flatten()  # constraint lhs

            mask_2 = constraint_lhs_2 > tol  # mask of positive constraint lhs
            violated_indices_2 = np.where(mask_2)[0]
            violated_lhs_2 = constraint_lhs_2[violated_indices_2]

            l_2 = min(self._optimization_parameters.n_most_violated_constraints, violated_lhs_2.shape[0])
            top_l_indices_2 = np.argsort(violated_lhs_2)[-l_2:]
            most_violated_indices_2 = violated_indices_2[top_l_indices_2]

            # FIX: Only mark the specific constraints we actually added to the model
            v2_new = np.concatenate((v2_old, indices_to_consider_2[most_violated_indices_2]))

            r_2 = most_violated_indices_2.shape[0]

            if r_2 > 0:
                number_of_constraints_added += r_2
                self._model.addMConstr(B[most_violated_indices_2], y_2, GRB.LESS_EQUAL, np.zeros(r_2),
                                       name=f"constraint_3c2_2_{v}")

            self._voxels_already_considered_c2[f"{v}"] = (v1_new, v2_new)

        logger.model("Constraint 3c2 completed.")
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
        N = self._N  # Hardcoded for 2 fractions; update if your model is dynamic

        master_env = self._env
        master_env.setParam('OutputFlag', 0)

        # Determine the set of voxels to iterate over
        if self._debug:
            logger.model(f"Evaluating inter-fractional homogeneity for {self._debug_n} debug voxels...")
            iterable_range = range(self._debug_n)
        else:
            logger.model(f"Evaluating inter-fractional homogeneity for {self._T} voxels...")
            iterable_range = range(self._T)

        all_voxels_list = list(iterable_range)

        # 1. Extract Gurobi solution values into pure NumPy arrays
        # This is critical for parallel safety and avoids Gurobi pickling errors
        d_1_val = np.array(self._dose_tumor_voxels[0].X, dtype=float).flatten()
        d_2_val = np.array(self._dose_tumor_voxels[1].X, dtype=float).flatten()

        phi_bar_1 = self._preprocessor.phi_bar_1
        phi_bar_2 = self._preprocessor.phi_bar_2
        phi_underbar_1 = self._preprocessor.phi_underbar_1
        phi_underbar_2 = self._preprocessor.phi_underbar_2
        gamma_matrix = self._preprocessor.gamma_matrix
        sigma = self._projection_parameters.sigma

        # Determine core count (defaulting to 10 if OMP_NUM_THREADS is not set)
        num_cores = int(os.environ.get("OMP_NUM_THREADS", 8))

        
        # Each worker returns up to 10 violations for its specific voxel 'v'
        if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.ROW_GENERATION:
            parallel_results = Parallel(n_jobs=num_cores, backend="loky")(
                delayed(check_inter_homogeneity_worker)(
                    v, all_voxels_list, d_1_val, d_2_val,
                    phi_bar_1, phi_bar_2, phi_underbar_1, phi_underbar_2,
                    gamma_matrix, sigma, mu, N, tol,
                    None,max_per_voxel, self._A, self._edges  # This ensures the 10-per-voxel limit
                ) for v in tqdm(all_voxels_list, desc="Checking MCF Violations")
            )

            # Flatten the list of lists. This now contains the top violations for EVERY voxel.
            top_violations = [violation for v_list in parallel_results for violation in v_list]
            # We re-solve the MCF subproblems ONLY for the violations we are actually adding
            # to extract the dual variables (phi_star) needed to build the linear cut.
            for val, v, u in top_violations:
                d_v = np.array([d_1_val[v], d_2_val[v]])
                d_u = np.array([d_1_val[u], d_2_val[u]])
                phi_bar_v_arr = np.array([phi_bar_1[v], phi_bar_2[v]])
                phi_underbar_v_arr = np.array([phi_underbar_1[v], phi_underbar_2[v]])
                phi_bar_u_arr = np.array([phi_bar_1[u], phi_bar_2[u]])
                phi_underbar_u_arr = np.array([phi_underbar_1[u], phi_underbar_2[u]])
                gamma_vu = gamma_matrix[v, u]
                # Re-solve WITH extraction turned on using the master Gurobi environment
                _, phi_v_star, phi_u_star = solve_adversarial_mcf(
                    d_v=d_v, d_u=d_u, mu=mu, N=N, gamma_vu=gamma_vu, sigma=sigma,
                    phi_bar_v=phi_bar_v_arr, phi_underbar_v=phi_underbar_v_arr,
                    phi_bar_u=phi_bar_u_arr, phi_underbar_u=phi_underbar_u_arr,
                    A= self._A, edges = self._edges,env=master_env, extract_primal=True
                )

                # Construct the robust cut: sum(phi_v * d_v) - mu * sum(phi_u * d_u) <= 0
                term_v_f1 = phi_v_star[0] * self._dose_tumor_voxels[0][v]
                term_v_f2 = phi_v_star[1] * self._dose_tumor_voxels[1][v]
                term_u_f1 = mu * phi_u_star[0] * self._dose_tumor_voxels[0][u]
                term_u_f2 = mu * phi_u_star[1] * self._dose_tumor_voxels[1][u]

                lhs = term_v_f1 + term_v_f2 - term_u_f1 - term_u_f2

                # Add the cut to the master problem
                self._model.addConstr(lhs <= 0, name=f"inter_frac_homogeneity_{v}_{u}")
                number_of_constraints_added += 1

        if self._optimization_parameters.homogeneity_solver == HomogeneitySolver.DUAL_EMBEDDING:
            parallel_results = Parallel(n_jobs=num_cores, backend="loky")(
                delayed(check_inter_homogeneity_worker)(
                    v, all_voxels_list, d_1_val, d_2_val,
                    phi_bar_1, phi_bar_2, phi_underbar_1, phi_underbar_2,
                    gamma_matrix, sigma, mu, N, tol,
                    self._voxels_already_considered_inter[f"{v}"], max_per_voxel, self._A, self._edges  # This ensures the 10-per-voxel limit
                ) for v in tqdm(all_voxels_list, desc="Checking MCF Violations")
            )
            all_violations = [violation for violations_for_v in parallel_results for violation in violations_for_v]

            # 3. Sort globally by the magnitude of the violation (the first element 'val'), highest first
            all_violations.sort(key=lambda item: item[0], reverse=True)

            # 4. Cut the list to the total maximum number of constraints you want to add this iteration
            total_limit = self._max_constraint_addition
            top_global_violations = all_violations[:total_limit]
            for val, v, u in top_global_violations:
                    # ====================================================================
                    # ADDED: You MUST extract the specific parameters for this (v, u) pair!
                    # ====================================================================
                    gamma_vu = gamma_matrix[v, u]
                    phi_bar_v_arr = np.array([phi_bar_1[v], phi_bar_2[v]])
                    phi_underbar_v_arr = np.array([phi_underbar_1[v], phi_underbar_2[v]])
                    phi_bar_u_arr = np.array([phi_bar_1[u], phi_bar_2[u]])
                    phi_underbar_u_arr = np.array([phi_underbar_1[u], phi_underbar_2[u]])
                    # ====================================================================

                    current_bad_voxels = self._voxels_already_considered_inter[f"{v}"]
                    self._voxels_already_considered_inter[f"{v}"] = np.append(current_bad_voxels, u)

                    # 2. Extract dose variables from the master model
                    d_v_vars = [self._dose_tumor_voxels[f][v] for f in range(N)]
                    d_u_vars = [self._dose_tumor_voxels[f][u] for f in range(N)]

                    # Convert the Python lists of Gurobi variables into NumPy arrays
                    d_v_arr = np.array(d_v_vars)
                    d_u_arr = np.array(d_u_vars)

                    # 3. Create the numeric cost vector c
                    # (Assumes create_c, edges, and A are defined in this scope)
                    c = create_c(phi_bar_v_arr, phi_underbar_v_arr,
                                 phi_bar_u_arr, phi_underbar_u_arr,
                                 gamma_vu, sigma, N, self._edges)

                    # 4. Define all flow variables in ONE shot using MVar
                    num_edges = len(self._edges)
                    z = self._model.addMVar(shape=num_edges, lb=0.0, vtype=GRB.CONTINUOUS, name=f"z_{v}_{u}")

                    # 5. Create the Left-Hand Side Expression (A * z)
                    lhs = self._A @ z

                    # 6. Create the Right-Hand Side Vector
                    # Stacks the v-node supplies and u-node supplies into a single 2N array
                    rhs = np.concatenate([d_v_arr, -mu * d_u_arr])

                    # 7. ADD ALL FLOW CONSTRAINTS (Vectorized)
                    self._model.addConstrs(
                        (lhs[i] == rhs[i] for i in range(2 * N)),
                        name=f"cons_flow_{v}_{u}")
                    # 8. ADD THE MASTER SAFETY CONSTRAINT
                    # The dot product creates the summation natively
                    self._model.addConstr(c @ z <= 0, name=f"safe_inter_{v}_{u}")

                    # FIXED: 2N fraction constraints + 1 Safety constraint
                    number_of_constraints_added += (2 * N) + 1
                    number_of_vars_added += 10*N-4
                # 2. Iterate through all the bad 'u' voxels that were found for this specific 'v'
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
            # UPDATED: Sum all three constraint types
            added_this_iter = (c1_constraints_added_per_iteration[-1] +
                               c2_constraints_added_per_iteration[-1] +
                               inter_constraints_added_per_iteration[-1]+
                               inter_vars_added_per_iteration[-1])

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
        Returns the solution.
        """
        if self._model_status == GRB.OPTIMAL:
            return {
                "beamlet_intensities": self._x.X,
                "tumor_voxels_bio-adjusted_dosages_fraction_1": self._dose_tumor_voxels[0].X,
                "organ1_voxels_bio-adjusted_dosages_fraction_1": self._dose_healthy_voxels_organ_1[0].X,
                "organ2_voxels_bio-adjusted_dosages_fraction_1": self._dose_healthy_voxels_organ_2[0].X,
                "tumor_voxels_bio-adjusted_dosages_fraction_2": self._dose_tumor_voxels[1].X,
                "organ1_voxels_bio-adjusted_dosages_fraction_2": self._dose_healthy_voxels_organ_1[1].X,
                "organ2_voxels_bio-adjusted_dosages_fraction_2": self._dose_healthy_voxels_organ_2[1].X,
                "d_underbar_F": self._d_underbar_F.X,
                "d_underbar": self._d_underbar.X,
            }