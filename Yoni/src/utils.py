import os
import psutil
import threading
import time
import json
import gurobipy as gp
from gurobipy import GRB
from dataclasses import asdict
from typing import Any
from scipy.io import loadmat
from scipy.sparse import csc_matrix, issparse, vstack
from scipy.sparse.csgraph import shortest_path
import numpy as np
from config import GammaParameters, ProjectionParameters, OptimizationParameters
import logging

logger = logging.getLogger(__name__)


def solve_adversarial_mcf(d_v: np.ndarray, d_u: np.ndarray, mu: float, N: int,
                          gamma_vu: float, sigma: float,
                          phi_bar_v: np.ndarray, phi_underbar_v: np.ndarray,
                          phi_bar_u: np.ndarray, phi_underbar_u: np.ndarray,
                          env: gp.Env = None, extract_primal: bool = False):
    """
    Solves the Minimum Cost Flow (MCF) dual problem for the inter-fractional
    homogeneity constraint.
    """
    m = gp.Model("MCF_Adversarial", env=env)
    m.Params.LogToConsole = 0
    m.Params.NetworkAlg = 1  # Use Network Simplex for maximum speed
    m.setParam('OutputFlag', 0)
    dummy = 2 * N
    supplies = np.zeros(2 * N + 1)
    supplies[0:N] = d_v
    supplies[N:2 * N] = -mu * d_u
    supplies[dummy] = -np.sum(supplies[0:2 * N])

    flow_balance = {i: gp.LinExpr() for i in range(2 * N + 1)}

    def add_edge(i, j, cost):
        z = m.addVar(lb=0.0, obj=cost, vtype=GRB.CONTINUOUS)
        flow_balance[i] += z
        flow_balance[j] -= z

    for f in range(N):
        idx_v = f
        idx_u = N + f

        # Spatial bounds
        add_edge(idx_v, idx_u, gamma_vu)
        add_edge(idx_u, idx_v, gamma_vu)

        # Absolute bounds (dummy node connections)
        # Edge v -> D enforces upper bound: pi_v - pi_D <= phi_bar
        add_edge(idx_v, dummy, phi_bar_v[f])
        add_edge(idx_u, dummy, phi_bar_u[f])
        # Edge D -> v enforces lower bound: pi_D - pi_v <= -phi_underbar
        add_edge(dummy, idx_v, -phi_underbar_v[f])
        add_edge(dummy, idx_u, -phi_underbar_u[f])

        # Temporal bounds
        if f < N - 1:
            add_edge(idx_v, idx_v + 1, sigma)
            add_edge(idx_v + 1, idx_v, sigma)
            add_edge(idx_u, idx_u + 1, sigma)
            add_edge(idx_u + 1, idx_u, sigma)

    constrs = []
    for i in range(2 * N + 1):
        c = m.addConstr(flow_balance[i] == supplies[i])
        constrs.append(c)

    m.optimize()

    if m.Status == GRB.OPTIMAL:
        violation_value = m.ObjVal

        # Pass 1: Stop here to save memory if we just need the violation value
        if not extract_primal:
            return violation_value, None, None

        # Pass 2: Extract primal phi values from shadow prices
        phi_star = np.array([c.Pi for c in constrs])
        phi_star_shifted = phi_star - phi_star[dummy]  # Normalize against dummy node

        return violation_value, phi_star_shifted[0:N], phi_star_shifted[N:2 * N]
    else:
        return 0.0, None, None


def check_inter_homogeneity_worker(v, iterable_list, d_1_val, d_2_val,
                                   phi_bar_1, phi_bar_2, phi_underbar_1, phi_underbar_2,
                                   gamma_matrix, sigma, mu, N, tol,
                                   max_constraints_per_voxel):  # <--- NEW PARAMETER
    """
    Evaluates violations for voxel 'v' against all 'u' in parallel.
    Returns only the top N worst violations for this specific voxel.
    """
    import numpy as np
    import gurobipy as gp
    from utils import solve_adversarial_mcf  # Ensure local access

    violations_v = []
    d_v = np.array([d_1_val[v], d_2_val[v]])
    phi_bar_v = np.array([phi_bar_1[v], phi_bar_2[v]])
    phi_underbar_v = np.array([phi_underbar_1[v], phi_underbar_2[v]])

    with gp.Env(empty=True) as local_env:
        local_env.setParam('OutputFlag', 0)
        local_env.start()

        for u in iterable_list:
            if v == u: continue

            d_u = np.array([d_1_val[u], d_2_val[u]])
            phi_bar_u = np.array([phi_bar_1[u], phi_bar_2[u]])
            phi_underbar_u = np.array([phi_underbar_1[u], phi_underbar_2[u]])
            gamma_vu = gamma_matrix[v, u]

            val, _, _ = solve_adversarial_mcf(
                d_v=d_v, d_u=d_u, mu=mu, N=N, gamma_vu=gamma_vu, sigma=sigma,
                phi_bar_v=phi_bar_v, phi_underbar_v=phi_underbar_v,
                phi_bar_u=phi_bar_u, phi_underbar_u=phi_underbar_u,
                env=local_env, extract_primal=False
            )

            if val > tol:
                violations_v.append((val, v, u))

    # --- LOCAL FILTERING ---
    # Sort violations for THIS voxel by magnitude and keep only the top N
    violations_v.sort(key=lambda item: item[0], reverse=True)
    return violations_v[:max_constraints_per_voxel]


def load_liver_data_mat(filepath: str) -> tuple[csc_matrix, np.ndarray, csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    logger.preprocess("Loading liver data from %s", filepath)
    mat_data = loadmat(filepath, squeeze_me=True)  # squeeze to remove singleton dimensions

    def maybe_sparse_OG(x):
        return csc_matrix(x) if not issparse(x) else x

    def maybe_sparse(x):
        # Force conversion to CSR so we can perform row-slicing/indexing
        from scipy.sparse import issparse, csr_matrix
        return csr_matrix(x)

    D = maybe_sparse(mat_data["Dij"])
    phi_hat = np.array(mat_data["omf_Vec"]).flatten()
    voxel_positions = maybe_sparse(mat_data["neighbors_Mat"])

    # V is a list of arrays, each array contains voxel indices for a group
    V = mat_data["V"]
    tumor_voxels = V[0].astype(int) - 1  # MATLAB is 1-based; convert to 0-based
    H_1_voxels = V[1].astype(int) - 1
    H_2_voxels = V[2].astype(int) - 1
    H_3_voxels = V[3].astype(int) - 1
    # get dose matrix only for tumor, organ 1,2 and 3 voxels
    D_tumor = D[tumor_voxels]
    D_H_1 = D[H_1_voxels]
    D_H_2 = D[H_2_voxels]
    D_H_3 = D[H_3_voxels]

    D_hat = vstack([D_tumor, D_H_1, D_H_2, D_H_3], format="csc")

    logger.preprocess("Liver data loaded successfully\n")

    logger.preprocess(f"H_1_voxels.shape: {H_1_voxels.shape}")
    logger.preprocess(f"H_2_voxels.shape: {H_2_voxels.shape}")
    logger.preprocess(f"H_3_voxels.shape: {H_3_voxels.shape}")
    logger.preprocess(f"D_hat.shape (Use only relevant entries from D): {D_hat.shape}")
    logger.preprocess(f"phi_hat.shape: {phi_hat.shape}")
    logger.preprocess(f"voxel_positions.shape: {voxel_positions.shape}")

    return D_hat, phi_hat, voxel_positions, tumor_voxels, H_1_voxels, H_2_voxels, H_3_voxels


def compute_voxel_distance_matrix(adj_matrix: csc_matrix) -> np.ndarray:
    """
    Computes the (unweighted) shortest path distance matrix
    for the graph corresponding to the adjacency matrix, using SciPy's csgraph utilities.
    """
    logger.preprocess("Computing voxel distance matrix...")
    distances = shortest_path(csgraph=adj_matrix, directed=False, unweighted=True)
    logger.preprocess("Voxel distance matrix computed successfully\n")
    return distances.astype(int)


def gamma(x: float, parameters: GammaParameters) -> float:
    x = max(x, 1e-6)  # avoid log(0)
    if 1 <= x <= parameters.max_dist:
        return parameters.gamma_constant + parameters.alpha_0 + parameters.alpha_1 * x + parameters.alpha_2 * np.log(x)
    elif x > parameters.max_dist:
        return parameters.gamma_constant + parameters.alpha_0 + parameters.alpha_1 * parameters.max_dist + parameters.alpha_2 * np.log(
            parameters.max_dist)
    else:
        return 0.0


def apply_gamma_to_matrix(distances: np.ndarray, parameters: GammaParameters) -> np.ndarray:
    """
    Apply the gamma function elementwise to a matrix of distances
    using vectorized NumPy operations for speed.

    Args:
        distances (np.ndarray): Distance matrix (e.g. voxel distances)
        p (GammaParameters): Parameters with gamma_constant, alpha_0, alpha_1, alpha_2, max_dist

    Returns:
        np.ndarray: Matrix with gamma(x) applied elementwise
    """
    logger.preprocess("Applying gamma function to distance matrix...")
    x = np.maximum(distances, 1e-6)  # Avoid log(0)

    result = np.zeros_like(x, dtype=np.float64)

    # Conditions
    in_range = (x >= 1) & (x <= parameters.max_dist)
    above_range = x > parameters.max_dist

    # gamma(x) where 1 <= x <= max_dist
    result[in_range] = (
            parameters.gamma_constant +
            parameters.alpha_0 +
            parameters.alpha_1 * x[in_range] +
            parameters.alpha_2 * np.log(x[in_range])
    )

    # gamma(x) where x > max_dist (constant value)
    gamma_max = (
            parameters.gamma_constant +
            parameters.alpha_0 +
            parameters.alpha_1 * parameters.max_dist +
            parameters.alpha_2 * np.log(parameters.max_dist)
    )
    result[above_range] = gamma_max

    # For x < 1, result stays at 0
    logger.preprocess("Gamma function applied to distance matrix successfully\n")
    return result


def compute_phi_underbar_0(phi_hat: np.ndarray, delta: float) -> np.ndarray:
    logger.preprocess("Computing phi_underbar_0...")
    phi_underbar_0 = np.maximum(phi_hat - delta, 0)
    logger.preprocess("phi_underbar_0 computed successfully\n")
    return phi_underbar_0


def compute_phi_bar_0(phi_hat: np.ndarray, delta: float) -> np.ndarray:
    logger.preprocess("Computing phi_bar_0...")
    phi_bar_0 = np.minimum(phi_hat + delta, 1)
    logger.preprocess("phi_bar_0 computed successfully\n")
    return phi_bar_0


def compute_phi_underbar_1(phi_underbar_0: np.ndarray, gamma_matrix: np.ndarray) -> np.ndarray:
    logger.preprocess("Computing phi_underbar_1...")
    phi_underbar_1 = np.max(phi_underbar_0[:, None] - gamma_matrix, axis=0)
    logger.preprocess("phi_underbar_1 computed successfully\n")
    return phi_underbar_1


def compute_phi_bar_1(phi_bar_0: np.ndarray, gamma_matrix: np.ndarray) -> np.ndarray:
    logger.preprocess("Computing phi_bar_1...")
    phi_bar_1 = np.min(phi_bar_0[:, None] + gamma_matrix, axis=0)
    logger.preprocess("phi_bar_1 computed successfully\n")
    return phi_bar_1


def compute_phi_underbar_2(phi_underbar_1: np.ndarray, sigma: float) -> np.ndarray:
    logger.preprocess("Computing phi_underbar_2...")
    phi_underbar_2 = np.maximum(phi_underbar_1 - sigma, 0)
    logger.preprocess("phi_underbar_2 computed successfully\n")
    return phi_underbar_2


def compute_phi_bar_2(phi_bar_1: np.ndarray, sigma: float) -> np.ndarray:
    logger.preprocess("Computing phi_bar_2...")
    phi_bar_2 = np.minimum(phi_bar_1 + sigma, 1)
    logger.preprocess("phi_bar_2 computed successfully\n")
    return phi_bar_2


import numpy as np
from scipy.sparse import csc_matrix


def compute_constraint_3c_1_coefficient_matrix(phi_bar_1, phi_underbar_1,
                                               phi_bar_2, phi_underbar_2,
                                               gamma_matrix) -> tuple[csc_matrix, csc_matrix]:
    """
    Computes constraint 3c1 using batched processing and float32 precision
    to minimize memory usage during the final vstack merge.
    """
    logger.preprocess("Computing constraint 3c 1 coefficient matrices (Batched float32)...")

    # Check memory for logging
    mem_avail = psutil.virtual_memory().available / (1024 ** 2)
    logger.preprocess(f"RAM available before computation: {mem_avail:.2f} MB")

    def build_matrix_float32(under, bar, gamma):
        n_voxels = gamma.shape[0]
        batch_size = 1000
        sparse_chunks = []

        for i in range(0, n_voxels, batch_size):
            end = min(i + batch_size, n_voxels)

            # Slice batch
            gamma_batch = gamma[i:end, :]
            under_batch = under[i:end]

            # Compute dense batch in standard precision
            diff = bar[None, :] - gamma_batch
            batch_result = np.maximum(under_batch[:, None], diff)

            # Convert to sparse AND downcast to float32 immediately to save 50% RAM
            sparse_chunks.append(csc_matrix(batch_result, dtype=np.float32))

            # Delete dense temporary arrays
            del diff, batch_result

        # Stack using float32 to ensure the final allocation is small
        return vstack(sparse_chunks, dtype=np.float32).tocsc()

    M_1 = build_matrix_float32(phi_underbar_1, phi_bar_1, gamma_matrix)
    logger.preprocess("M_1 computed.")

    M_2 = build_matrix_float32(phi_underbar_2, phi_bar_2, gamma_matrix)
    logger.preprocess("M_2 computed.")

    assert M_1.shape == gamma_matrix.shape, "M_1 must have the same shape as gamma_matrix"
    assert M_2.shape == gamma_matrix.shape, "M_2 must have the same shape as gamma_matrix"

    logger.test("Constraint 3c 1 coefficient matrices computed successfully\n")
    return M_1, M_2


def compute_constraint_3c_2_coefficient_matrix(phi_bar_1, phi_underbar_1,
                                               phi_bar_2, phi_underbar_2,
                                               gamma_matrix) -> tuple[csc_matrix, csc_matrix]:
    """
    Computes constraint 3c2 using batched processing and float32 precision.
    """
    logger.preprocess("Computing constraint 3c 2 coefficient matrices (Batched float32)...")

    def build_matrix_float32(under, bar, gamma):
        n_voxels = gamma.shape[0]
        batch_size = 1000
        sparse_chunks = []

        for i in range(0, n_voxels, batch_size):
            end = min(i + batch_size, n_voxels)

            # Slice batch
            gamma_batch = gamma[i:end, :]
            under_batch = under[i:end]

            # Formula: min(under + gamma, bar)
            sum_val = under_batch[:, None] + gamma_batch
            batch_result = np.minimum(sum_val, bar[None, :])

            # Convert to sparse AND downcast to float32
            sparse_chunks.append(csc_matrix(batch_result, dtype=np.float32))

            del sum_val, batch_result

        # Stack using float32
        return vstack(sparse_chunks, dtype=np.float32).tocsc()

    M_1 = build_matrix_float32(phi_underbar_1, phi_bar_1, gamma_matrix)
    logger.preprocess("M_1 computed.")

    M_2 = build_matrix_float32(phi_underbar_2, phi_bar_2, gamma_matrix)
    logger.preprocess("M_2 computed.")

    assert M_1.shape == gamma_matrix.shape, "M_1 must have the same shape as gamma_matrix"
    assert M_2.shape == gamma_matrix.shape, "M_2 must have the same shape as gamma_matrix"

    logger.test("Constraint 3c 2 coefficient matrices computed successfully\n")
    return M_1, M_2


def save_run_results(
        gamma_params: GammaParameters,
        proj_params: ProjectionParameters,
        opt_params: OptimizationParameters,
        solve_time_seconds: float,
        peak_memory_mb: float,
        solution_dict: dict[str, Any],
):
    # Folder name based on solution method and constraint count
    folder_name = f"{opt_params.solution_method.name}_{opt_params.n_most_violated_constraints}"
    is_debug = opt_params.debug
    if is_debug:
        folder_path = os.path.join("results", f"mu_F_{opt_params.mu_F}_mu_{opt_params.mu}_H3_debug", folder_name)
    else:
        folder_path = os.path.join("results", f"mu_F_{opt_params.mu_F}_mu_{opt_params.mu}_H3", folder_name)

    os.makedirs(folder_path, exist_ok=True)

    # Save parameters and solver time
    run_info = {
        "gamma_parameters": asdict(gamma_params),
        "projection_parameters": asdict(proj_params),
        "optimization_parameters": asdict(opt_params),
        "solve_time_seconds": round(solve_time_seconds, 3),
        "peak_memory_mb": round(peak_memory_mb, 3)
    }
    with open(os.path.join(folder_path, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=4)

    # Save solution dictionary
    solution_dict = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in solution_dict.items()}
    with open(os.path.join(folder_path, "solution.json"), "w") as f:
        json.dump(solution_dict, f, indent=4)


def load_saved_solution(json_path: str) -> dict[str, Any]:
    with open(json_path, "r") as f:
        return json.load(f)


class MemoryMonitor:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak_memory = 0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._monitor)

    def _monitor(self):
        process = psutil.Process(os.getpid())
        while not self._stop_event.is_set():
            mem = process.memory_info().rss
            if mem > self.peak_memory:
                self.peak_memory = mem
            time.sleep(self.interval)

    def start(self):
        self._stop_event.clear()
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

