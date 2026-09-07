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


def create_A(N: int):
    """
    Generates the lexicographically ordered node-arc incidence matrix for
    the adversarial MCF problem for any N fractions.

    Nodes are indexed as:
    0 to N-1     : Voxel v at fractions 0 to N-1
    N to 2N-1    : Voxel u at fractions 0 to N-1
    2N           : Dummy node (D)
    """
    edges = []
    dummy_node = 2 * N

    # 1. Generate all edges based on the solve_adversarial_mcf logic
    for f in range(N):
        idx_v = f
        idx_u = N + f

        # Spatial bounds
        edges.append((idx_v, idx_u))
        edges.append((idx_u, idx_v))

        # Absolute bounds
        edges.append((idx_v, dummy_node))
        edges.append((idx_u, dummy_node))
        edges.append((dummy_node, idx_v))
        edges.append((dummy_node, idx_u))

        # Temporal bounds
        if f < N - 1:
            edges.append((idx_v, idx_v + 1))
            edges.append((idx_v + 1, idx_v))
            edges.append((idx_u, idx_u + 1))
            edges.append((idx_u + 1, idx_u))

    # 2. Sort edges lexicographically (ascending by start_node, then end_node)
    edges.sort()

    # 3. Define matrix dimensions (dropping the dummy node row)
    num_rows = 2 * N
    num_cols = len(edges)

    # 4. Initialize and populate the matrix A
    A = np.zeros((num_rows, num_cols), dtype=int)

    for col_idx, (start_node, end_node) in enumerate(edges):
        # -1 for flow leaving (if not dummy node)
        if start_node < num_rows:
            A[start_node, col_idx] = -1

        # +1 for flow entering (if not dummy node)
        if end_node < num_rows:
            A[end_node, col_idx] = 1

    return A, edges


def create_c(phi_bar_v: np.ndarray, phi_underbar_v: np.ndarray,
             phi_bar_u: np.ndarray, phi_underbar_u: np.ndarray,
             gamma_vu: float, sigma: float, N: int, edges: list) -> np.ndarray:
    """
    Creates the objective vector c for the cost of each edge.
    """
    num_edges = len(edges)
    dummy = 2 * N
    c = np.zeros(num_edges)

    for i, (start, end) in enumerate(edges):
        # Absolute bounds (edges to/from dummy node)
        if start == dummy:
            c[i] = phi_bar_v[end] if end < N else phi_bar_u[end - N]
        elif end == dummy:
            c[i] = -phi_underbar_v[start] if start < N else -phi_underbar_u[start - N]

        # Spatial bounds (between v and u for the same fraction)
        elif (start < N and end >= N) or (start >= N and end < N):
            c[i] = gamma_vu

        # Temporal bounds (between adjacent fractions for the same voxel)
        else:
            c[i] = sigma

    return c

def solve_adversarial_mcf(d_v: np.ndarray, d_u: np.ndarray, mu: float, N: int,
                                 gamma_vu: float, sigma: float,
                                 phi_bar_v: np.ndarray, phi_underbar_v: np.ndarray,
                                 phi_bar_u: np.ndarray, phi_underbar_u: np.ndarray,
                                 A: np.ndarray, edges: np.ndarray,
                                 env: gp.Env = None, extract_primal: bool = False):
    """
    Solves the MCF dual problem for a single (v, u) pair using Gurobi's Matrix API.
    A is expected to be a standard dense NumPy array of shape (2N, num_edges).
    """
    num_edges = len(edges)
    dummy = 2 * N

    # 1. Build the b vector (Supplies)
    b = np.zeros(2 * N)
    b[0:N] = d_v
    b[N:2 * N] = -mu * d_u

    # 2. Build the c vector (Costs) aligned with the provided edge order
    c =  create_c(phi_bar_v, phi_underbar_v,
             phi_bar_u, phi_underbar_u,
             gamma_vu, sigma, N, edges)

    # 3. Initialize Gurobi Model
    m = gp.Model("MCF_Single_Matrix", env=env)
    m.Params.LogToConsole = 0
    m.Params.NetworkAlg = 1  # Network Simplex is highly efficient here
    m.setParam('OutputFlag', 0)

    # 4. Define variables as an MVar (No loops)
    x = m.addMVar(shape=num_edges, lb=0.0, vtype=GRB.CONTINUOUS, name="x")

    # 5. Define Objective: c^T * x
    m.setObjective(c @ x, GRB.MINIMIZE)

    # 6. Define Constraints: A * x = b (No loops, natively accepts dense NumPy A)
    constrs = m.addMConstr(A, x, GRB.EQUAL, b, name="flow")

    # 7. Optimize
    m.optimize()

    # 8. Extract results
    if m.Status == GRB.OPTIMAL:
        violation_value = m.ObjVal

        if not extract_primal:
            return violation_value, None, None

        # Extract shadow prices (Pi) directly from the MConstr object
        # Since the dummy node row was dropped from A, these are automatically normalized
        phi_star = constrs.Pi

        return violation_value, phi_star[0:N], phi_star[N:2 * N]

    else:
        return None, None, None


def check_inter_homogeneity_worker(v, all_voxels_list, d_1_val, d_2_val,
                                   phi_bar_1, phi_bar_2, phi_underbar_1, phi_underbar_2,
                                   gamma_matrix, sigma, mu, N, tol, v_old,
                                   max_return_limit, A, edges):  # <--- RENAMED PARAMETER
    """
    Evaluates violations for voxel 'v' against all 'u' in parallel.
    Returns up to `max_return_limit` constraints to prevent memory overflow
    before the main thread does a global sort.
    """

    violations_v = []
    d_v = np.array([d_1_val[v], d_2_val[v]])
    phi_bar_v = np.array([phi_bar_1[v], phi_bar_2[v]])
    phi_underbar_v = np.array([phi_underbar_1[v], phi_underbar_2[v]])

    with gp.Env(empty=True) as local_env:
        local_env.setParam('OutputFlag', 0)
        local_env.start()

        # Determine which voxels to check against
        if v_old is not None:
            iterable_list = np.setdiff1d(all_voxels_list, v_old)
        else:
            iterable_list = all_voxels_list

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
                A=A, edges=edges, env=local_env, extract_primal=False
            )

            if val > tol:
                violations_v.append((val, v, u))

    # --- LOCAL MEMORY SAFEGUARD ---
    # Sort violations for THIS voxel by magnitude and keep up to the global limit
    violations_v.sort(key=lambda item: item[0], reverse=True)
    return violations_v[:max_return_limit]


def load_liver_data_mat(filepath: str) -> tuple[csc_matrix, np.ndarray, csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.array]:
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
    folder_name = f"{opt_params.solution_method.name}_{opt_params.n_most_violated_constraints}_{opt_params.homogeneity_solver.name}"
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

