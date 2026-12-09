import os
import re
import json
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
from operator import truediv

from config import OptimizationParameters, ProjectionParameters
from utils import load_saved_solution, check_inter_homogeneity_worker, create_A
from preprocessor import Preprocessor
from logger_config import configure_logging
import logging

logger = logging.getLogger(__name__)


def verify_solution_with_json_doses(solution_filepath: str, mat_filepath: str = "data/liverEx_2.mat") -> tuple[
    bool, dict, dict]:
    """
    Checks the mathematical constraints of the model. Prioritizes the dose variables
    stored directly in the JSON. If they differ from D*x, it logs the discrepancies
    but continues checking constraints using the JSON values.
    """
    # 1. Load the solution
    sol = load_saved_solution(solution_filepath)
    # Extract decision variables
    x = np.array(sol["beamlet_intensities"])
    d_underbar_F = sol["d_underbar_F"]
    d_underbar = sol["d_underbar"]

    # 2. Instantiate parameters and preprocessor
    N = x.shape[0]  # number of fractions = rows of the beamlet intensity matrix
    opt_params = OptimizationParameters(N=N)
    proj_params = ProjectionParameters()
    preprocessor = Preprocessor(mat_filepath, N)

    D = preprocessor._D
    tol = 1e-6

    # --- DYNAMIC PARAMETER PARSING ---
    # Parse mu_F and mu from the directory path (e.g., mu_F_1.25_mu_1.225_H3)
    mu_F = opt_params.mu_F
    mu = opt_params.mu
    sigma = proj_params.sigma

    match = re.search(r'mu_F_([\d\.]+)_mu_([\d\.]+)', solution_filepath)
    if match:
        mu_F = float(match.group(1))
        mu = float(match.group(2))
        logger.info(f"Parsed parameters from path: mu_F = {mu_F}, mu = {mu}")
    else:
        logger.warning(f"Could not parse mu_F and mu from path, using config defaults: mu_F = {mu_F}, mu = {mu}")

    # Try to load sigma from run_info if available
    run_info_path = os.path.join(os.path.dirname(solution_filepath), "run_info.json")
    if os.path.exists(run_info_path):
        with open(run_info_path, 'r') as f:
            run_info = json.load(f)
            sigma = run_info.get("projection_parameters", {}).get("sigma", sigma)

    # 3. Define voxel boundaries
    T = preprocessor._tumor_voxels.shape[0]
    H1 = preprocessor._H_1_voxels.shape[0]
    H2 = preprocessor._H_2_voxels.shape[0]
    H3 = D.shape[0] - (T + H1 + H2)

    H1_end = T + H1
    H2_end = H1_end + H2
    H3_end = H2_end + H3

    violations = {}
    discrepancies = {}

    # Check non-negativity of beamlets
    count_nn = int(np.sum(x < -tol))
    if count_nn > 0:
        violations["Non-negativity"] = {"count": count_nn, "total": x.size,
                                        "msg": f"Beamlet intensities contain negative values."}

    # 4. Calculate Physical Doses independently (d = D * x), one per fraction
    groups = [("Tumor", "tumor", 0, T), ("H1", "organ1", T, H1_end),
              ("H2", "organ2", H1_end, H2_end), ("H3", "organ3", H2_end, H3_end)]
    calc = {name: [] for name, *_ in groups}
    for f in range(N):
        calc_d_f = D.dot(x[f])
        for name, _, start, end in groups:
            calc[name].append(calc_d_f[start:end])

    # 5. Extract JSON Doses (fall back to the calculated doses if a key is missing from older JSONs)
    dose = {name: [np.array(sol.get(f"{key}_voxels_bio-adjusted_dosages_fraction_{f + 1}", calc[name][f]))
                   for f in range(N)]
            for name, key, _, _ in groups}

    # --- 6. COMPARE Calculated vs JSON ---
    for name, *_ in groups:
        for f in range(N):
            diff = np.abs(calc[name][f] - dose[name][f])
            mismatch_count = int(np.sum(diff > tol))
            if mismatch_count > 0:
                discrepancies[f"{name}_Frac{f + 1}"] = {"count": mismatch_count, "total": diff.size,
                                                        "max_diff": diff.max()}

    # The remaining constraints are evaluated with the JSON values, exactly as the solver saw them.
    d_T = dose["Tumor"]
    phi_bar, phi_underbar = preprocessor.phi_bar, preprocessor.phi_underbar

    # --- 7. Evaluate Constraints using JSON values ---
    # Constraint 3b (per fraction)
    for f in range(N):
        c3b = d_underbar_F - (phi_underbar[f] * d_T[f])
        count = int(np.sum(c3b > tol))
        if count > 0:
            violations[f"3b_Frac{f + 1}"] = {"count": count, "total": c3b.size,
                                             "msg": f"d_underbar_F exceeds bio-adjusted dose in Frac {f + 1} (Max dev: {c3b.max():.7f})"}

    # Constraint 3d (sum over fractions)
    total_bio_dose = sum(phi_underbar[f] * d_T[f] for f in range(N))
    c3d = d_underbar - total_bio_dose
    count_3d = int(np.sum(c3d > tol))
    if count_3d > 0:
        violations["3d"] = {"count": count_3d, "total": c3d.size,
                            "msg": f"d_underbar exceeds total bio-adjusted dose (Max dev: {c3d.max():.7f})"}

    # Constraints 3e (per fraction) and 3f (total)
    organ_limits = [("H1", 1, opt_params.d_bar_F_organ_1, opt_params.d_bar_organ_1),
                    ("H2", 2, opt_params.d_bar_F_organ_2, opt_params.d_bar_organ_2),
                    ("H3", 3, opt_params.d_bar_F_organ_3, opt_params.d_bar_organ_3)]
    for name, k, d_bar_F, d_bar in organ_limits:
        count_3e = int(sum(np.sum(dose[name][f] > d_bar_F + tol) for f in range(N)))
        if count_3e > 0:
            violations[f"3e_Organ{k}"] = {"count": count_3e, "total": dose[name][0].size * N,
                                          "msg": f"Fractional limit exceeded Organ {k}."}
        count_3f = int(np.sum(sum(dose[name]) > d_bar + tol))
        if count_3f > 0:
            violations[f"3f_Organ{k}"] = {"count": count_3f, "total": dose[name][0].size,
                                          "msg": f"Total limit exceeded Organ {k}."}

    # Constraints 3c1 / 3c2 (intra-fractional, per fraction)
    for f in range(N):
        lhs_3c1 = np.asarray((phi_bar[f] * d_T[f]).reshape(1, T)
                             - mu_F * preprocessor.M_3c1[f].multiply(d_T[f].reshape(T, 1)))
        count = int(np.sum(lhs_3c1 > tol))
        if count > 0:
            violations[f"3c1_Frac{f + 1}"] = {"count": count, "total": lhs_3c1.size,
                                              "msg": f"Constraint 3c1 violated Frac {f + 1}. Max dev: {lhs_3c1.max():.7f}"}

        lhs_3c2 = np.asarray(preprocessor.M_3c2[f].multiply(d_T[f].reshape(1, T))
                             - mu_F * (phi_bar[f] * d_T[f]).reshape(T, 1))
        count = int(np.sum(lhs_3c2 > tol))
        if count > 0:
            violations[f"3c2_Frac{f + 1}"] = {"count": count, "total": lhs_3c2.size,
                                              "msg": f"Constraint 3c2 violated Frac {f + 1}. Max dev: {lhs_3c2.max():.7f}"}

    # --- 8. Inter-fractional Homogeneity Evaluation (MCF dual) ---
    print(f"\nEvaluating Inter-fractional Homogeneity constraints (MCF) for mu = {mu}...")
    num_cores = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 8))
    iterable_list = list(range(T))
    A, edges = create_A(N)
    d_val = np.vstack(d_T)  # (N, T)

    # We ask for all T constraints per voxel to get the total number of pair violations
    parallel_results = Parallel(n_jobs=num_cores, backend="loky")(
        delayed(check_inter_homogeneity_worker)(
            v, iterable_list, d_val, phi_bar, phi_underbar,
            preprocessor.gamma_matrix, sigma, mu, N, tol, None, T, A, edges
        ) for v in tqdm(iterable_list)
    )

    # Flatten the list of lists. Format is: [(violation_value, v, u), ...]
    all_inter_violations = [item for sublist in parallel_results for item in sublist]
    count_inter = len(all_inter_violations)

    if count_inter > 0:
        max_inter_dev = max(item[0] for item in all_inter_violations)
        violations["Inter-Homogeneity"] = {
            "count": count_inter,
            "total": T * (T - 1),  # Total possible directed pairs
            "msg": f"Inter-fractional limit violated. Max dev: {max_inter_dev:.7f}"
        }

    is_feasible = len(violations) == 0
    return is_feasible, discrepancies, violations


if __name__ == "__main__":
    from logger_config import configure_logging

    configure_logging()

    # Using the exact directory naming structure you provided
    solution_path = "/data/home/amir.cohen/Summer_Project/results_note/mu_F_1.25_mu_1.225_H3/PRIMAL_DUAL_SIMPLEX_10/solution.json"

    # Check if the path exists to prevent FileNotFoundError, fallback if testing locally
    if not os.path.exists(solution_path):
        print(f"Path {solution_path} not found. Ensure you are running this from the correct location.")
    else:
        feasible, discrepancies, issues = verify_solution_with_json_doses(solution_path)

        # 1. Print Discrepancies (JSON vs Calculated)
        if not discrepancies:
            print("\n[✓] D*x matches the JSON dose variables perfectly!")
        else:
            print("\n[!] WARNING: Calculated D*x differs from the variables saved in JSON.")
            print("Continuing constraint checks using the explicit JSON values...\n")
            print(f"{'Group':<12} | {'Mismatched Voxels':<20} | {'Max Absolute Difference'}")
            print("-" * 65)
            for name, info in discrepancies.items():
                print(f"{name:<12} | {info['count']}/{info['total']:<20} | {info['max_diff']:.7f}")

        # 2. Print Constraint Violations
        print("\n=======================================================")
        if feasible:
            print("Solution is STRICTLY FEASIBLE using the JSON values (Tolerance: 10^-6)")
        else:
            print("=== CONSTRAINT VIOLATIONS FOUND (Using JSON Doses) ===")
            total_violations = 0
            total_constraints_checked = 0

            for name, info in issues.items():
                count = info['count']
                total = info['total']
                percentage = (count / total) * 100
                print(f"[{name}]: {count}/{total} constraints ({percentage:.2f}%) | {info['msg']}")
                total_violations += count
                total_constraints_checked += total

            overall_percentage = (
                                         total_violations / total_constraints_checked) * 100 if total_constraints_checked > 0 else 0
            print(f"\nTotal Violated: {total_violations}/{total_constraints_checked} ({overall_percentage:.2f}%)")