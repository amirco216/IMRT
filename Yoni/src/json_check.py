from operator import truediv

import numpy as np
from config import OptimizationParameters
from utils import load_saved_solution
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
    opt_params = OptimizationParameters()
    preprocessor = Preprocessor(mat_filepath)

    D = preprocessor._D
    mu_F = opt_params.mu_F
    tol = 1e-6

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

    # 4. Calculate Physical Doses independently (d = D * x)
    calc_d_1 = D.dot(x[0])
    calc_d_2 = D.dot(x[1])
    calc_T_1, calc_T_2 = calc_d_1[:T], calc_d_2[:T]
    calc_H1_1, calc_H1_2 = calc_d_1[T:H1_end], calc_d_2[T:H1_end]
    calc_H2_1, calc_H2_2 = calc_d_1[H1_end:H2_end], calc_d_2[H1_end:H2_end]
    calc_H3_1, calc_H3_2 = calc_d_1[H2_end:H3_end], calc_d_2[H2_end:H3_end]

    # 5. Extract JSON Doses
    # We use .get() and fallback to calculated doses just in case a key is missing from older JSONs
    json_T_1 = np.array(sol.get("tumor_voxels_bio-adjusted_dosages_fraction_1", calc_T_1))
    json_T_2 = np.array(sol.get("tumor_voxels_bio-adjusted_dosages_fraction_2", calc_T_2))

    json_H1_1 = np.array(sol.get("organ1_voxels_bio-adjusted_dosages_fraction_1", calc_H1_1))
    json_H1_2 = np.array(sol.get("organ1_voxels_bio-adjusted_dosages_fraction_2", calc_H1_2))

    json_H2_1 = np.array(sol.get("organ2_voxels_bio-adjusted_dosages_fraction_1", calc_H2_1))
    json_H2_2 = np.array(sol.get("organ2_voxels_bio-adjusted_dosages_fraction_2", calc_H2_2))

    # Assuming the H3 key follows the same naming convention
    json_H3_1 = np.array(sol.get("organ3_voxels_bio-adjusted_dosages_fraction_1", calc_H3_1))
    json_H3_2 = np.array(sol.get("organ3_voxels_bio-adjusted_dosages_fraction_2", calc_H3_2))
    # --- 6. COMPARE Calculated vs JSON ---
    def compare_doses(calc, js, name, frac):
        diff = np.abs(calc - js)
        mismatch_count = int(np.sum(diff > tol))
        if mismatch_count > 0:
            discrepancies[f"{name}_Frac{frac}"] = {
                "count": mismatch_count,
                "total": calc.size,
                "max_diff": diff.max()
            }

    compare_doses(calc_T_1, json_T_1, "Tumor", 1)
    compare_doses(calc_T_2, json_T_2, "Tumor", 2)
    compare_doses(calc_H1_1, json_H1_1, "H1", 1)
    compare_doses(calc_H1_2, json_H1_2, "H1", 2)
    compare_doses(calc_H2_1, json_H2_1, "H2", 1)
    compare_doses(calc_H2_2, json_H2_2, "H2", 2)
    compare_doses(calc_H3_1, json_H3_1, "H3", 1)
    compare_doses(calc_H3_2, json_H3_2, "H3", 2)

    # =========================================================================
    # CRITICAL STEP: Overwrite working dose variables with JSON values
    # to evaluate the remaining constraints exactly as the solver saw them.
    # =========================================================================
    d_T_1, d_T_2 = json_T_1, json_T_2
    d_H1_1, d_H1_2 = json_H1_1, json_H1_2
    d_H2_1, d_H2_2 = json_H2_1, json_H2_2
    d_H3_1, d_H3_2 = json_H3_1, json_H3_2

    # --- 7. Evaluate Constraints using JSON values ---
    # Constraint 3b
    c3b_1 = d_underbar_F - (preprocessor.phi_underbar_1 * d_T_1)
    count_3b1 = int(np.sum(c3b_1 > tol))
    if count_3b1 > 0:
        violations["3b_Frac1"] = {"count": count_3b1, "total": c3b_1.size,
                                  "msg": f"d_underbar_F exceeds bio-adjusted dose in Frac 1 (Max dev: {c3b_1.max():.7f})"}
    c3b_2 = d_underbar_F - (preprocessor.phi_underbar_2 * d_T_2)
    count_3b2 = int(np.sum(c3b_2 > tol))
    if count_3b2 > 0:
        violations["3b_Frac2"] = {"count": count_3b2, "total": c3b_2.size,
                                  "msg": f"d_underbar_F exceeds bio-adjusted dose in Frac 2 (Max dev: {c3b_2.max():.7f})"}

    # Constraint 3d
    total_bio_dose = (preprocessor.phi_underbar_1 * d_T_1) + (preprocessor.phi_underbar_2 * d_T_2)
    c3d = d_underbar - total_bio_dose
    count_3d = int(np.sum(c3d > tol))
    if count_3d > 0:
        violations["3d"] = {"count": count_3d, "total": c3d.size,
                            "msg": f"d_underbar exceeds total bio-adjusted dose (Max dev: {c3d.max():.7f})"}

    # Constraint 3e (Fractional)
    if hasattr(opt_params, 'd_bar_F_organ_1'):
        count_3e_1 = int(
            np.sum(d_H1_1 > opt_params.d_bar_F_organ_1 + tol) + np.sum(d_H1_2 > opt_params.d_bar_F_organ_1 + tol))
        if count_3e_1 > 0:
            violations["3e_Organ1"] = {"count": count_3e_1, "total": d_H1_1.size * 2,
                                       "msg": "Fractional limit exceeded Organ 1."}

        count_3e_2 = int(
            np.sum(d_H2_1 > opt_params.d_bar_F_organ_2 + tol) + np.sum(d_H2_2 > opt_params.d_bar_F_organ_2 + tol))
        if count_3e_2 > 0:
            violations["3e_Organ2"] = {"count": count_3e_2, "total": d_H2_1.size * 2,
                                       "msg": "Fractional limit exceeded Organ 2."}

        count_3e_3 = int(
            np.sum(d_H3_1 > opt_params.d_bar_F_organ_3 + tol) + np.sum(d_H3_2 > opt_params.d_bar_F_organ_3 + tol))
        if count_3e_3 > 0:
            violations["3e_Organ3"] = {"count": count_3e_3, "total": d_H3_1.size * 2,
                                       "msg": "Fractional limit exceeded Organ 3."}

        # Constraint 3f (Total)
        count_3f_1 = int(np.sum((d_H1_1 + d_H1_2) > opt_params.d_bar_organ_1 + tol))
        if count_3f_1 > 0:
            violations["3f_Organ1"] = {"count": count_3f_1, "total": d_H1_1.size,
                                       "msg": "Total limit exceeded Organ 1."}

        count_3f_2 = int(np.sum((d_H2_1 + d_H2_2) > opt_params.d_bar_organ_2 + tol))
        if count_3f_2 > 0:
            violations["3f_Organ2"] = {"count": count_3f_2, "total": d_H2_1.size,
                                       "msg": "Total limit exceeded Organ 2."}

        count_3f_3 = int(np.sum((d_H3_1 + d_H3_2) > opt_params.d_bar_organ_3 + tol))
        if count_3f_3 > 0:
            violations["3f_Organ3"] = {"count": count_3f_3, "total": d_H3_1.size,
                                       "msg": "Total limit exceeded Organ 3."}

    # Constraint 3c1
    lhs_3c1_1 = np.asarray(
        (preprocessor.phi_bar_1 * d_T_1).reshape(1, T) - mu_F * preprocessor.M_3c1_1.multiply(d_T_1.reshape(T, 1)))
    count_3c1_1 = int(np.sum(lhs_3c1_1 > tol))
    if count_3c1_1 > 0:
        violations["3c1_Frac1"] = {"count": count_3c1_1, "total": lhs_3c1_1.size,
                                   "msg": f"Constraint 3c1 violated Frac 1. Max dev: {lhs_3c1_1.max():.7f}"}

    lhs_3c1_2 = np.asarray(
        (preprocessor.phi_bar_2 * d_T_2).reshape(1, T) - mu_F * preprocessor.M_3c1_2.multiply(d_T_2.reshape(T, 1)))
    count_3c1_2 = int(np.sum(lhs_3c1_2 > tol))
    if count_3c1_2 > 0:
        violations["3c1_Frac2"] = {"count": count_3c1_2, "total": lhs_3c1_2.size,
                                   "msg": f"Constraint 3c1 violated Frac 2. Max dev: {lhs_3c1_2.max():.7f}"}

    # Constraint 3c2
    term2_3c2_1 = mu_F * (preprocessor.phi_bar_1 * d_T_1).reshape(T, 1)
    lhs_3c2_1 = np.asarray(preprocessor.M_3c2_1.multiply(d_T_1.reshape(1, T)) - term2_3c2_1)
    count_3c2_1 = int(np.sum(lhs_3c2_1 > tol))
    if count_3c2_1 > 0:
        violations["3c2_Frac1"] = {"count": count_3c2_1, "total": lhs_3c2_1.size,
                                   "msg": f"Constraint 3c2 violated Frac 1. Max dev: {lhs_3c2_1.max():.7f}"}

    term2_3c2_2 = mu_F * (preprocessor.phi_bar_2 * d_T_2).reshape(T, 1)
    lhs_3c2_2 = np.asarray(preprocessor.M_3c2_2.multiply(d_T_2.reshape(1, T)) - term2_3c2_2)
    count_3c2_2 = int(np.sum(lhs_3c2_2 > tol))
    if count_3c2_2 > 0:
        violations["3c2_Frac2"] = {"count": count_3c2_2, "total": lhs_3c2_2.size,
                                   "msg": f"Constraint 3c2 violated Frac 2. Max dev: {lhs_3c2_2.max():.7f}"}

    is_feasible = len(violations) == 0
    return is_feasible, discrepancies, violations


if __name__ == "__main__":
    from logger_config import configure_logging

    configure_logging()

    solution_path = "results_pre_intern/mu_F_1.1_H3/PRIMAL_DUAL_SIMPLEX_5/solution.json"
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