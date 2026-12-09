import os
import json
import csv
import re
import numpy as np
from pathlib import Path

TUMOR_DOSE_KEY = "tumor_voxels_bio-adjusted_dosages_fraction_{}"


def tumor_fraction_doses(solution: dict) -> list[np.ndarray]:
    """Tumor doses of every fraction saved in a solution, in order (fraction 1..N)."""
    doses = []
    while TUMOR_DOSE_KEY.format(len(doses) + 1) in solution:
        doses.append(np.array(solution[TUMOR_DOSE_KEY.format(len(doses) + 1)]))
    return doses


def homogeneity(doses: np.ndarray) -> float:
    """max/min ratio of a dose vector (inf if some voxel gets no dose)."""
    return np.max(doses) / np.min(doses) if np.min(doses) > 0 else float('inf')


def fraction_columns(prefix: str, n_fractions: int) -> list[str]:
    return [f"{prefix}_{f}" for f in range(1, n_fractions + 1)]


def generate_master_metrics_csv():
    # Set your exact Linux server path here
    base_results_dir = Path("/data/home/amir.cohen/Summer_Project/results")
    output_csv_filename = base_results_dir / "results_master.csv"

    # Per-fraction columns (homogeneity_frac_1..N) are added once the largest N is known
    traits_before_fractions = [
        "experiment_name",
        "mu_F",
        "mu",
        "N",
        "method",
        "batch_size",
        "total_time_sec",
        "max_RAM_MB",
        "total_constraints_added",
        "total_variables_added",
        "d_underbar",
        "d_F_underbar",
    ]
    traits_after_fractions = [
        "homogeneity_total",
        "time_per_iter_type_1",
        "time_per_iter_type_2",
        "time_per_iter_type_3",
        "constraints_added_type_1",
        "constraints_added_type_2",
        "constraints_added_type_3"
    ]
    traits = traits_before_fractions + traits_after_fractions

    all_results = []

    # Regex to catch the standard Gurobi output line that shows rows (constraints) and columns (variables)
    row_col_pattern = re.compile(r"Optimize a model with (\d+) rows, (\d+) columns")

    print(f"Searching for solution files in: {base_results_dir}...\n")

    # Recursively find ALL solution.json files
    solution_files = list(base_results_dir.rglob("solution.json"))

    if not solution_files:
        print(f"No solution.json files found in {base_results_dir}")
        return

    for sol_path in solution_files:
        base_dir = sol_path.parent
        parent_dir_name = base_dir.parent.name
        method_dir_name = base_dir.name

        print(f"Processing: {parent_dir_name} -> {method_dir_name}")

        run_info_path = base_dir / "run_info.json"
        gurobi_log_path = base_dir / "run_process.log"

        # 1. Extract Name and Configurations
        mu_F_match = re.search(r'mu_F_([\d.]+)', parent_dir_name)
        mu_F = float(mu_F_match.group(1)) if mu_F_match else "N/A"

        mu_match = re.search(r'_mu_([\d.]+)', parent_dir_name)
        mu = float(mu_match.group(1)) if mu_match else "N/A"

        batch_match = re.search(r'SIMPLEX_(\d+)_(.*)', method_dir_name)
        if batch_match:
            batch_size = batch_match.group(1)
            method = batch_match.group(2)
        else:
            batch_size = "N/A"
            method = method_dir_name

        # Initialize dictionary for this run
        res = {trait: "N/A" for trait in traits}
        res["experiment_name"] = f"{parent_dir_name}/{method_dir_name}"
        res["mu_F"] = mu_F
        res["mu"] = mu
        res["method"] = method
        res["batch_size"] = batch_size

        try:
            # --- 2. Load Solution Data (Doses and Homogeneity) ---
            with open(sol_path, 'r') as f:
                solution = json.load(f)

            res["d_underbar"] = solution.get("d_underbar", "N/A")
            res["d_F_underbar"] = solution.get("d_underbar_F", "N/A")

            frac_doses = tumor_fraction_doses(solution)
            res["N"] = len(frac_doses)

            if frac_doses and all(len(d) > 0 for d in frac_doses):
                for f, doses in enumerate(frac_doses, start=1):
                    res[f"homogeneity_frac_{f}"] = homogeneity(doses)
                res["homogeneity_total"] = homogeneity(np.sum(frac_doses, axis=0))

            # --- 3. Extract Log Metrics (Variables and Constraints Added) ---
            if gurobi_log_path.exists():
                with open(gurobi_log_path, 'r', encoding='utf-8', errors='ignore') as log_file:
                    log_content = log_file.read()
                    matches = row_col_pattern.findall(log_content)

                    if matches:
                        first_rows, first_cols = int(matches[0][0]), int(matches[0][1])
                        last_rows, last_cols = int(matches[-1][0]), int(matches[-1][1])

                        # Total constraints added is the difference in rows
                        res["total_constraints_added"] = last_rows - first_rows

                        # Total variables added is the difference in columns
                        res["total_variables_added"] = last_cols - first_cols
                    else:
                        res["total_constraints_added"] = 0
                        res["total_variables_added"] = 0

            # --- 4. Extract Iteration Arrays, RAM, and Time from run_info.json ---
            if run_info_path.exists():
                with open(run_info_path, 'r') as f:
                    run_info = json.load(f)

                    # Core info
                    res["total_time_sec"] = run_info.get("solve_time_seconds", run_info.get("total_time_sec", "N/A"))
                    res["max_RAM_MB"] = run_info.get("peak_memory_mb", run_info.get("max_memory_mb", "N/A"))

                    # Safely search for the iteration arrays.
                    # Note: Adjust the generic keys below if your logger names them differently
                    # (e.g., "constraints_added_3c1", "time_per_iter_type_1", etc.)
                    def extract_array(possible_keys):
                        for k in possible_keys:
                            if k in run_info:
                                return str(run_info[k])  # Convert list to string for CSV
                        return "[]"

                    # Time per type
                    res["time_per_iter_type_1"] = extract_array(["time_type_1", "time_3c1", "time_per_iter_type_1"])
                    res["time_per_iter_type_2"] = extract_array(["time_type_2", "time_3c2", "time_per_iter_type_2"])
                    res["time_per_iter_type_3"] = extract_array(["time_type_3", "time_spatial", "time_per_iter_type_3"])

                    # Constraints added per type
                    res["constraints_added_type_1"] = extract_array(
                        ["added_type_1", "constraints_3c1", "constraints_added_type_1"])
                    res["constraints_added_type_2"] = extract_array(
                        ["added_type_2", "constraints_3c2", "constraints_added_type_2"])
                    res["constraints_added_type_3"] = extract_array(
                        ["added_type_3", "constraints_spatial", "constraints_added_type_3"])

            all_results.append(res)

        except Exception as e:
            print(f"  -> Error processing {sol_path}: {e}")

    if not all_results:
        print("\nNo valid data processed.")
        return

    # Runs with fewer fractions than the largest N get "N/A" in the missing columns
    max_n = max((r["N"] for r in all_results if isinstance(r["N"], int)), default=0)
    traits = traits_before_fractions + fraction_columns("homogeneity_frac", max_n) + traits_after_fractions

    # Write the tabular data to the final CSV
    with open(output_csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=traits, restval="N/A")
        writer.writeheader()

        for r in all_results:
            row_to_write = {}
            for k, v in r.items():
                if isinstance(v, float) or isinstance(v, np.floating):
                    # Round standard floats, but let inf pass through cleanly
                    row_to_write[k] = f"{v:.4f}" if v != float('inf') else "inf"
                else:
                    row_to_write[k] = v
            writer.writerow(row_to_write)

    print(f"\nSuccessfully generated {output_csv_filename} with {len(all_results)} configurations analyzed.")


if __name__ == "__main__":
    generate_master_metrics_csv()