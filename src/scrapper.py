import os
import json
import csv
import re
import numpy as np
from pathlib import Path


def generate_master_metrics_csv():
    # Set your exact Linux server path here
    base_results_dir = Path("/data/home/amir.cohen/Summer_Project/results")
    output_csv_filename = base_results_dir / "results_master.csv"

    # Define all the specific columns you requested
    traits = [
        "experiment_name",
        "mu_F",
        "mu",
        "method",
        "batch_size",
        "total_time_sec",
        "max_RAM_MB",
        "total_constraints_added",
        "total_variables_added",
        "d_underbar",
        "d_F_underbar",
        "homogeneity_frac_1",
        "homogeneity_frac_2",
        "homogeneity_total",
        "time_per_iter_type_1",
        "time_per_iter_type_2",
        "time_per_iter_type_3",
        "constraints_added_type_1",
        "constraints_added_type_2",
        "constraints_added_type_3"
    ]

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

            frac1_doses = np.array(solution.get("tumor_voxels_bio-adjusted_dosages_fraction_1", []))
            frac2_doses = np.array(solution.get("tumor_voxels_bio-adjusted_dosages_fraction_2", []))

            if len(frac1_doses) > 0 and len(frac2_doses) > 0:
                total_doses = frac1_doses + frac2_doses

                res["homogeneity_frac_1"] = np.max(frac1_doses) / np.min(frac1_doses) if np.min(
                    frac1_doses) > 0 else float('inf')
                res["homogeneity_frac_2"] = np.max(frac2_doses) / np.min(frac2_doses) if np.min(
                    frac2_doses) > 0 else float('inf')
                res["homogeneity_total"] = np.max(total_doses) / np.min(total_doses) if np.min(
                    total_doses) > 0 else float('inf')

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

    # Write the tabular data to the final CSV
    with open(output_csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=traits)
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