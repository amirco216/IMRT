import os
import json
import csv
import re
import sys
import numpy as np
from pathlib import Path

# Try to import your utils file to load the .mat data
# (Assumes this scraper is run from the directory containing utils.py)
try:
    import utils
except ImportError:
    print("Warning: Could not import 'utils.py'. Make sure you run this script from the folder containing it.")


def generate_metrics_csv():
    # Set your exact Linux server paths here
    base_results_dir = Path("/data/home/amir.cohen/Summer_Project/results")
    output_csv_filename = base_results_dir / "Check_Fail.csv"

    # Path to your data file
    mat_file_path = "/data/home/amir.cohen/Summer_Project/data/liverEx_2.mat"  # Adjust if your data folder is elsewhere

    # --- NEW LOGIC: Load phi_hat ONCE for all experiments ---
    min_phi_hat = "N/A"
    max_phi_hat = "N/A"
    try:
        if os.path.exists(mat_file_path):
            # Load the data exactly how your preprocessor does
            D, phi_hat, voxel_positions, tumor_voxels, H_1, H_2, H_3 = utils.load_liver_data_mat(mat_file_path)
            min_phi_hat = np.min(phi_hat)
            max_phi_hat = np.max(phi_hat)
            print(
                f"Successfully loaded liverEx_2.mat! Global Min phi_hat: {min_phi_hat:.4f}, Max phi_hat: {max_phi_hat:.4f}\n")
        else:
            print(f"Warning: Could not find {mat_file_path}. min/max phi_hat will be 'N/A'.\n")
    except Exception as e:
        print(f"Warning: Failed to extract phi_hat: {e}\n")

    # Define the traits (columns) we want to track
    traits = [
        "experiment_name",
        "mu_F",
        "mu",
        "method",
        "batch_size",
        "num_tumor_voxels",
        "min_phi_hat",  # <-- NEW COLUMN
        "max_phi_hat",  # <-- NEW COLUMN
        "d_min",
        "d_F_min",
        "homogeneity_frac_1",
        "homogeneity_frac_2",
        "homogeneity_total",
        "exceeds_mu_F_frac_1",
        "exceeds_mu_F_frac_2",
        "exceeds_mu_total",
        "diff_max_min_frac_1",
        "diff_max_min_frac_2",
        "diff_max_min_total",
        "total_generations",
        "total_constraints_added",
        "time_seconds",
        "RAM_MB"
    ]

    all_results = []

    # Regex to catch the standard Gurobi output line that appears every time optimize() is called
    row_pattern = re.compile(r"Optimize a model with (\d+) rows")

    print(f"Searching for solution files in: {base_results_dir}...")

    # Recursively find ALL solution.json files in any subfolder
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

        # Extract mu_F and mu using regex
        mu_F_match = re.search(r'mu_F_([\d.]+)', parent_dir_name)
        mu_F = float(mu_F_match.group(1)) if mu_F_match else "N/A"

        mu_match = re.search(r'_mu_([\d.]+)', parent_dir_name)
        mu = float(mu_match.group(1)) if mu_match else "N/A"

        # Extract method and batch size
        batch_match = re.search(r'SIMPLEX_(\d+)_(.*)', method_dir_name)
        if batch_match:
            batch_size = batch_match.group(1)
            method = batch_match.group(2)
        else:
            batch_size = "N/A"
            method = method_dir_name

        # Initialize result dictionary for this specific run
        res = {trait: "N/A" for trait in traits}
        res["experiment_name"] = f"{parent_dir_name}/{method_dir_name}"
        res["mu_F"] = mu_F
        res["mu"] = mu
        res["method"] = method
        res["batch_size"] = batch_size

        # --- Assign the globally loaded phi_hat values ---
        res["min_phi_hat"] = min_phi_hat
        res["max_phi_hat"] = max_phi_hat

        try:
            # --- 1. Load Solution Data (Doses) ---
            with open(sol_path, 'r') as f:
                solution = json.load(f)

            res["d_min"] = solution.get("d_underbar", "N/A")
            res["d_F_min"] = solution.get("d_underbar_F", "N/A")

            frac1_doses = np.array(solution.get("tumor_voxels_bio-adjusted_dosages_fraction_1", []))
            frac2_doses = np.array(solution.get("tumor_voxels_bio-adjusted_dosages_fraction_2", []))

            num_tumor_voxels = len(frac1_doses)
            res["num_tumor_voxels"] = num_tumor_voxels

            if len(frac1_doses) > 0 and len(frac2_doses) > 0:
                total_doses = frac1_doses + frac2_doses

                # Calculate Standard Ratio Homogeneity
                hom_f1 = np.max(frac1_doses) / np.min(frac1_doses) if np.min(frac1_doses) > 0 else float('inf')
                hom_f2 = np.max(frac2_doses) / np.min(frac2_doses) if np.min(frac2_doses) > 0 else float('inf')
                hom_tot = np.max(total_doses) / np.min(total_doses) if np.min(total_doses) > 0 else float('inf')

                res["homogeneity_frac_1"] = hom_f1
                res["homogeneity_frac_2"] = hom_f2
                res["homogeneity_total"] = hom_tot

                # Check if it exceeds allowed mu values
                if isinstance(mu_F, float):
                    res["exceeds_mu_F_frac_1"] = "YES" if round(hom_f1, 4) > mu_F else "NO"
                    res["exceeds_mu_F_frac_2"] = "YES" if round(hom_f2, 4) > mu_F else "NO"

                if isinstance(mu, float):
                    if mu == 1.0:
                        res["exceeds_mu_total"] = "NO"
                    else:
                        res["exceeds_mu_total"] = "YES" if round(hom_tot, 4) > mu else "NO"
                elif mu == "N/A":
                    res["exceeds_mu_total"] = "N/A"

                # Calculate Difference Homogeneity (Max - Min)
                res["diff_max_min_frac_1"] = np.max(frac1_doses) - np.min(frac1_doses)
                res["diff_max_min_frac_2"] = np.max(frac2_doses) - np.min(frac2_doses)
                res["diff_max_min_total"] = np.max(total_doses) - np.min(total_doses)

            # --- 2. Extract Generation Metrics directly from run_process.log ---
            if gurobi_log_path.exists():
                with open(gurobi_log_path, 'r', encoding='utf-8', errors='ignore') as log_file:
                    log_content = log_file.read()
                    row_matches = row_pattern.findall(log_content)

                    if row_matches:
                        res["total_generations"] = max(0, len(row_matches) - 1)
                        if len(row_matches) > 1:
                            res["total_constraints_added"] = int(row_matches[-1]) - int(row_matches[0])
                        else:
                            res["total_constraints_added"] = 0

            # --- 3. Load Run Info Data (Time and RAM) ---
            if run_info_path.exists():
                with open(run_info_path, 'r') as f:
                    run_info = json.load(f)
                    res["time_seconds"] = run_info.get("solve_time_seconds", "N/A")
                    res["RAM_MB"] = run_info.get("peak_memory_mb", "N/A")

            all_results.append(res)

        except Exception as e:
            print(f"  -> Error processing {sol_path}: {e}")

    if not all_results:
        print("\nNo valid data processed.")
        return

    # Write the tabular data to a CSV
    with open(output_csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=traits)
        writer.writeheader()

        for r in all_results:
            row_to_write = {}
            for k, v in r.items():
                if isinstance(v, float) or isinstance(v, np.floating):
                    row_to_write[k] = f"{v:.4f}"
                else:
                    row_to_write[k] = v
            writer.writerow(row_to_write)

    print(f"\nSuccessfully generated {output_csv_filename} with {len(all_results)} configurations analyzed.")


if __name__ == "__main__":
    generate_metrics_csv()