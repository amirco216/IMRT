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

from scrapper import tumor_fraction_doses, homogeneity, fraction_columns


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

    # Define the traits (columns) we want to track. Per-fraction columns (*_frac_1..N)
    # are filled in once the largest N among the results is known.
    def build_traits(n_fractions: int) -> list[str]:
        return [
            "experiment_name",
            "mu_F",
            "mu",
            "N",
            "method",
            "batch_size",
            "num_tumor_voxels",
            "min_phi_hat",
            "max_phi_hat",
            "d_min",
            "d_F_min",
            *fraction_columns("homogeneity_frac", n_fractions),
            "homogeneity_total",
            *fraction_columns("exceeds_mu_F_frac", n_fractions),
            "exceeds_mu_total",
            *fraction_columns("diff_max_min_frac", n_fractions),
            "diff_max_min_total",
            "total_generations",
            "total_constraints_added",
            "time_seconds",
            "RAM_MB"
        ]

    traits = build_traits(0)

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

            frac_doses = tumor_fraction_doses(solution)
            res["N"] = len(frac_doses)
            res["num_tumor_voxels"] = len(frac_doses[0]) if frac_doses else 0

            if frac_doses and all(len(d) > 0 for d in frac_doses):
                total_doses = np.sum(frac_doses, axis=0)

                # Calculate Standard Ratio Homogeneity
                hom_tot = homogeneity(total_doses)
                res["homogeneity_total"] = hom_tot
                for f, doses in enumerate(frac_doses, start=1):
                    hom_f = homogeneity(doses)
                    res[f"homogeneity_frac_{f}"] = hom_f
                    # Check if it exceeds allowed mu_F
                    if isinstance(mu_F, float):
                        res[f"exceeds_mu_F_frac_{f}"] = "YES" if round(hom_f, 4) > mu_F else "NO"
                    # Calculate Difference Homogeneity (Max - Min)
                    res[f"diff_max_min_frac_{f}"] = np.max(doses) - np.min(doses)

                if isinstance(mu, float):
                    if mu == 1.0:
                        res["exceeds_mu_total"] = "NO"
                    else:
                        res["exceeds_mu_total"] = "YES" if round(hom_tot, 4) > mu else "NO"
                elif mu == "N/A":
                    res["exceeds_mu_total"] = "N/A"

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

    # Runs with fewer fractions than the largest N get "N/A" in the missing columns
    max_n = max((r["N"] for r in all_results if isinstance(r["N"], int)), default=0)
    traits = build_traits(max_n)

    # Write the tabular data to a CSV
    with open(output_csv_filename, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=traits, restval="N/A")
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