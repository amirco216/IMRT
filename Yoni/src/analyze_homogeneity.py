import os
import json
import csv
import re
import numpy as np


def generate_metrics_csv(output_csv_filename="optimization_summary.csv"):
    # Generate mu_F values from 1.1 to 2.0 inclusive
    mu_values = [round(val, 4) for val in np.arange(1.1, 2.05, 0.005)]

    # Define the traits (rows) we want to track
    traits = [
        "d_min",
        "d_F_min",
        "homogeneity_frac_1",
        "homogeneity_frac_2",
        "homogeneity_total",
        "total_generations",
        "total_constraints_added",
        "time_seconds",
        "RAM_MB"
    ]

    # Initialize a dictionary to hold data for each trait across all mu values
    data_matrix = {trait: {} for trait in traits}
    valid_mus = []

    # Regex to catch the standard Gurobi output line that appears every time optimize() is called
    row_pattern = re.compile(r"Optimize a model with (\d+) rows")

    for mu in mu_values:
        mu_str = f"{mu:g}"

        # Directory based on your file structure
        base_dir = f"results_pre_intern/mu_F_{mu_str}_H3/PRIMAL_DUAL_SIMPLEX_5"

        solution_path = os.path.join(base_dir, "solution.json")
        run_info_path = os.path.join(base_dir, "run_info.json")
        gurobi_log_path = os.path.join(base_dir, "gurobi.log")

        # Skip if the solution file doesn't exist
        if not os.path.exists(solution_path):
            continue

        valid_mus.append(mu_str)

        try:
            # --- 1. Load Solution Data (Doses) ---
            with open(solution_path, 'r') as f:
                solution = json.load(f)

            d_min = solution.get("d_underbar", "N/A")
            d_f_min = solution.get("d_underbar_F", "N/A")

            frac1_doses = np.array(solution["tumor_voxels_bio-adjusted_dosages_fraction_1"])
            frac2_doses = np.array(solution["tumor_voxels_bio-adjusted_dosages_fraction_2"])
            total_doses = frac1_doses + frac2_doses

            hom_f1 = np.max(frac1_doses) / np.min(frac1_doses) if np.min(frac1_doses) > 0 else "inf"
            hom_f2 = np.max(frac2_doses) / np.min(frac2_doses) if np.min(frac2_doses) > 0 else "inf"
            hom_tot = np.max(total_doses) / np.min(total_doses) if np.min(total_doses) > 0 else "inf"

            # --- 2. Extract Generation Metrics directly from gurobi.log ---
            generations = "N/A"
            constraints = "N/A"
            if os.path.exists(gurobi_log_path):
                with open(gurobi_log_path, 'r') as log_file:
                    log_content = log_file.read()

                    # Find all row counts in the log file
                    row_matches = row_pattern.findall(log_content)

                    if row_matches:
                        # Total generations is Gurobi solves minus 1 (the base run)
                        generations = max(0, len(row_matches) - 1)

                        # Constraints added = Rows in the final solve - Rows in the first solve
                        if len(row_matches) > 1:
                            constraints = int(row_matches[-1]) - int(row_matches[0])
                        else:
                            constraints = 0

            # --- 3. Load Run Info Data (Time and RAM) ---
            time_sec = "N/A"
            ram_mb = "N/A"
            if os.path.exists(run_info_path):
                with open(run_info_path, 'r') as f:
                    run_info = json.load(f)
                    time_sec = run_info.get("solve_time_seconds", "N/A")
                    ram_mb = run_info.get("peak_memory_mb", "N/A")

            # Store everything in our matrix
            data_matrix["d_min"][mu_str] = d_min
            data_matrix["d_F_min"][mu_str] = d_f_min
            data_matrix["homogeneity_frac_1"][mu_str] = hom_f1
            data_matrix["homogeneity_frac_2"][mu_str] = hom_f2
            data_matrix["homogeneity_total"][mu_str] = hom_tot
            data_matrix["total_generations"][mu_str] = generations
            data_matrix["total_constraints_added"][mu_str] = constraints
            data_matrix["time_seconds"][mu_str] = time_sec
            data_matrix["RAM_MB"][mu_str] = ram_mb

        except Exception as e:
            print(f"Error processing mu_F {mu_str}: {e}")

    # Write the transposed data to a CSV
    with open(output_csv_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        # Write the header (Metric name + all valid mu values)
        header = ["Metric \\ mu_F"] + valid_mus
        writer.writerow(header)

        # Write each trait as a row
        for trait in traits:
            row = [trait]
            for mu_str in valid_mus:
                val = data_matrix[trait].get(mu_str, "N/A")
                if isinstance(val, float):
                    val = f"{val:.4f}"
                row.append(val)
            writer.writerow(row)

    print(f"Successfully generated {output_csv_filename}")


if __name__ == "__main__":
    generate_metrics_csv()