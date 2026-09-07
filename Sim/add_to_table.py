import os
import csv
import pandas as pd
import re


def _ensure_dir(file_path):
    """Ensures the directory for the given file path exists."""
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)  # Handles nested folders without sudo


def save_stats_table(s, file_path):
    _ensure_dir(file_path)
    line = (f"{s['worst_sub_run']:<15.4f}{s['median_overhead']:<17.4f}{s['avg_overhead']:<15.4f}"
            f"{s['std_runtime']:<15.4f}{s['median_runtime']:<18.4f}{s['avg_runtime']:<16.4f}"
            f"{s['type']:<20}{s['n']:<10}{s['runs']:<8}{s['sub_runs']:<10}")

    # "a+" creates the file if it doesn't exist
    with open(file_path, "a+") as f:
        f.write(line + "\n")


def save_overhead(n, value, file_path):
    _ensure_dir(file_path)
    bin_map = {5: 0, 10: 1, 20: 2, 30: 3}
    if n not in bin_map: raise ValueError(f"n={n} is not in the bin map")
    column = bin_map[n]

    rows = []
    if os.path.exists(file_path):
        with open(file_path, "r", newline="") as f:
            rows = list(csv.reader(f))

    # Create empty header if file is new
    if not rows:
        rows.append(["n=5", "n=10", "n=20", "n=30"])

    header = rows[0]
    row_index = 1  # Start after header
    while True:
        if len(rows) <= row_index: rows.append([""] * len(header))
        row = rows[row_index]
        if row[column] == "":
            row[column] = value
            break
        row_index += 1

    with open(file_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def save_block(n, values, file_path):
    _ensure_dir(file_path)

    # 1. Update validation to expect 5 values
    if len(values) != 5:
        raise ValueError("You must pass exactly 5 values")

    # 2. Update bin_map spacing (0, 5, 10, 15 instead of 0, 4, 8, 12)
    bin_map = {5: 0, 10: 5, 20: 10, 30: 15}
    if n not in bin_map:
        raise ValueError(f"n={n} is not in the bin map")

    start = bin_map[n]

    rows = []
    if os.path.exists(file_path):
        with open(file_path, "r", newline="") as f:
            rows = list(csv.reader(f))

    # 3. Add the 5th header option (Opt4)
    if not rows:
        header = []
        for val in [5, 10, 20, 30]:
            header.extend([
                f"n={val}_mcf_no_Alg",
                f"n={val}_transport_no_Alg",
                f"n={val}_mcf_Alg",
                f"n={val}_transport_Alg",
                f"n={val}_basic"
            ])
        rows.append(header)

    header = rows[0]
    row_index = 1

    while True:
        if len(rows) <= row_index:
            rows.append([""] * len(header))
        row = rows[row_index]

        # 4. Check for 5 empty strings instead of 4
        if row[start:start + 5] == ["", "", "", "", ""]:
            for i in range(5):
                row[start + i] = values[i]
            break
        row_index += 1

    with open(file_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def create_consolidated_stats(run_time_file, overhead_file, max_sub_run_file, output_file):
    # 1. Check if files actually exist and have data
    for f in [run_time_file, overhead_file, max_sub_run_file]:
        if not os.path.exists(f) or os.path.getsize(f) < 20:
            print(f"Skipping consolidation: {f} is missing or empty.")
            return pd.DataFrame()

    # 2. Read and handle Run Time
    df_rt = pd.read_csv(run_time_file)
    stats_rt = df_rt.describe().T[['count', 'max', 'min', 'mean', 'std', '50%']].rename(columns={'50%': 'median'})
    stats_rt.columns = ['RT_' + col for col in stats_rt.columns]

    # 3. Read and handle Overhead
    df_oh = pd.read_csv(overhead_file)
    stats_oh = df_oh.describe().T[['count', 'max', 'min', 'mean', 'std', '50%']].rename(columns={'50%': 'median'})
    stats_oh.columns = ['OH_' + col for col in stats_oh.columns]

    # 4. Read and handle Max Sub Run
    df_msr = pd.read_csv(max_sub_run_file)
    max_msr = df_msr.max().to_frame(name='max sub run')

    # 5. Create Join Keys
    # Extract 'n_val' from RT and OH to map the correct overhead to the correct options
    stats_rt['n_val'] = stats_rt.index.map(
        lambda x: re.search(r'(\d+)', str(x)).group(1) if re.search(r'(\d+)', str(x)) else None)

    stats_oh['n_val'] = stats_oh.index.map(
        lambda x: re.search(r'(\d+)', str(x)).group(1) if re.search(r'(\d+)', str(x)) else None)

    # 6. Merge everything safely
    # Merge RT and MSR directly on their exact names (e.g., "n=5_Opt0")
    merged = pd.merge(stats_rt, max_msr, left_index=True, right_index=True, how='left')

    # Reset index temporarily to keep the names (like "n=5_Opt0") safe in a column called "Configuration"
    merged = merged.reset_index().rename(columns={'index': 'Configuration'})

    # Merge the Overhead stats using the 'n_val' key (e.g., mapping n=5 overhead to all n=5 options)
    merged = pd.merge(merged, stats_oh, on='n_val', how='left')

    # 7. Cleanup and Save
    merged.set_index('Configuration', inplace=True)
    merged.drop(columns=['n_val'], inplace=True)  # Clean up the helper column

    merged.to_csv(output_file)
    return merged