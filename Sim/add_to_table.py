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
    if len(values) != 4: raise ValueError("You must pass exactly 4 values")
    bin_map = {5: 0, 10: 4, 20: 8, 30: 12}
    if n not in bin_map: raise ValueError(f"n={n} is not in the bin map")
    start, end = bin_map[n], bin_map[n] + 4

    rows = []
    if os.path.exists(file_path):
        with open(file_path, "r", newline="") as f:
            rows = list(csv.reader(f))

    # Create header if file is new
    if not rows:
        header = []
        for val in [5, 10, 20, 30]:
            header.extend([f"n={val}_Opt0", f"n={val}_Opt1", f"n={val}_Opt2", f"n={val}_Opt3"])
        rows.append(header)

    header = rows[0]
    row_index = 1
    while True:
        if len(rows) <= row_index: rows.append([""] * len(header))
        row = rows[row_index]
        if row[start:start + 4] == ["", "", "", ""]:
            for i in range(4): row[start + i] = values[i]
            break
        row_index += 1

    with open(file_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def create_consolidated_stats(run_time_file, overhead_file, max_sub_run_file, output_file):
    # 1. Check if files actually exist and have data [cite: 13, 20]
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

    # 5. The Fix: Create a join key that works for both styles
    # Extracts the digits from strings like 'n = 5_0' or 'n=5'
    stats_rt['n_val'] = stats_rt.index.map(
        lambda x: re.search(r'(\d+)', str(x)).group(1) if re.search(r'(\d+)', str(x)) else None)
    stats_oh['n_val'] = stats_oh.index.map(
        lambda x: re.search(r'(\d+)', str(x)).group(1) if re.search(r'(\d+)', str(x)) else None)
    max_msr['n_val'] = max_msr.index.map(
        lambda x: re.search(r'(\d+)', str(x)).group(1) if re.search(r'(\d+)', str(x)) else None)

    # 6. Merge everything
    merged = pd.merge(stats_rt, stats_oh, on='n_val', how='inner')
    merged = pd.merge(merged, max_msr, on='n_val', how='inner')

    merged.set_index('n_val', inplace=True)
    merged.to_csv(output_file)
    return merged