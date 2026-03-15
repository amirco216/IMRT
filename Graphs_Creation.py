import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
import numpy as np
import warnings

# --- 1. Suppress Warnings ---
# The warnings you are seeing are due to internal compatibility issues between
# newer Pandas versions and Seaborn. The safest way to "fix" them without
# waiting for a library update is to suppress them or clean the data explicitly.
warnings.simplefilter(action='ignore', category=FutureWarning)
pd.options.mode.use_inf_as_na = True  # To handle the specific inf deprecation if possible, though suppression is better.

# Load Data
df_runtime = pd.read_csv('Run_time.csv')
df_overhead = pd.read_csv('Overhead.csv')

# --- 2. Data Cleaning (Explicitly handle Infs) ---
# This addresses "Convert inf values to NaN before operating"
df_runtime.replace([np.inf, -np.inf], np.nan, inplace=True)
df_overhead.replace([np.inf, -np.inf], np.nan, inplace=True)

# --- Data Preparation ---
for col in df_runtime.columns:
    if 'transport' in col.lower():
        match = re.search(r'n\s*=\s*(\d+)', col)
        if match:
            n_val = match.group(1)
            overhead_col = f'n={n_val}'
            if overhead_col in df_overhead.columns:
                df_runtime[col] = df_runtime[col] + df_overhead[overhead_col]

# Reshape to Long Format
data_list = []
for col in df_runtime.columns:
    match = re.match(r'(.+)_(\d+)\s+n\s*=\s*(\d+)', col)
    if match:
        algo_base = match.group(1).strip()
        variant = match.group(2).strip()
        n_val = int(match.group(3))

        # Drop NaNs explicitly here as well
        values = df_runtime[col].dropna().values

        for val in values:
            data_list.append({
                'Method': f"{algo_base}_{variant}",
                'Algorithm': algo_base,
                'Variant': variant,
                'n': n_val,
                'Runtime': val
            })

df_long = pd.DataFrame(data_list)


# --- Graph Definitions ---

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
import numpy as np
import warnings

# Suppress warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Load Data
df_runtime = pd.read_csv('Run_time.csv')
df_overhead = pd.read_csv('Overhead.csv')

# Clean Data
df_runtime.replace([np.inf, -np.inf], np.nan, inplace=True)
df_overhead.replace([np.inf, -np.inf], np.nan, inplace=True)

# Data Preparation
for col in df_runtime.columns:
    if 'transport' in col.lower():
        match = re.search(r'n\s*=\s*(\d+)', col)
        if match:
            n_val = match.group(1)
            overhead_col = f'n={n_val}'
            if overhead_col in df_overhead.columns:
                df_runtime[col] = df_runtime[col] + df_overhead[overhead_col]

# Reshape
data_list = []
for col in df_runtime.columns:
    match = re.match(r'(.+)_(\d+)\s+n\s*=\s*(\d+)', col)
    if match:
        algo_base = match.group(1).strip()
        variant = match.group(2).strip()
        n_val = int(match.group(3))

        values = df_runtime[col].dropna().values
        for val in values:
            data_list.append({
                'Algorithm': algo_base,  # This will be the hue
                'Variant': variant,  # This will be the style
                'n': n_val,
                'Runtime': val
            })

df_long = pd.DataFrame(data_list)


# Define the modified plotting function
def plot_mean_runtime_vs_n_styled(data):
    plt.figure(figsize=(10, 6))

    # hue='Algorithm' makes same method same color
    # style='Variant' makes different variants have different line styles (solid/dashed)
    sns.lineplot(
        data=data,
        x='n',
        y='Runtime',
        hue='Algorithm',
        style='Variant',
        markers=True,
        dashes=True  # Ensures dash patterns are used
    )

    plt.title('Mean Runtime vs Input Size (n)')
    plt.xlabel('Input Size (n)')
    plt.ylabel('Time (seconds)')
    plt.grid(True)
    plt.savefig('mean_runtime_vs_n_styled.png')


# Execute

def plot_runtime_boxplot(data):
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=data, x='n', y='Runtime', hue='Method')
    plt.title('Runtime Distribution by Input Size')
    plt.xlabel('Input Size (n)')
    plt.ylabel('Time (seconds)')
    plt.grid(True, axis='y')
    plt.savefig('runtime_distribution_boxplot_clean.png')


def plot_bar_comparison_n20(data):
    df_n20 = data[data['n'] == 20]
    plt.figure(figsize=(8, 6))
    sns.barplot(data=df_n20, x='Method', y='Runtime', capsize=.1)
    plt.title('Average Runtime Comparison at n=20')
    plt.xlabel('Method')
    plt.ylabel('Time (seconds)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('comparison_n20_clean.png')


# --- Execute ---
plot_mean_runtime_vs_n_styled(df_long)
#plot_runtime_boxplot(df_long)
#plot_bar_comparison_n20(df_long)

print("Graphs recreated with warnings suppressed.")