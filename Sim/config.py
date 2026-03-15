import os
BASE_SEED = 0
# Added "/Sim" to match your actual folder structure
SERVER_BASE = "/data/home/amir.cohen/Summer_Project/Sim/stats"

OVERHEAD_FILE = os.path.join(SERVER_BASE, "Overhead_Server.csv")
RUNTIME_FILE = os.path.join(SERVER_BASE, "Run_time_Server.csv")
MAX_SUB_FILE = os.path.join(SERVER_BASE, "max_sub_run_Server.csv")
OUTPUT_FILE = os.path.join(SERVER_BASE, "Consolidated_Stats_Aligned_Server.csv")

# --- EXPERIMENT PARAMETERS ---
N_VALUES = [5, 10, 20, 30]
RUNS = 1000
SUB_RUNS = 1000