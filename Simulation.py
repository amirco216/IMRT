import numpy as np
from gurobipy import Model, GRB
import gurobipy as gp
import pandas as pd
import os
import csv
import re
from typing import List, Tuple
import random
import time
import heapq


def ___main___():
    print("Start main")

    # --- 1. DEFINE PATHS HERE (Single Source of Truth) ---
    SERVER_BASE = "/data/home/amir.cohen/Summer_Project/data"

    # New file names defined in main
    OVERHEAD_FILE = os.path.join(SERVER_BASE, "Overhead_Server.csv")
    RUNTIME_FILE = os.path.join(SERVER_BASE, "Run_time_Server.csv")
    MAX_SUB_FILE = os.path.join(SERVER_BASE, "max_sub_run_Server.csv")
    OUTPUT_FILE = os.path.join(SERVER_BASE, "Consolidated_Stats_Aligned_Server.csv")

    m = gp.Model("init_banner")
    m.setParam("Outputflag", 0)
    N = [5, 10, 20, 30]
    runs = 10
    sub_runs = 10

    for run in range(1, runs):
        for n in [5]:
            run_times, max_sub_run, overhead = all_run(n, sub_runs, run)
            print(1)

            # --- 2. PASS PATHS TO FUNCTIONS ---
            # Now passing the specific file path to each function
            save_overhead(n, overhead)
            save_block(n, run_times, RUNTIME_FILE)
            save_block(n, max_sub_run, MAX_SUB_FILE)
            # If you use save_stats_table somewhere, pass STATS_FILE to it too

    # Run the consolidation function using the variables
    final_df = create_consolidated_stats(RUNTIME_FILE, OVERHEAD_FILE, MAX_SUB_FILE, OUTPUT_FILE)

    print(f"\nSuccessfully created and saved the consolidated file: {OUTPUT_FILE}")
    print("\nPreview of the final DataFrame:")
    print(final_df.head())


def save_stats_table(s):
    """
    Saves a formatted statistics table to a text file.
    """
    # UPDATED PATH
    file_path = "/data/home/amir.cohen/Summer_Project/Stats.txt"

    lines = []
    line = (
        f"{s['worst_sub_run']:<15.4f}{s['median_overhead']:<17.4f}{s['avg_overhead']:<15.4f}"
        f"{s['std_runtime']:<15.4f}{s['median_runtime']:<18.4f}{s['avg_runtime']:<16.4f}"
        f"{s['type']:<20}{s['n']:<10}{s['runs']:<8}{s['sub_runs']:<10}"
    )
    print(line)
    lines.append(line)

    with open(file_path, "a") as f:
        f.write("\n".join(lines) + "\n")
def save_overhead(n, value):
    file_path = r"C:\Users\User\Documents\Summer_Project\Overhead.csv"
    # n → column mapping
    bin_map = {
        5:  0,
        10: 1,
        20: 2,
        30: 3,
    }

    if n not in bin_map:
        raise ValueError(f"n={n} is not in the bin map")

    column = bin_map[n]

    # Load CSV
    rows = []
    if os.path.exists(file_path):
        with open(file_path, "r", newline="") as f:
            rows = list(csv.reader(f))

    # Ensure header row exists
    if not rows:
        rows.append([])

    header = rows[0]

    # Ensure header is long enough
    while len(header) <= column:
        header.append("")

    # Find first empty row in this column
    row_index = 0
    while True:
        # Create a new row if needed
        if len(rows) <= row_index:
            rows.append([""] * len(header))

        row = rows[row_index]

        # Extend row to match header size
        while len(row) < len(header):
            row.append("")

        # If cell is empty — write value here
        if row[column] == "":
            row[column] = value
            break

        row_index += 1

    # Save CSV
    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    #print(f"Inserted n={n}, value={value} at row {row_index}, column {column}")
def save_block(n, values,file_name):
    base_path = "/data/home/amir.cohen/Summer_Project"
    file_path = os.path.join(base_path, file_name)
    if len(values) != 4:
        raise ValueError("You must pass exactly 4 values")

    # map n to column block
    bin_map = {
        5:  0,
        10: 4,
        20: 8,
        30: 12,
    }

    if n not in bin_map:
        raise ValueError(f"n={n} is not in the bin map")

    start = bin_map[n]       # first column index
    end   = start + 4        # 4 columns for this n

    # load CSV
    rows = []
    if os.path.exists(file_path):
        with open(file_path, "r", newline="") as f:
            rows = list(csv.reader(f))

    # Ensure at least one row exists
    if not rows:
        rows.append([])  # header row

    # Extend header to cover all columns
    header = rows[0]
    while len(header) < end:
        header.append("")

    # Start from row 1 (row 0 is header)
    row_index = 1
    while True:
        # Add new row if needed
        if len(rows) <= row_index:
            rows.append([""] * len(header))

        row = rows[row_index]

        # Extend row to match header
        while len(row) < len(header):
            row.append("")

        # Check if block is empty
        if row[start:start+4] == ["","","",""]:
            # Insert values
            for i in range(4):
                row[start + i] = values[i]
            break  # done
        else:
            # Move to next row
            row_index += 1

    # Save back
    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    #print(f"Inserted values for n={n} into row {row_index}, columns {start}-{end-1} into {file_name}")

def run(n: int,
        edges: list[tuple[int,int]],
        d_v_u: list[list[float]],
        v_u_up: list[list[float]],
        v_u_down: list[list[float]],
        gamma: float,
        sigma: float,
        mu: float,
        enviroment = None,
        networkAlg: bool = False) -> float:
    r"""
    :param n: the number of fractions
    :param edges: a vector of tuples (start,end) where v1 = 0, v2 = 2 ...,vn = n2-2, u1 = 1, u2 = 3 ..., un = 2n-1,
     auxilery node a = 2n.
    :param d_v_u: d_v_u[0][f] is the values of d_vf and d_v_u[1][f] is the values of d_uf
    :param v_u_up: v_u_up[0][f] is the values of \bar{phi_vf} and v_u_up[1][f] is the values of \bar{phi_uf}
    :param v_u_down: v_u_down[0][f] is the values of \underline{phi_vf} and v_u_up[1][f] is the values of \underline{phi_uf}
    :param gamma: the distance function between u and v
    :param sigma: the max difference from one fraction to the next
    :param mu: the homogeneity factor
    :param optimods: using optimods or regular gurobi
    :return: the value of the min cost flow algorithm
    """
    demands = set_demands(mu, d_v_u)
    unit_costs = set_costs(n, gamma, sigma, edges, v_u_down, v_u_up)
    down = []
    for i in range(len(v_u_down[0])):
        down.append(v_u_down[0][i])
        down.append(v_u_down[1][i])
    sum_left =sum(demands[i]*down[i] for i in range(len(down)))
    min_cost = min_cost_flow(edges,unit_costs,demands, enviroment=enviroment,networkAlg=int(networkAlg))
    if min_cost == 0 or sum_left == 0:
        return -1
    return min_cost + sum_left

def run_shortest_path(n: int,
        edges: tuple[list[tuple[int,int]],list[tuple[int,int]]],
        costs: tuple[list[tuple[float,float]],list[tuple[float,float]]],
        d_v_u: list[list[float]],
        v_u_up: list[list[float]],
        v_u_down: list[list[float]],
        gamma: float,
        sigma: float,
        mu: float,
        enviroment = None,
        networkAlg: bool = False) -> float:
    r"""
    :param n: the number of fractions
    :param edges: 2 lists of tuples (start,end) where v1 = 0, v2 = 2 ...,vn = n2-2, u1 = 1, u2 = 3 ..., un = 2n-1,
     auxilery node a = 2n. where each supply i connected to each demand, one list for a demand and the other for supply
    :param d_v_u: d_v_u[0][f] is the values of d_vf and d_v_u[1][f] is the values of d_uf
    :param v_u_up: v_u_up[0][f] is the values of \bar{phi_vf} and v_u_up[1][f] is the values of \bar{phi_uf}
    :param v_u_down: v_u_down[0][f] is the values of \underline{phi_vf} and v_u_up[1][f] is the values of \underline{phi_uf}
    :param gamma: the distance function between u and v
    :param sigma: the max difference from one fraction to the next
    :param mu: the homogenuity factor
    :param optimods: using optimods or regular gurobi
    :return: the value of the min cost flow algorithm
    """
    demands = set_demands(mu, d_v_u)
    if demands[2*n] <= 0:
        run_edges = edges[0]
        run_costs = costs[0]
    else:
        run_edges = edges[1]
        run_costs = costs[1]
    down = []
    for i in range(len(v_u_down[0])):
        down.append(v_u_down[0][i])
        down.append(v_u_down[1][i])
    sum_left =sum(demands[i]*down[i] for i in range(len(down)))
    min_cost = min_cost_flow(run_edges,run_costs,demands,enviroment=enviroment, networkAlg=int(networkAlg))
    if min_cost == 0 or sum_left == 0:
        return -1
    return min_cost + sum_left

def run_basic(n,gamma,sigma,v_u_up,v_u_down,d_v_u,mu):
    m = gp.Model("Basic")
    m.setParam("outputFlag", 0)
    m.ModelSense = GRB.MAXIMIZE
    d_v = np.array(d_v_u[0])
    d_u = np.array(d_v_u[1])
    v = m.addMVar(n, name="v", obj = d_v)
    u = m.addMVar(n, name="v", obj=-mu*d_u)
    positive = v*d_v
    negative = -mu*u*d_u
    # 3. Set the objective function
    #m.setObjective(v.prod(d_v) -mu*u.prod(d_u), GRB.MAXIMIZE)

    idx = range(0, n)

    # vectorized-ish constraint additions (these work)
    m.addConstrs((v[i] <= v_u_up[0][i] for i in idx), name="v_up")
    m.addConstrs((v[i] >= v_u_down[0][i] for i in idx), name="v_low")
    m.addConstrs((u[i] <= v_u_up[1][i] for i in idx), name="u_up")
    m.addConstrs((u[i] >= v_u_down[1][i] for i in idx), name="u_low")

    m.addConstrs((u[i] - v[i] <= gamma for i in idx), name="uv_gamma_pos")
    m.addConstrs((v[i] - u[i] <= gamma for i in idx), name="uv_gamma_neg")
    idx = range(1,n)
    m.addConstrs((v[i] - v[i - 1] <= sigma for i in idx[1:]), name="v_smooth_pos")
    m.addConstrs((v[i - 1] - v[i] <= sigma for i in idx[1:]), name="v_smooth_neg")
    m.addConstrs((u[i] - u[i - 1] <= sigma for i in idx[1:]), name="u_smooth_pos")
    m.addConstrs((u[i - 1] - u[i] <= sigma for i in idx[1:]), name="u_smooth_neg")
    # 5. Optimize the model
    m.optimize()
    return m.ObjVal

def set_shortest_paths_costs(
    n: int,
    edges: List[Tuple[int, int]],
    costs: List[float]) -> List[List[float]]:
    """
    edges: list of (u, v) directed edges
    costs: list of edge weights (same order as edges)
    n:     your parameter -> number of *pairs*
           total nodes = 2*n + 1, indexed 0..2n

    Returns:
        dist[i][j] = shortest distance from i to j
                     (size = (2n+1) x (2n+1))
    """

    N = 2*n + 1  # number of nodes: 0..2n

    # Build adjacency list
    graph = {i: [] for i in range(N)}
    for (u, v), c in zip(edges, costs):
        graph[u].append((v, c))
    def dijkstra(start: int) -> tuple[List[float],list[float]]:
        """Return shortest distance from start to all nodes."""
        dist = [float('inf')] * N
        dist[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in graph[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    costs_a_supply = []
    costs_a_demand = []
    for i in range(n):
        dist_from_i = dijkstra(2*i+1)
        for j in range(n):
            costs_a_supply.append(dist_from_i[2 * j])
            costs_a_demand.append(dist_from_i[2 * j])
        costs_a_demand.append(dist_from_i[2 * n])
    costs_a_supply += dijkstra(2 * n)[:-1:2]
    return costs_a_supply, costs_a_demand
def min_cost_flow(
    edges: List[Tuple[int, int]],  # list of directed edges (u,v)
    costs: List[float],            # cost per edge, same order as edges
    demands: List[float],       # supply/demand per node, node i = demands[i]
    enviroment,
    networkAlg: int
) -> float:                        # returns the optimal objective value
    #Nodes
    m = Model(env=enviroment)
    m.setParam("NetworkAlg", networkAlg)
    # Flow variables x[k] for each edge k
    x = m.addVars(len(edges), lb=0.0, name="x")  # gurobipy.tupledict of Var


    # Objective: minimize total cost
    m.setObjective(
        sum(costs[k] * x[k] for k in range(len(edges))),  # LinExpr
        GRB.MINIMIZE
    )
    # Flow conservation constraints
    for i in range(len(demands)):
        incoming = [x[k] for k,(u,v) in enumerate(edges) if v == i]
        outgoing = [x[k] for k,(u,v) in enumerate(edges) if u == i]
        m.addConstr(
            sum(incoming) - sum(outgoing) == demands[i],  # LinExpr == float
            name=f"flow_balance_{i}"
        )

    # Solve the model
    m.optimize()
    # Return optimal objective value (float)
    if m.Status != GRB.OPTIMAL:
        print("Model not solved optimally. Status =", m.Status)
        return float("inf")
    return float(m.ObjVal)

"""
def min_cost_flow_optimods(
    edges: List[Tuple[int, int]],  # list of directed edges (u,v)
    costs: List[float],            # cost per edge, same order as edges
    demands: List[float],       # supply/demand per node, node i = demands[i-1]
) -> float:
    edge_data = pd.DataFrame({
        "source": [s for s, t in edges],
        "target": [t for s, t in edges],
        "capacity":[GRB.INFINITY for i in range(len(costs))],
        "cost": costs
    })
    # set the index like gurobi_optimods
    edge_data = edge_data.set_index(["source", "target"])
    node_data = pd.DataFrame({
        "node": range(len(demands)),
        "demand": demands
    }).set_index("node")
    obj = min_cost_flow_pandas(edge_data, node_data, verbose=False)
    return obj[0]
"""

def set_D(n: int) -> list[list[float]]:
    # Create a 2 × n list filled with zeros
    d_v_u = [[0.0 for _ in range(n)] for _ in range(2)]

    # Start values
    #d_v_u[0][0] = random.uniform(0.5, 0.7)
    #d_v_u[1][0] = random.uniform(0.5, 0.7)

    # Fill the sequence with random increments
    for i in range(0, n):
        d_v_u[0][i] = round(random.uniform(0.5, 0.7),10)  # normal distribution
        d_v_u[1][i] = round(random.uniform(0.5, 0.7),10)

    return d_v_u


def set_phi_up_down(n: int,
                    delta: float,
                    sigma: float) -> tuple[list[list[float]],list[list[float]]]:
    # random starting point hat_v_u, diff between hat_v and hat_u is stricty less then gamma
    hat_v_u = [
        random.uniform(0.5, 0.7),
        random.uniform(0.5, 0.7)
    ]
    # create two 2×n matrices filled with zeros
    v_u_up = [[0.0 for _ in range(n)] for _ in range(2)]
    v_u_down = [[0.0 for _ in range(n)] for _ in range(2)]
    r""" 
       bacuse we do not know the values of every gamma yet, we will assign in random with veriation
    """
    # first column

    other_gammas_v = min(max(0, random.gauss(0,0.01)),delta)
    other_gammas_u = min(max(0, random.gauss(0,0.01)),delta)
    v_u_up[0][0]   = min(hat_v_u[0] + delta - other_gammas_v,1)
    v_u_up[1][0]   = min(hat_v_u[1] + delta - other_gammas_u,1)
    v_u_down[0][0] = max(hat_v_u[0] - delta + other_gammas_v,0)
    v_u_down[1][0] = max(hat_v_u[1] - delta + other_gammas_u,0)
    # fill remaining columns
    for i in range(1, n):
        # up
        v_u_up[0][i] = min(v_u_up[0][i-1] + sigma, 1)
        v_u_up[1][i] = min(v_u_up[1][i-1] + sigma, 1)

        # down
        v_u_down[0][i] = max(0, v_u_down[0][i-1] - sigma)
        v_u_down[1][i] = max(0, v_u_down[1][i-1] - sigma)
    return v_u_up, v_u_down

def set_edges(n: int) -> list[tuple[int, int]]:
    # build start-node list (arr)
    # arr start nodes
    #arr2 end nodes
    arr = [0, 0, 0, 1, 1, 1]  # start
    for i in range(2, 2 * n - 2):
        arr.extend([i, i, i, i])
    arr.extend([2 * n - 2, 2 * n - 2, 2 * n - 2,
                2 * n - 1, 2 * n - 1, 2 * n - 1])
    arr.extend([2 * n] * (2 * n))

    # build end-node list (arr2)
    arr2 = [1, 2, 2 * n, 0, 3, 2 * n]
    for i in range(2, 2 * n - 2):
        arr2.extend([
            i + 1 - 2 * (i % 2),   # f-1 if v, f+1 if u, i.e to the one in the same fraction
            i - 2,                # f-2 the fraction before
            i + 2,                # f+2 the fraction after
            2 * n                 # go to a
        ])
    arr2.extend([
        2 * n - 1, 2 * n - 4, 2 * n,
        2 * n - 2, 2 * n - 3, 2 * n
    ])
    arr2.extend(range(0, 2 * n))

    # combine into tuples
    return list(zip(arr, arr2))

def set_shortest_path_edges(n:int) -> tuple[list[tuple[float,float]],list[tuple[float,float]]]:
    edges_a_supply = []
    edges_a_demand = []
    for i in range(n):
        for j in range(n):
            edges_a_supply.append((2*i+1, 2 * j))
            edges_a_demand.append((2*i+1, 2 * j))
        edges_a_demand.append((2*i+1, 2*n))
    edges_a_supply += [(2*n, 2 * j) for j in range(n)]
    return edges_a_supply,edges_a_demand
def set_costs(n: int,
              gamma: float,
              sigma: float,
              edges: list[tuple[int, int]],
              v_u_down: list[list[float]],
              v_u_up: list[list[float]]) -> list[float]:

    arr = []
    for i in range(0, 10 * n - 4):

        v, u = edges[i]     # unpack the tuple

        if i < 8 * n - 4:

            if u != 2 * n:

                #difference of 2, from fraction to fraction  → sigma case
                if v % 2 == u % 2:
                    cost = (sigma
                            + v_u_down[v % 2][v // 2]
                            - v_u_down[u % 2][u // 2])
                else:
                # different of 1, same fraction u and v → gamma case
                    cost = (gamma
                            + v_u_down[v % 2][v // 2]
                            - v_u_down[u % 2][u // 2])

                arr.append(cost)

            else:
                # arc going to 2n → cost = 0
                arr.append(0)

        else:
            # last arcs, arcs from auxilery to all others→ up - down
            cost = (v_u_up[u % 2][u // 2]
                    - v_u_down[u % 2][u // 2])
            arr.append(cost)

    return arr

def set_demands(mu: float,
                d_v_u: list) -> list[float]:
    # d_v_u is a 2×n list: [d_v1, -mu*d_u1, d_v2, -mu*d_u2... d_vn, -mu*d_un]
    demands = []
    for i in range(len(d_v_u[0])):
        demands.append(d_v_u[0][i])
        demands.append(-mu*d_v_u[1][i])
    demands.append(-sum(demands))
    return demands



def many_runs(n,runs,sub_runs, seed):
    random.seed(seed)
    time_log = []
    max_sub_run = 0
    edges = set_edges(n)
    all_edges = set_shortest_path_edges(n)
    overhead_time_log = []
    for i in tqdm(range(runs)):
        start_time_run = time.perf_counter()
        delta = random.uniform(0.08, 0.12)
        gamma = random.uniform(0.2, 0.3)
        sigma = random.uniform(0.01, 0.03)
        mu = round(random.uniform(1.08, 1.15),2)
        v_u_up, v_u_down = set_phi_up_down(n, delta, sigma)
        costs = set_costs(n, gamma, sigma, edges, v_u_down, v_u_up)
        all_costs = set_shortest_paths_costs(n, edges, costs)
        overhead_time_log.append(time.perf_counter() - start_time_run)
        start_time = time.perf_counter()
        for j in range(sub_runs):  # same costs, different demands each run
            d_v_u = set_D(n)
            run_val = run_shortest_path(n, all_edges, all_costs, d_v_u, v_u_up, v_u_down, gamma, sigma, mu,True)
            if run_val == -1:
                print(f"ERROR at {i}")
            if max_sub_run < time.perf_counter() - start_time:
                max_sub_run = time.perf_counter() - start_time
            start_time = time.perf_counter()
        time_log.append(time.perf_counter() - start_time_run)
    time_log = np.array(time_log)
    overhead_time_log = np.array(overhead_time_log)
    avg_overhead = np.average(overhead_time_log)
    median_overhead = np.median(overhead_time_log)
    avg_runtime = np.average(time_log)
    median_runtime = np.median(time_log)
    std_runtime = np.std(time_log)
    worst_sub_run = max_sub_run
    stats = {"n": n,
             "runs": runs,
             "sub_runs": sub_runs,
             "type": "Dijkstra2",
             "avg_runtime": avg_runtime,
             "median_runtime": median_runtime,
             "std_runtime": std_runtime,
             "avg_overhead": avg_overhead,
             "median_overhead": median_overhead,
             "worst_sub_run": worst_sub_run}
    return stats
def all_run(n,sub_runs, seed):
    enviroment = gp.Env(empty=True)

    # Set parameters BEFORE starting the environment
    enviroment.setParam('OutputFlag', 0)  # silence solver logs
    enviroment.setParam('Threads', 1)  # use 1 thread only

    enviroment.start()
    random.seed(seed)
    time_log = [[],[],[],[]]
    max_sub_run = [0,0,0,0]
    edges = set_edges(n)
    all_edges = set_shortest_path_edges(n)
    start_time_overhead = time.perf_counter()
    delta = random.uniform(0.08, 0.12)
    gamma = random.uniform(0.2, 0.3)
    sigma = random.uniform(0.01, 0.03)
    mu = round(random.uniform(1.08, 1.15),2)
    v_u_up, v_u_down = set_phi_up_down(n, delta, sigma)
    costs = set_costs(n, gamma, sigma, edges, v_u_down, v_u_up)
    all_costs = set_shortest_paths_costs(n, edges, costs)
    overhead_time = time.perf_counter() - start_time_overhead
    for j in range(sub_runs):# same costs, different demands each run
        end_time = [0,0,0,0]
        d_v_u = set_D(n)
        start_time = time.perf_counter()
        r1= run(n, edges, d_v_u, v_u_up, v_u_down, gamma, sigma, mu, enviroment=enviroment)
        end_time[0] = time.perf_counter() - start_time
        start_time = time.perf_counter()

        r2= run_shortest_path(n, all_edges, all_costs, d_v_u, v_u_up, v_u_down, gamma, sigma, mu,enviroment=enviroment)
        end_time[1] = time.perf_counter() - start_time

        start_time = time.perf_counter()
        r3= run(n, edges, d_v_u, v_u_up, v_u_down, gamma, sigma, mu,enviroment=enviroment, networkAlg=True)
        end_time[2] = time.perf_counter() - start_time

        start_time = time.perf_counter()
        r4 = run_shortest_path(n, all_edges, all_costs, d_v_u, v_u_up, v_u_down, gamma, sigma, mu,enviroment=enviroment, networkAlg=True)
        end_time[3] = time.perf_counter() - start_time
        for i in range(4):
            time_log[i].append(end_time[i])
            if max_sub_run[i] < end_time[i]:
                max_sub_run[i] = end_time[i]


    for i in range(4):
        time_log[i] = float(np.sum(np.array(time_log[i])))
    return time_log, max_sub_run, overhead_time



def many_runs_Basic(n,runs,sub_runs):
    time_log = []
    max_sub_run = 0
    overhead_time_log = []
    for i in tqdm(range(runs)):
        start_time_run = time.perf_counter()
        delta = random.uniform(0.08, 0.12)
        gamma = random.uniform(0.2, 0.3)
        sigma = random.uniform(0.01, 0.03)
        mu = random.uniform(1.08, 1.15)
        v_u_up, v_u_down = set_phi_up_down(n, delta, sigma)
        overhead_time_log.append(time.perf_counter() - start_time_run)
        start_time = time.perf_counter()
        for j in range(sub_runs):  # same costs, different demands each run
            d_v_u = set_D(n)
            run_val = run_basic(n, gamma, sigma, v_u_up, v_u_down, d_v_u, mu)
            if run_val == -1:
                print(f"ERROR at {i}")
            if max_sub_run < time.perf_counter() - start_time:
                max_sub_run = time.perf_counter() - start_time
            start_time = time.perf_counter()
        time_log.append(time.perf_counter() - start_time_run)
    time_log = np.array(time_log)
    overhead_time_log = np.array(overhead_time_log)
    avg_overhead = np.average(overhead_time_log)
    median_overhead = np.median(overhead_time_log)
    avg_runtime = np.average(time_log)
    median_runtime = np.median(time_log)
    std_runtime = np.std(time_log)
    worst_sub_run = max_sub_run
    stats = {"n": n,
             "runs": runs,
             "sub_runs": sub_runs,
             "type": "Basic",
             "avg_runtime": avg_runtime,
             "median_runtime": median_runtime,
             "std_runtime": std_runtime,
             "avg_overhead": avg_overhead,
             "median_overhead": median_overhead,
             "worst_sub_run": worst_sub_run}
    return stats



def create_consolidated_stats(run_time_file, overhead_file, max_sub_run_file,
                              output_file='Consolidated_Stats_Aligned.csv'):
    """
    Loads three performance metrics CSVs, calculates descriptive statistics,
    aligns the data based on the 'n' group in the column headers, and
    saves the result to a single consolidated CSV file.
    """

    # --- 1. Load and Calculate Statistics ---

    # Load Run Time data and calculate full descriptive statistics
    df_rt_raw = pd.read_csv(run_time_file)
    stats_run_time = df_rt_raw.describe().T
    stats_run_time = stats_run_time[['count', 'max', 'min', 'mean', 'std', '50%']]
    stats_run_time = stats_run_time.rename(columns={'50%': 'median'})
    stats_run_time.columns = ['RT_' + col for col in stats_run_time.columns]

    # Load Overhead data and calculate full descriptive statistics
    df_oh_raw = pd.read_csv(overhead_file)
    stats_overhead = df_oh_raw.describe().T
    stats_overhead = stats_overhead[['count', 'max', 'min', 'mean', 'std', '50%']]
    stats_overhead = stats_overhead.rename(columns={'50%': 'median'})
    stats_overhead.columns = ['OH_' + col for col in stats_overhead.columns]

    # Load Max Sub Run data and calculate only the max value
    df_msr_raw = pd.read_csv(max_sub_run_file)
    max_values_msr = df_msr_raw.max().to_frame(name='max sub run')
    max_values_msr.columns = ['MSR_max_value']  # Temporary name for internal merging

    # --- 2. Create Alignment Keys and Merge ---

    # Merge Run Time and Max Sub Run Stats (they share the same column names)
    df_rt_msr = stats_run_time.join(max_values_msr, how='inner')

    # Function to extract 'n=X' group identifier from column names
    def extract_n_group(index_name):
        # Finds 'n = XX' or 'n = X' pattern
        match = re.search(r'n = (\d+)', index_name)
        if match:
            return f'n={match.group(1)}'
        return None

    # Create the merge key for the RT/MSR data
    df_rt_msr['n_group'] = df_rt_msr.index.map(extract_n_group)
    df_rt_msr = df_rt_msr.dropna(subset=['n_group'])

    # Create the merge key for the Overhead data
    stats_overhead['n_group'] = stats_overhead.index

    # Prepare for merge by resetting index and saving original column names
    original_index_name = df_rt_msr.index.name
    df_rt_msr = df_rt_msr.reset_index().rename(columns={'index': original_index_name})

    # Perform the merge based on the common 'n_group' key
    consolidated_df_aligned = pd.merge(
        df_rt_msr,
        stats_overhead,
        on='n_group',
        how='left'
    )

    # --- 3. Final Cleanup and Saving ---

    # Set the index back to the original column identifiers
    consolidated_df_aligned = consolidated_df_aligned.set_index(original_index_name)

    # Drop the temporary key column
    consolidated_df_aligned = consolidated_df_aligned.drop(columns=['n_group'])

    # Final column rename as requested
    consolidated_df_aligned = consolidated_df_aligned.rename(columns={'MSR_max_value': 'max sub run'})

    # Save the final DataFrame to CSV
    consolidated_df_aligned.to_csv(output_file)

    return consolidated_df_aligned


# --- Execution ---
# Define the filenames (assuming they are in the same directory as the script)

___main___()
