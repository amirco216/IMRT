import time
import random
from time import process_time
from turtledemo.penrose import start

import numpy as np
from typing import List, Tuple
import gurobipy as gp
from gurobipy import Model, GRB

# Import the graphs module we conceptualized earlier
import graphs


def min_cost_flow(
        edges: List[Tuple[int, int]],
        costs: List[float],
        demands: List[float],
        enviroment: gp.Env,
        networkAlg: int
) -> Tuple[float, List[float], float]:
    """
    Solves the minimum cost flow problem and extracts the primal realization.
    """
    start_time = time.perf_counter()

    m = Model(env=enviroment)
    m.setParam("NetworkAlg", networkAlg)

    # Flow variables x[k] for each edge k
    x = m.addVars(len(edges), lb=0.0, name="x")

    # Objective: minimize total cost
    m.setObjective(
        sum(costs[k] * x[k] for k in range(len(edges))),
        GRB.MINIMIZE
    )

    # Flow conservation constraints
    flow_constraints = []
    for i in range(len(demands)):
        incoming = [x[k] for k, (u, v) in enumerate(edges) if v == i]
        outgoing = [x[k] for k, (u, v) in enumerate(edges) if u == i]
        constr = m.addConstr(
            sum(incoming) - sum(outgoing) == demands[i],
            name=f"flow_balance_{i}"
        )
        flow_constraints.append(constr)

    # Solve the model
    m.optimize()

    # Calculate the elapsed time for the solver
    solve_time = time.perf_counter() - start_time

    if m.Status != GRB.OPTIMAL:
        print(f"Model not solved optimally. Status = {m.Status}")
        return float("inf"), [], solve_time

    # Extract the primal solution (delta*) using the Pi attribute (shadow price)
    delta_stars = [c.Pi for c in flow_constraints]

    return float(m.ObjVal), delta_stars, solve_time


def run_mcf(
        n: int,
        edges: list,
        d_v_u: list,
        v_u_up: list,
        v_u_down: list,
        gamma: float,
        sigma: float,
        mu: float,
        enviroment: gp.Env = None,
        networkAlg: bool = False
) -> Tuple[float, List[float], float]:
    start = time.time()
    """
    Wrapper for the standard graph min-cost flow execution.
    """
    demands = graphs.set_demands(mu, d_v_u)
    unit_costs = graphs.set_costs(n, gamma, sigma, edges, v_u_down, v_u_up)

    down = []
    for i in range(len(v_u_down[0])):
        down.append(v_u_down[0][i])
        down.append(v_u_down[1][i])

    sum_left = sum(demands[i] * down[i] for i in range(len(down)))
    min_cost, delta_stars, solve_time = min_cost_flow(
        edges, unit_costs, demands, enviroment=enviroment, networkAlg=int(networkAlg)
    )
    return (min_cost + sum_left), delta_stars, time.time()-start


def run_transport(
        n: int,
        edges: tuple,
        costs: tuple,
        d_v_u: list,
        v_u_up: list,
        v_u_down: list,
        gamma: float,
        sigma: float,
        mu: float,
        enviroment: gp.Env = None,
        networkAlg: bool = False
) -> Tuple[float, List[float], float]:
    start = time.time()
    """
    Wrapper for the shortest path graph min-cost flow execution.
    """
    demands = graphs.set_demands(mu, d_v_u)

    if demands[2 * n] <= 0:
        run_edges = edges[0]
        run_costs = costs[0]
    else:
        run_edges = edges[1]
        run_costs = costs[1]

    down = []
    for i in range(len(v_u_down[0])):
        down.append(v_u_down[0][i])
        down.append(v_u_down[1][i])

    sum_left = sum(demands[i] * down[i] for i in range(len(down)))
    min_cost, delta_stars, solve_time = min_cost_flow(
        run_edges, run_costs, demands, enviroment=enviroment, networkAlg=int(networkAlg)
    )

    if min_cost == 0 or sum_left == 0:
        return -1.0, [], solve_time
    return (min_cost + sum_left), delta_stars, time.time()-start


def run_basic(n, gamma, sigma, v_u_up, v_u_down, d_v_u, mu, enviroment):
    start = time.time()

    m = gp.Model(env=enviroment)
    m.setParam("outputFlag", 0)
    m.ModelSense = GRB.MAXIMIZE

    # Ensure inputs are numpy arrays for native Gurobi MVar compatibility
    d_v = np.array(d_v_u[0])
    d_u = np.array(d_v_u[1])

    v_lb = np.array(v_u_down[0])
    v_ub = np.array(v_u_up[0])
    u_lb = np.array(v_u_down[1])
    u_ub = np.array(v_u_up[1])

    # 1. USE DIRECT BOUNDS (lb/ub)
    v = m.addMVar(n, lb=v_lb, ub=v_ub, name="v", obj=d_v)
    u = m.addMVar(n, lb=u_lb, ub=u_ub, name="u", obj=-mu * d_u)

    # 2. VECTORIZED CONSTRAINTS (No Python 'for' loops!)
    m.addConstr(u - v <= gamma, name="uv_gamma_pos")
    m.addConstr(v - u <= gamma, name="uv_gamma_neg")

    # 3. VECTORIZED SLICING FOR SMOOTHNESS CONSTRAINTS
    m.addConstr(v[1:] - v[:-1] <= sigma, name="v_smooth_pos")
    m.addConstr(v[:-1] - v[1:] <= sigma, name="v_smooth_neg")
    m.addConstr(u[1:] - u[:-1] <= sigma, name="u_smooth_pos")
    m.addConstr(u[:-1] - u[1:] <= sigma, name="u_smooth_neg")

    m.optimize()

    return m.ObjVal, time.time() - start

def all_run(n: int, sub_runs: int, seed: int) -> Tuple[List[float], List[float], float]:
    """
    Executes the 4 solver options for a given number of sub_runs.
    Option 0: Standard min-cost flow (NetworkAlg=False)
    Option 1: Shortest Path formulation (NetworkAlg=False)
    Option 2: Standard min-cost flow (NetworkAlg=True)
    Option 3: Shortest Path formulation (NetworkAlg=True)
    """
    enviroment = gp.Env(empty=True)

    # Set parameters BEFORE starting the environment
    enviroment.setParam('OutputFlag', 0)
    enviroment.setParam('Threads', 1)
    enviroment.start()

    random.seed(seed)

    time_log = [[], [], [], [], []]
    max_sub_run = [0.0, 0.0, 0.0, 0.0, 0.0]

    # Calculate Overhead Data
    start_time_overhead = time.perf_counter()
    edges = graphs.set_edges(n)
    all_edges = graphs.set_shortest_path_edges(n)

    delta = random.uniform(0.08, 0.12)
    gamma = random.uniform(0.2, 0.3)
    sigma = random.uniform(0.01, 0.03)
    mu = round(random.uniform(1.08, 1.15), 2)

    v_u_up, v_u_down = graphs.set_phi_up_down(n, delta, sigma)
    costs = graphs.set_costs(n, gamma, sigma, edges, v_u_down, v_u_up)
    all_costs = graphs.set_shortest_paths_costs(n, edges, costs)

    overhead_time = time.perf_counter() - start_time_overhead

    # Execute the Sub-runs
    for j in range(sub_runs):
        d_v_u = graphs.set_D(n)

        # Option 0
        val0, delta0, t0 = run_mcf(n, edges, d_v_u, v_u_up, v_u_down, gamma, sigma, mu, enviroment=enviroment,
                               networkAlg=False)

        # Option 1
        val1, delta1, t1 = run_transport(n, all_edges, all_costs, d_v_u, v_u_up, v_u_down, gamma, sigma, mu,
                                             enviroment=enviroment, networkAlg=False)

        # Option 2
        val2, delta2, t2 = run_mcf(n, edges, d_v_u, v_u_up, v_u_down, gamma, sigma, mu, enviroment=enviroment,
                               networkAlg=True)

        # Option 3
        val3, delta3, t3 = run_transport(n, all_edges, all_costs, d_v_u, v_u_up, v_u_down, gamma, sigma, mu,
                                             enviroment=enviroment, networkAlg=True)
        val4, t4 = run_basic(n, gamma, sigma, v_u_up, v_u_down, d_v_u, mu, enviroment = enviroment)
        current_times = [t0, t1, t2, t3, t4]


        # Track times
        for i in range(5):
            time_log[i].append(current_times[i])
            if max_sub_run[i] < current_times[i]:
                max_sub_run[i] = current_times[i]

    # Sum up the times for each option
    total_time_log = [float(np.sum(np.array(time_log[i]))) for i in range(5)]

    return total_time_log, max_sub_run, overhead_time