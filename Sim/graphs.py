import random
import heapq
from typing import List, Tuple


def set_D(n: int) -> list[list[float]]:
    d_v_u = [[0.0 for _ in range(n)] for _ in range(2)]
    for i in range(0, n):
        d_v_u[0][i] = round(random.uniform(0.5, 0.7), 10)
        d_v_u[1][i] = round(random.uniform(0.5, 0.7), 10)
    return d_v_u


def set_phi_up_down(n: int, delta: float, sigma: float) -> tuple[list[list[float]], list[list[float]]]:
    hat_v_u = [random.uniform(0.5, 0.7), random.uniform(0.5, 0.7)]
    v_u_up = [[0.0 for _ in range(n)] for _ in range(2)]
    v_u_down = [[0.0 for _ in range(n)] for _ in range(2)]

    other_gammas_v = min(max(0, random.gauss(0, 0.01)), delta)
    other_gammas_u = min(max(0, random.gauss(0, 0.01)), delta)
    v_u_up[0][0] = min(hat_v_u[0] + delta - other_gammas_v, 1)
    v_u_up[1][0] = min(hat_v_u[1] + delta - other_gammas_u, 1)
    v_u_down[0][0] = max(hat_v_u[0] - delta + other_gammas_v, 0)
    v_u_down[1][0] = max(hat_v_u[1] - delta + other_gammas_u, 0)

    for i in range(1, n):
        v_u_up[0][i] = min(v_u_up[0][i - 1] + sigma, 1)
        v_u_up[1][i] = min(v_u_up[1][i - 1] + sigma, 1)
        v_u_down[0][i] = max(0, v_u_down[0][i - 1] - sigma)
        v_u_down[1][i] = max(0, v_u_down[1][i - 1] - sigma)
    return v_u_up, v_u_down


def set_edges(n: int) -> list[tuple[int, int]]:
    arr = [0, 0, 0, 1, 1, 1]
    for i in range(2, 2 * n - 2):
        arr.extend([i, i, i, i])
    arr.extend([2 * n - 2, 2 * n - 2, 2 * n - 2, 2 * n - 1, 2 * n - 1, 2 * n - 1])
    arr.extend([2 * n] * (2 * n))

    arr2 = [1, 2, 2 * n, 0, 3, 2 * n]
    for i in range(2, 2 * n - 2):
        arr2.extend([i + 1 - 2 * (i % 2), i - 2, i + 2, 2 * n])
    arr2.extend([2 * n - 1, 2 * n - 4, 2 * n, 2 * n - 2, 2 * n - 3, 2 * n])
    arr2.extend(range(0, 2 * n))
    return list(zip(arr, arr2))


def set_shortest_path_edges(n: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    edges_a_supply, edges_a_demand = [], []
    for i in range(n):
        for j in range(n):
            edges_a_supply.append((2 * i + 1, 2 * j))
            edges_a_demand.append((2 * i + 1, 2 * j))
        edges_a_demand.append((2 * i + 1, 2 * n))
    edges_a_supply += [(2 * n, 2 * j) for j in range(n)]
    return edges_a_supply, edges_a_demand


def set_costs(n: int, gamma: float, sigma: float, edges: list[tuple[int, int]], v_u_down: list[list[float]],
              v_u_up: list[list[float]]) -> list[float]:
    arr = []
    for i in range(0, 10 * n - 4):
        v, u = edges[i]
        if i < 8 * n - 4:
            if u != 2 * n:
                if v % 2 == u % 2:
                    cost = (sigma + v_u_down[v % 2][v // 2] - v_u_down[u % 2][u // 2])
                else:
                    cost = (gamma + v_u_down[v % 2][v // 2] - v_u_down[u % 2][u // 2])
                arr.append(cost)
            else:
                arr.append(0)
        else:
            cost = (v_u_up[u % 2][u // 2] - v_u_down[u % 2][u // 2])
            arr.append(cost)
    return arr


def set_demands(mu: float, d_v_u: list) -> list[float]:
    demands = []
    for i in range(len(d_v_u[0])):
        demands.append(d_v_u[0][i])
        demands.append(-mu * d_v_u[1][i])
    demands.append(-sum(demands))
    return demands


def set_shortest_paths_costs(n: int, edges: List[Tuple[int, int]], costs: List[float]) -> tuple[
    List[float], List[float]]:
    N = 2 * n + 1
    graph = {i: [] for i in range(N)}
    for (u, v), c in zip(edges, costs):
        graph[u].append((v, c))

    def dijkstra(start: int) -> List[float]:
        dist = [float('inf')] * N
        dist[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]: continue
            for v, w in graph[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    costs_a_supply, costs_a_demand = [], []
    for i in range(n):
        dist_from_i = dijkstra(2 * i + 1)
        for j in range(n):
            costs_a_supply.append(dist_from_i[2 * j])
            costs_a_demand.append(dist_from_i[2 * j])
        costs_a_demand.append(dist_from_i[2 * n])
    costs_a_supply += dijkstra(2 * n)[:-1:2]
    return costs_a_supply, costs_a_demand