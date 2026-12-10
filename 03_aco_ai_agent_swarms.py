"""Program 3: Ant Colony Optimization for Autonomous AI Agent Swarms (50-Node TSP)."""

import math
import random


def generate_agent_waypoints(num_nodes, grid_size=95.0, seed=61):
    """Generate 2D coordinates for autonomous AI agent swarm waypoints."""
    random.seed(seed)
    return [
        (random.uniform(0.0, grid_size), random.uniform(0.0, grid_size))
        for _ in range(num_nodes)
    ]


def build_distance_matrix(coords):
    """Compute pairwise Euclidean distances between all waypoint nodes."""
    n = len(coords)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        x1, y1 = coords[i]
        for j in range(i + 1, n):
            x2, y2 = coords[j]
            d = math.hypot(x1 - x2, y1 - y2)
            dist[i][j] = d
            dist[j][i] = d
    return dist


def run_aco_tsp(
    dist,
    ants=30,
    iterations=10,
    alpha=1.0,
    beta=2.0,
    rho=0.1,
    q=1000.0,
):
    """Run Ant Colony Optimization and return best tour, best cost, and iteration history."""
    n = len(dist)
    pheromone = [[1.0] * n for _ in range(n)]
    best_cost = float("inf")
    best_path = None
    cost_history = []

    def choose_next(current, candidates):
        weights = []
        for c in candidates:
            tau = pheromone[current][c] ** alpha
            eta = (1.0 / max(dist[current][c], 1e-6)) ** beta
            weights.append(tau * eta)
        return random.choices(candidates, weights=weights, k=1)[0]

    for _ in range(iterations):
        colony_tours = []
        for _ in range(ants):
            unvisited = set(range(1, n))
            path = [0]
            curr = 0
            cost = 0.0

            while unvisited:
                nxt = choose_next(curr, list(unvisited))
                cost += dist[curr][nxt]
                path.append(nxt)
                unvisited.remove(nxt)
                curr = nxt

            cost += dist[curr][0]
            path.append(0)
            colony_tours.append((path, cost))

            if cost < best_cost:
                best_cost = cost
                best_path = path[:]

        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= 1.0 - rho

        for path, cost in colony_tours:
            deposit = q / cost
            for k in range(len(path) - 1):
                u, v = path[k], path[k + 1]
                pheromone[u][v] += deposit
                pheromone[v][u] += deposit

        cost_history.append(round(best_cost))

    return best_path, round(best_cost), cost_history


if __name__ == "__main__":
    nodes = 50
    iterations = 10
    alpha = 1.0
    beta = 2.0
    rho = 0.1
    q = 1000

    print("Application: Ant Colony Optimization for Autonomous AI Agent Swarms")
    print(f"Nodes: {nodes}")
    print(f"Iterations: {iterations}")
    print(f"Alpha (alpha): {alpha}")
    print(f"Beta (beta): {beta}")
    print(f"Rho (rho): {rho}")
    print(f"Q: {q}")
    print("Running...")

    waypoints = generate_agent_waypoints(nodes, grid_size=95.0, seed=61)
    dist_matrix = build_distance_matrix(waypoints)
    best_tour, final_cost, history = run_aco_tsp(
        dist_matrix, ants=30, iterations=iterations, alpha=alpha, beta=beta, rho=rho, q=q
    )

    for idx, cost in enumerate(history, 1):
        print(f"Iteration {idx}: Best Cost = {cost}")

    print(f"\nFinal Best Cost = {final_cost}")
    print("Final Best Path =", " -> ".join(map(str, best_tour)))
