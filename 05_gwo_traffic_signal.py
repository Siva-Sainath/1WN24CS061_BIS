"""Program 5: Grey Wolf Optimizer for Traffic Signal Timing Optimization."""

import random


def normalize_timings(position, min_time, max_time, cycle):
    """Project wolf position onto feasible signal green-time bounds summing to cycle."""
    timings = [max(min_time, min(max_time, x)) for x in position]
    for _ in range(100):
        diff = cycle - sum(timings)
        if abs(diff) < 1e-6:
            break
        if diff > 0:
            active = [i for i in range(4) if timings[i] < max_time]
        else:
            active = [i for i in range(4) if timings[i] > min_time]
        if not active:
            break
        delta = diff / len(active)
        for i in active:
            timings[i] = max(min_time, min(max_time, timings[i] + delta))
    return timings


def waiting_time_cost(position, vehicles, min_time, max_time, cycle):
    """Compute total intersection vehicle waiting time (seconds)."""
    timings = normalize_timings(position, min_time, max_time, cycle)
    total_wait = 0.0
    for i in range(4):
        red_time = cycle - timings[i]
        total_wait += vehicles[i] * (red_time ** 2) / (2.0 * timings[i])
    return total_wait


def gwo_traffic(vehicles, wolves, iterations, min_time, max_time, cycle, seed=61):
    """Run Grey Wolf Optimizer to minimize traffic intersection waiting time."""
    random.seed(seed)
    population = [
        [random.uniform(min_time, max_time) for _ in range(4)]
        for _ in range(wolves)
    ]

    alpha_pos = beta_pos = delta_pos = None
    alpha_score = beta_score = delta_score = float("inf")

    for iteration in range(iterations):
        for wolf in population:
            score = waiting_time_cost(wolf, vehicles, min_time, max_time, cycle)
            if score < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos
                beta_score, beta_pos = alpha_score, alpha_pos
                alpha_score, alpha_pos = score, wolf[:]
            elif score < beta_score:
                delta_score, delta_pos = beta_score, beta_pos
                beta_score, beta_pos = score, wolf[:]
            elif score < delta_score:
                delta_score, delta_pos = score, wolf[:]

        a = 2.0 - iteration * (2.0 / iterations)
        next_pop = []
        for wolf in population:
            new_pos = []
            for j in range(4):
                r1, r2 = random.random(), random.random()
                a1, c1 = 2 * a * r1 - a, 2 * r2
                x1 = alpha_pos[j] - a1 * abs(c1 * alpha_pos[j] - wolf[j])

                r1, r2 = random.random(), random.random()
                a2, c2 = 2 * a * r1 - a, 2 * r2
                x2 = beta_pos[j] - a2 * abs(c2 * beta_pos[j] - wolf[j])

                r1, r2 = random.random(), random.random()
                a3, c3 = 2 * a * r1 - a, 2 * r2
                x3 = delta_pos[j] - a3 * abs(c3 * delta_pos[j] - wolf[j])

                new_val = (x1 + x2 + x3) / 3.0
                new_pos.append(max(min_time, min(max_time, new_val)))
            next_pop.append(new_pos)
        population = next_pop

    best_timings = normalize_timings(alpha_pos, min_time, max_time, cycle)
    return best_timings, alpha_score


def get_inputs():
    """Collect intersection vehicle counts and GWO parameters, with quick defaults."""
    print("TRAFFIC SIGNAL OPTIMIZATION USING GWO")
    mode = input("Press [Enter] for default traffic scenario, or 'y' for custom input: ").strip().lower()
    if mode != "y":
        return 30, 120, [4, 4, 182, 63], 10, 65, 120

    wolves = int(input("Enter number of wolves: "))
    iterations = int(input("Enter maximum iterations: "))
    print("\nEnter number of vehicles waiting:")
    north = int(input("North: "))
    south = int(input("South: "))
    east = int(input("East: "))
    west = int(input("West: "))
    min_time = int(input("\nEnter minimum green time: "))
    max_time = int(input("Enter maximum green time: "))
    return wolves, iterations, [north, south, east, west], min_time, max_time, 120


if __name__ == "__main__":
    wolves, iterations, vehicles, min_t, max_t, cycle = get_inputs()

    if wolves < 3 or iterations <= 0:
        raise SystemExit("Invalid number of wolves or iterations!")
    if min_t <= 0 or max_t < min_t or min_t * 4 > cycle or max_t * 4 < cycle:
        raise SystemExit("Invalid green time limits for cycle!")
    if any(v < 0 for v in vehicles) or sum(vehicles) == 0:
        raise SystemExit("Enter valid vehicle counts!")

    best_timings, best_wait = gwo_traffic(
        vehicles, wolves, iterations, min_t, max_t, cycle
    )

    directions = ["N", "S", "E", "W"]
    print("\nOptimal Traffic Signal Timings:")
    for d, t_val in zip(directions, best_timings):
        print(f"{d} : {t_val:.2f} secs")
    print(f"Total Signal Cycle : {sum(best_timings):.1f} secs")
    print(f"Total waiting time : {best_wait:.1f} secs")
