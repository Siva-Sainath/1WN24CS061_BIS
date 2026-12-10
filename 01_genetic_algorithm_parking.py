"""Program 1: Genetic Algorithm for Parking Space Allocation."""

import math
import random
import matplotlib.pyplot as plt


def euclidean_distance(p1, p2):
    """Return Euclidean distance between two 2D coordinates."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_user_inputs():
    """Return either sample parking lot coordinates or user-provided inputs."""
    print("--- Genetic Algorithm Parking Space Allocation ---")
    choice = input(
        "Press [Enter] to use quick sample data, or type 'y' to enter custom inputs: "
    ).strip().lower()

    if choice != "y":
        drivers = [
            (0.0, 0.0),
            (20.0, 0.0),
            (40.0, 0.0),
            (60.0, 0.0),
        ]
        spots = [
            (2.0, 2.0),
            (25.0, 2.0),
            (30.0, 15.0),
            (43.0, 1.0),
            (65.0, 2.0),
        ]
        return drivers, spots

    num_drivers = int(input("\nEnter number of drivers: "))
    drivers = []
    for i in range(num_drivers):
        x, y = map(float, input(f"Driver {i} coordinates (x y): ").split())
        drivers.append((x, y))

    num_spots = int(input("\nEnter number of parking spots (>= drivers): "))
    if num_spots < num_drivers:
        raise ValueError("Number of spots must be >= number of drivers.")

    spots = []
    for j in range(num_spots):
        x, y = map(float, input(f"Spot {j} coordinates (x y): ").split())
        spots.append((x, y))

    return drivers, spots


def run_ga_parking(
    drivers,
    spots,
    pop_size=100,
    generations=100,
    crossover_rate=0.8,
    mutation_rate=0.2,
    elitism_count=5,
    seed=61,
):
    """Optimize driver-to-spot assignment to minimize total walking distance."""
    random.seed(seed)
    num_drivers = len(drivers)
    num_spots = len(spots)

    def total_walking_distance(chromosome):
        return sum(
            euclidean_distance(drivers[d], spots[chromosome[d]])
            for d in range(num_drivers)
        )

    def create_chromosome():
        return random.sample(range(num_spots), num_drivers)

    def tournament_select(population, scores, k=3):
        contestants = random.sample(list(zip(population, scores)), k)
        contestants.sort(key=lambda item: item[1])
        return contestants[0][0][:]

    def order_repair_crossover(p1, p2):
        if random.random() >= crossover_rate or num_drivers < 2:
            return p1[:], p2[:]
        pt = random.randint(1, num_drivers - 1)

        def build_child(a, b):
            head = a[:pt]
            used = set(head)
            tail = [gene for gene in b if gene not in used]
            needed = num_drivers - len(head)
            if len(tail) < needed:
                remaining = [s for s in range(num_spots) if s not in used and s not in tail]
                tail.extend(remaining)
            return head + tail[:needed]

        return build_child(p1, p2), build_child(p2, p1)

    def mutate(chrom):
        for idx in range(num_drivers):
            if random.random() < mutation_rate:
                unused = [s for s in range(num_spots) if s not in chrom]
                if unused and random.random() < 0.5:
                    chrom[idx] = random.choice(unused)
                elif num_drivers >= 2:
                    other = random.randrange(num_drivers)
                    chrom[idx], chrom[other] = chrom[other], chrom[idx]
        return chrom

    population = [create_chromosome() for _ in range(pop_size)]
    history = []

    for _ in range(generations):
        scores = [total_walking_distance(c) for c in population]
        ranked = sorted(zip(population, scores), key=lambda item: item[1])
        population = [item[0] for item in ranked]
        scores = [item[1] for item in ranked]
        history.append(scores[0])

        next_gen = [c[:] for c in population[:elitism_count]]
        while len(next_gen) < pop_size:
            p1 = tournament_select(population, scores)
            p2 = tournament_select(population, scores)
            c1, c2 = order_repair_crossover(p1, p2)
            next_gen.extend([mutate(c1), mutate(c2)])
        population = next_gen[:pop_size]

    best = min(population, key=total_walking_distance)
    return best, total_walking_distance(best), history


def plot_parking_distances(drivers, spots, assignment, save_path=None):
    """Plot walking distance per driver for the optimized parking allocation."""
    labels = [f"Driver {i}\n(Spot {assignment[i]})" for i in range(len(drivers))]
    distances = [
        euclidean_distance(drivers[i], spots[assignment[i]])
        for i in range(len(drivers))
    ]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.bar(labels, distances, width=0.48, color="#2b6cb0", edgecolor="#1a365d")
    for bar, dist in zip(bars, distances):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            dist + 0.12,
            f"{dist:.2f} m",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("GA Parking Space Allocation: Walking Distance per Driver", fontweight="bold")
    ax.set_ylabel("Walking Distance (meters)")
    ax.set_ylim(0, max(distances) * 1.22)
    ax.grid(True, axis="y", linestyle="--", alpha=0.55)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    driver_coords, spot_coords = get_user_inputs()
    best_assign, best_total, _ = run_ga_parking(driver_coords, spot_coords)

    print("\nOptimized Parking Algorithm")
    for d_idx, s_idx in enumerate(best_assign):
        dist = euclidean_distance(driver_coords[d_idx], spot_coords[s_idx])
        print(f"Driver {d_idx} -> Spot {s_idx} ({dist:.2f} m)")
    print(f"Total walking Distance : {best_total:.2f}m")

    plot_parking_distances(driver_coords, spot_coords, best_assign)
