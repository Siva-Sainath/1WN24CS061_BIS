"""Program 7: Gene Expression Algorithm for Employee Shift Scheduling."""

import random


SHIFT_NAMES = ["Mor", "Evn", "Night"]


def express_genes(chromosome, employees, days):
    """Express linear chromosome genes into an employees x days shift matrix."""
    return [
        chromosome[e * days:(e + 1) * days]
        for e in range(employees)
    ]


def evaluate_schedule(chromosome, employees, days):
    """Compute scheduling penalty from daily coverage, fairness, and rest rules."""
    schedule = express_genes(chromosome, employees, days)
    penalty = 0

    # 1. Daily shift balance across all employees
    for d in range(days):
        counts = [0, 0, 0]
        for e in range(employees):
            counts[schedule[e][d]] += 1
        penalty += max(counts) - min(counts)

    # 2. Per-employee shift fairness across the planning horizon
    for e in range(employees):
        counts = [0, 0, 0]
        for d in range(days):
            counts[schedule[e][d]] += 1
        penalty += max(counts) - min(counts)

    # 3. Penalize Night (2) immediately followed by Morning (0)
    for e in range(employees):
        for d in range(days - 1):
            if schedule[e][d] == 2 and schedule[e][d + 1] == 0:
                penalty += 5

    return penalty


def tournament_select(population, employees, days):
    """Select the fitter of two randomly sampled chromosomes."""
    a, b = random.sample(population, 2)
    return a[:] if evaluate_schedule(a, employees, days) < evaluate_schedule(b, employees, days) else b[:]


def crossover(p1, p2, rate):
    """Perform single-point gene crossover."""
    if random.random() < rate and len(p1) > 1:
        pt = random.randint(1, len(p1) - 1)
        return p1[:pt] + p2[pt:]
    return p1[:]


def mutate(chromosome, rate):
    """Apply point mutation to shift genes."""
    return [
        random.randint(0, 2) if random.random() < rate else gene
        for gene in chromosome
    ]


def run_gea(employees, days, pop_size, mutation_rate, crossover_rate, generations, seed=61):
    """Evolve employee shift schedules using Gene Expression Algorithm."""
    random.seed(seed)
    gene_len = employees * days
    population = [
        [random.randint(0, 2) for _ in range(gene_len)]
        for _ in range(pop_size)
    ]

    best_chrom = min(population, key=lambda c: evaluate_schedule(c, employees, days))[:]
    best_penalty = evaluate_schedule(best_chrom, employees, days)

    for _ in range(generations):
        for chrom in population:
            score = evaluate_schedule(chrom, employees, days)
            if score < best_penalty:
                best_penalty = score
                best_chrom = chrom[:]

        next_gen = [best_chrom[:]]
        while len(next_gen) < pop_size:
            p1 = tournament_select(population, employees, days)
            p2 = tournament_select(population, employees, days)
            child = mutate(crossover(p1, p2, crossover_rate), mutation_rate)
            next_gen.append(child)

        population = next_gen
        if best_penalty == 0:
            break

    return best_chrom, best_penalty


if __name__ == "__main__":
    print("EMPLOYEE SHIFT SCHEDULING USING GEA")
    employees = int(input("Enter number of employees: "))
    days = int(input("Enter number of days: "))
    pop_size = int(input("Enter population size: "))
    mutation_rate = float(input("Enter mutation rate (0-1): "))
    crossover_rate = float(input("Enter crossover rate (0-1): "))
    generations = int(input("Enter number of generations: "))

    if employees < 3 or days < 2 or pop_size < 2:
        raise SystemExit("Invalid input parameters!")
    if not (0 <= mutation_rate <= 1 and 0 <= crossover_rate <= 1):
        raise SystemExit("Rates must be between 0 and 1!")
    if generations <= 0:
        raise SystemExit("Generations must be positive!")

    best_solution, penalty = run_gea(
        employees, days, pop_size, mutation_rate, crossover_rate, generations
    )
    schedule = express_genes(best_solution, employees, days)

    print("\nOPTIMIZED EMPLOYEE SHIFT SCHEDULE\n")
    header = ["Employee"] + [f"Day{d + 1}" for d in range(days)]
    print("\t".join(header))
    for e in range(employees):
        row = [f"Emp{e + 1}"] + [SHIFT_NAMES[schedule[e][d]] for d in range(days)]
        print("\t".join(row))

    print("\nMinimum Fitness Penalty:", penalty)
    print("Optimization Completed!")
