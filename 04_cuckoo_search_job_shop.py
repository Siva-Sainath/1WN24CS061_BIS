"""Program 4: Cuckoo Search for Job Shop Scheduling."""

import random


JOBS = {
    "J1": [("M1", 3), ("M2", 2)],
    "J2": [("M2", 2), ("M3", 4)],
    "J3": [("M1", 2), ("M3", 3)],
}


def decode_schedule(chromosome, jobs=JOBS):
    """Decode operation sequence into machine schedules and total makespan."""
    op_index = {job: 0 for job in jobs}
    machine_free = {"M1": 0, "M2": 0, "M3": 0}
    job_free = {job: 0 for job in jobs}
    schedule = {"M1": [], "M2": [], "M3": []}
    op_sequence = []

    for job in chromosome:
        op_num = op_index[job]
        op_index[job] += 1
        machine, duration = jobs[job][op_num]
        start = max(machine_free[machine], job_free[job])
        end = start + duration
        machine_free[machine] = end
        job_free[job] = end
        schedule[machine].append(f"{job}({start}-{end})")
        op_sequence.append(f"{job}-OP{op_num + 1}")

    makespan = max(machine_free.values())
    return makespan, schedule, op_sequence


def create_random_nest(jobs=JOBS):
    """Create a feasible operation-based permutation chromosome."""
    chrom = []
    for job, ops in jobs.items():
        chrom.extend([job] * len(ops))
    random.shuffle(chrom)
    return chrom


def levy_flight_step(chromosome):
    """Apply heavy-tailed Levy-flight-inspired swaps to a job-shop chromosome."""
    updated = chromosome[:]
    steps = min(6, max(1, int(random.paretovariate(1.5))))
    for _ in range(steps):
        i, j = random.sample(range(len(updated)), 2)
        updated[i], updated[j] = updated[j], updated[i]
    return updated


def cuckoo_search_job_shop(
    population=5,
    max_iter=50,
    pa=0.25,
    seed=19,
):
    """Optimize job-shop makespan using Cuckoo Search."""
    random.seed(seed)
    nests = [create_random_nest() for _ in range(population)]
    best_nest = min(nests, key=lambda c: decode_schedule(c)[0])
    best_makespan = decode_schedule(best_nest)[0]
    milestones = []

    for iteration in range(1, max_iter + 1):
        src = random.randrange(population)
        candidate = levy_flight_step(nests[src])
        target = random.randrange(population)

        if decode_schedule(candidate)[0] < decode_schedule(nests[target])[0]:
            nests[target] = candidate

        nests.sort(key=lambda c: decode_schedule(c)[0])
        abandon_count = max(1, int(pa * population))
        for idx in range(population - abandon_count, population):
            nests[idx] = create_random_nest()

        current_best = min(nests, key=lambda c: decode_schedule(c)[0])
        current_ms = decode_schedule(current_best)[0]
        if current_ms < best_makespan:
            best_makespan = current_ms
            best_nest = current_best[:]
            milestones.append((iteration, best_makespan))
        elif iteration in (1, 10, 25, 50):
            milestones.append((iteration, best_makespan))

    return best_nest, milestones


if __name__ == "__main__":
    best_chrom, progress = cuckoo_search_job_shop(
        population=5, max_iter=50, pa=0.25, seed=19
    )

    print("=== Cuckoo Search for Job Shop Scheduling ===")
    for it, ms in progress:
        suffix = " (no further improvement)" if it == 50 else ""
        print(f"Iteration {it}: best makespan = {ms}{suffix}")
    final_ms, final_sched, final_ops = decode_schedule(best_chrom)

    print("\nBest Sequence:")
    print(", ".join(final_ops))

    print("\nSchedule:")
    for machine in ["M1", "M2", "M3"]:
        print(f"{machine}: {' '.join(final_sched[machine])}")
    print(f"Makespan = {final_ms} hours")
