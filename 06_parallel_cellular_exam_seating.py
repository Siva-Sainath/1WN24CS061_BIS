"""Program 6: Parallel Cellular Algorithm for Exam Hall Seat Allocation."""

import math
import random


def calculate_conflicts(grid, rows, cols):
    """Count adjacent horizontal and vertical same-subject seating conflicts."""
    conflicts = 0
    for r in range(rows):
        for c in range(cols):
            student = grid[r][c]
            if student == -1:
                continue
            if c + 1 < cols and grid[r][c + 1] != -1:
                if student[1] == grid[r][c + 1][1]:
                    conflicts += 1
            if r + 1 < rows and grid[r + 1][c] != -1:
                if student[1] == grid[r + 1][c][1]:
                    conflicts += 1
    return conflicts


def build_random_seating(students, rows, cols):
    """Shuffle students into a rows x cols seating grid with -1 for empty seats."""
    pool = students[:]
    random.shuffle(pool)
    pool.extend([-1] * (rows * cols - len(pool)))
    return [pool[r * cols:(r + 1) * cols] for r in range(rows)]


def grid_neighbors(cell_grid, r_idx, c_idx):
    """Return von Neumann neighbors on a 2D toroidal cellular population."""
    g_rows = len(cell_grid)
    g_cols = len(cell_grid[0])
    return [
        cell_grid[(r_idx - 1) % g_rows][c_idx],
        cell_grid[(r_idx + 1) % g_rows][c_idx],
        cell_grid[r_idx][(c_idx - 1) % g_cols],
        cell_grid[r_idx][(c_idx + 1) % g_cols],
    ]


def evolve_cell(cell_grid, r_idx, c_idx, rows, cols):
    """Locally update one cell using its best 2D neighbor and a seat swap."""
    current = cell_grid[r_idx][c_idx]
    candidates = [current] + grid_neighbors(cell_grid, r_idx, c_idx)
    best_local = min(candidates, key=lambda g: calculate_conflicts(g, rows, cols))

    flat = [seat for row in best_local for seat in row]
    i, j = random.sample(range(len(flat)), 2)
    flat[i], flat[j] = flat[j], flat[i]
    candidate = [flat[r * cols:(r + 1) * cols] for r in range(rows)]

    if calculate_conflicts(candidate, rows, cols) <= calculate_conflicts(current, rows, cols):
        return candidate
    return [row[:] for row in current]


def parallel_cellular_seating(students, rows, cols, cells, iterations, seed=61):
    """Run 2D toroidal Parallel Cellular GA to minimize seating conflicts."""
    random.seed(seed)
    g_rows = max(1, int(math.isqrt(cells)))
    while cells % g_rows != 0:
        g_rows -= 1
    g_cols = cells // g_rows

    population = [
        [build_random_seating(students, rows, cols) for _ in range(g_cols)]
        for _ in range(g_rows)
    ]

    best_grid = min(
        (population[r][c] for r in range(g_rows) for c in range(g_cols)),
        key=lambda g: calculate_conflicts(g, rows, cols),
    )
    best_score = calculate_conflicts(best_grid, rows, cols)

    for _ in range(iterations):
        snapshot = [
            [[row[:] for row in grid] for grid in row_cells]
            for row_cells in population
        ]
        next_pop = [[None] * g_cols for _ in range(g_rows)]

        for r in range(g_rows):
            for c in range(g_cols):
                updated = evolve_cell(snapshot, r, c, rows, cols)
                next_pop[r][c] = updated
                score = calculate_conflicts(updated, rows, cols)
                if score < best_score:
                    best_score = score
                    best_grid = [row[:] for row in updated]

        population = next_pop
        if best_score == 0:
            break

    return best_grid, best_score


if __name__ == "__main__":
    print("EXAM HALL SEAT ALLOCATION")
    rows = int(input("Enter no. of rows: "))
    cols = int(input("Enter no. of columns: "))
    cells = int(input("Enter no. of cells: "))
    iterations = int(input("Enter maximum iterations: "))
    subjects = int(input("Enter number of subjects: "))

    students = []
    student_id = 1
    for i in range(subjects):
        subj = input(f"Enter subject {i + 1} name: ").strip()
        count = int(input(f"Enter number of students for {subj}: "))
        for _ in range(count):
            students.append((f"S{student_id}", subj))
            student_id += 1

    if rows <= 0 or cols <= 0 or cells < 3 or iterations <= 0:
        raise SystemExit("Invalid parameters!")
    if len(students) > rows * cols:
        raise SystemExit("Error: Not enough seats!")
    if len(students) < 2:
        raise SystemExit("At least two students are required!")

    best_seating, min_conflicts = parallel_cellular_seating(
        students, rows, cols, cells, iterations
    )

    print("\nOPTIMIZED SEATING ARRANGEMENT")
    for r in range(rows):
        row_items = []
        for c in range(cols):
            seat = best_seating[r][c]
            row_items.append("EMPTY" if seat == -1 else f"{seat[0]}({seat[1]})")
        print("\t".join(row_items))

    print("\nMinimum Seating Conflicts:", min_conflicts)
    print("Optimization Completed!")
