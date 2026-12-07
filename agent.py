"""8-Puzzle solver: BFS, Greedy Best-First Search, and A*.  (single file, standard library only)

Board = tuple of 9 integers in row-major order, 0 is the blank.
Actions UP / DOWN / LEFT / RIGHT describe how the BLANK moves.

Examples:
    python puzzle8.py 1 2 3 4 0 5 7 8 6
    python puzzle8.py 1,2,3,4,0,5,7,8,6 --algorithm bfs
    python puzzle8.py 1 2 3 4 0 5 7 8 6 --compare
    python puzzle8.py --suite
    python puzzle8.py --random-benchmark 200 --seed 1
"""

import argparse
import heapq
import itertools
import random
import statistics
import time
import tracemalloc
from collections import namedtuple
from dataclasses import dataclass

PuzzleState = tuple  # type alias used by visualizer.py (a board is a tuple of 9 ints)
GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

# (action name, row change, column change) of the blank tile
MOVES = (("UP", -1, 0), ("DOWN", 1, 0), ("LEFT", 0, -1), ("RIGHT", 0, 1))

# One generated/expanded state, recorded for a visualizer
SearchEvent = namedtuple(
    "SearchEvent",
    "sequence event state parent action depth g_cost h_cost f_cost frontier_size",
)

# One row of the comparison table
ComparisonRow = namedtuple("ComparisonRow", "label result mean_time_sec")


@dataclass
class SearchResult:
    """Outcome and measurements of one search run."""
    success: bool
    status: str                 # success / unsolvable / failure / timeout / limit_reached / cancelled
    algorithm: str
    heuristic: str = None
    path: tuple = ()            # all boards from start to goal
    actions: tuple = ()         # blank moves from start to goal
    expanded_nodes: int = 0
    generated_nodes: int = 0
    execution_time_sec: float = 0.0
    failure_reason: str = None
    trace: tuple = ()

    @property
    def solution_length(self):
        return len(self.actions) if self.success else None


# ---------------------------------------------------------------- board helpers

def validate_state(state):
    """Check the board is 9 distinct ints 0..8 and return it as a tuple."""
    if not isinstance(state, (tuple, list)) or len(state) != 9:
        raise ValueError("State must be a list or tuple of exactly nine tiles")
    if any(type(t) is not int for t in state) or set(state) != set(range(9)):
        raise ValueError("State must contain each integer from 0 through 8 exactly once")
    return tuple(state)


def count_inversions(state):
    """Count pairs of numbered tiles that are in the wrong order (blank ignored)."""
    tiles = [t for t in state if t != 0]
    return sum(tiles[i] > tiles[j] for i in range(len(tiles)) for j in range(i + 1, len(tiles)))


def is_solvable(state, goal=GOAL_STATE):
    """On a 3x3 board, solvable only if both boards have the same inversion parity."""
    return count_inversions(validate_state(state)) % 2 == count_inversions(validate_state(goal)) % 2


def get_successors(state):
    """Return [(action, new_board), ...] for every legal blank move."""
    state = validate_state(state)
    row, col = divmod(state.index(0), 3)
    result = []
    for action, d_row, d_col in MOVES:
        new_row, new_col = row + d_row, col + d_col
        if 0 <= new_row < 3 and 0 <= new_col < 3:       # stay inside the board
            board = list(state)
            a, b = row * 3 + col, new_row * 3 + new_col
            board[a], board[b] = board[b], board[a]      # slide the tile into the blank
            result.append((action, tuple(board)))
    return result


def misplaced_tiles(state, goal=GOAL_STATE):
    """Heuristic 1: number of numbered tiles that are not on their goal square."""
    return sum(t != 0 and t != goal[i] for i, t in enumerate(state))


def manhattan_distance(state, goal=GOAL_STATE):
    """Heuristic 2: sum of (row distance + column distance) of every numbered tile."""
    goal_pos = {tile: divmod(i, 3) for i, tile in enumerate(goal)}
    total = 0
    for i, tile in enumerate(state):
        if tile != 0:
            row, col = divmod(i, 3)
            total += abs(row - goal_pos[tile][0]) + abs(col - goal_pos[tile][1])
    return total


HEURISTICS = {"manhattan": manhattan_distance, "misplaced": misplaced_tiles}

# (algorithm, heuristic, label) for the comparison table
ALGORITHM_CONFIGS = (
    ("bfs", None, "BFS"),
    ("greedy", "misplaced", "Greedy (Misplaced)"),
    ("greedy", "manhattan", "Greedy (Manhattan)"),
    ("astar", "misplaced", "A* (Misplaced)"),
    ("astar", "manhattan", "A* (Manhattan)"),
)

BENCHMARK_SUITE = (
    ("C1: Solved", (1, 2, 3, 4, 5, 6, 7, 8, 0)),
    ("C2: Easy-2", (1, 2, 3, 4, 0, 5, 7, 8, 6)),
    ("C3: Easy-4", (1, 2, 3, 5, 0, 6, 4, 7, 8)),
    ("C4: Med-8", (0, 2, 3, 1, 7, 6, 5, 4, 8)),
    ("C5: Med-9", (1, 8, 2, 0, 4, 3, 7, 6, 5)),
    ("C6: Med-12", (0, 1, 5, 8, 3, 2, 4, 7, 6)),
    ("C7: Hard-18", (3, 1, 6, 5, 2, 7, 0, 4, 8)),
    ("C8: Hard-31", (8, 6, 7, 2, 5, 4, 3, 0, 1)),
    ("C9: Unsolv", (1, 2, 3, 4, 5, 6, 8, 7, 0)),
)


# ---------------------------------------------------------------- the search

def solve(state, algorithm="astar", heuristic="manhattan", goal=GOAL_STATE,
          max_expansions=None, timeout_sec=None, record_trace=False, cancel_check=None):
    """Solve a board with 'bfs', 'greedy' or 'astar'. Returns a SearchResult."""
    # ---- 1. validate and normalize the inputs
    start, goal = validate_state(state), validate_state(goal)
    name = algorithm.strip().lower().replace("*", "star").replace("-", "_").replace(" ", "_")
    algo = {"a_star": "astar", "astar": "astar", "bfs": "bfs", "greedy": "greedy", "gbfs": "greedy"}.get(name)
    if algo is None:
        raise ValueError("algorithm must be 'bfs', 'greedy', or 'astar'")
    h_name = heuristic.strip().lower().replace(" ", "_")
    if h_name not in HEURISTICS:
        raise ValueError("heuristic must be 'manhattan' or 'misplaced'")
    if max_expansions is not None and max_expansions < 0:
        raise ValueError("max_expansions must be non-negative")
    if timeout_sec is not None and timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")

    h_func = HEURISTICS[h_name]
    used_heuristic = None if algo == "bfs" else h_name   # BFS does not use a heuristic

    # ---- 2. bookkeeping shared by the helpers below
    started = time.perf_counter()
    parents = {start: (None, None)}        # board -> (parent board, action that made it)
    counts = {"expanded": 0, "generated": 1}
    trace = []

    def record(event, board, g, frontier_size):
        """Save one event for the visualizer (capped at 8000 events)."""
        if record_trace and len(trace) < 8000:
            parent, action = parents[board]
            h = h_func(board, goal)
            trace.append(SearchEvent(len(trace) + 1, event, board, parent, action, g, g, h, g + h, frontier_size))

    def finish(success, status, reason=None):
        """Build the SearchResult (rebuilds the path from `parents` on success)."""
        path, actions = [], []
        if success:
            board = goal
            while board is not None:
                path.append(board)
                parent, action = parents[board]
                if action is not None:
                    actions.append(action)
                board = parent
            path.reverse()
            actions.reverse()
        return SearchResult(success, status, algo, used_heuristic, tuple(path), tuple(actions),
                            counts["expanded"], counts["generated"],
                            time.perf_counter() - started, reason, tuple(trace))

    # ---- 3. easy cases
    if start == goal:
        record("goal", start, 0, 0)
        return finish(True, "success")
    if not is_solvable(start, goal):
        record("unsolvable", start, 0, 0)
        return finish(False, "unsolvable", "Initial and goal states have different inversion parity")

    # ---- 4. main loop
    # Priority: BFS -> g (depth), Greedy -> h, A* -> g + h. Ties are broken by h, then by insertion order.
    def make_priority(g, h):
        return g if algo == "bfs" else h if algo == "greedy" else g + h

    order = itertools.count()                    # keeps equal-priority nodes first-in-first-out
    h0 = 0 if algo == "bfs" else h_func(start, goal)
    heap = [(make_priority(0, h0), h0, next(order), start)]
    best_cost = {start: 0}                       # cheapest g found so far for each board
    closed_cost = {}                             # g at which each board was expanded
    record("generated", start, 0, 1)

    while heap:
        # stop conditions
        if cancel_check is not None and cancel_check():
            return finish(False, "cancelled", "Search cancelled")
        if timeout_sec is not None and time.perf_counter() - started >= timeout_sec:
            return finish(False, "timeout", "Search time limit reached")
        if max_expansions is not None and counts["expanded"] >= max_expansions:
            return finish(False, "limit_reached", "Expansion limit reached")

        _, _, _, board = heapq.heappop(heap)
        cost = best_cost[board]
        if closed_cost.get(board, float("inf")) <= cost:   # already expanded at an equal or better cost
            continue
        if board == goal:
            record("goal", board, cost, len(heap))
            return finish(True, "success")
        closed_cost[board] = cost
        counts["expanded"] += 1
        record("expanded", board, cost, len(heap))

        for action, child in get_successors(board):
            new_cost = cost + 1
            if new_cost >= best_cost.get(child, float("inf")):   # not a better path, skip
                continue
            best_cost[child] = new_cost
            parents[child] = (board, action)
            counts["generated"] += 1
            child_h = 0 if algo == "bfs" else h_func(child, goal)
            heapq.heappush(heap, (make_priority(new_cost, child_h), child_h, next(order), child))
            record("generated", child, new_cost, len(heap))
            if algo == "bfs" and child == goal:      # BFS checks the goal when a node is generated
                record("goal", child, new_cost, len(heap))
                return finish(True, "success")

    return finish(False, "failure", "Frontier exhausted")


def agent(state, **kwargs):
    """Return the first action of a solution path, or None if solved / unsolvable."""
    result = solve(
        state,
        algorithm=str(kwargs.get("algorithm", "astar")),
        heuristic=str(kwargs.get("heuristic", "manhattan")),
        goal=kwargs.get("goal", GOAL_STATE),
        max_expansions=kwargs.get("max_expansions"),
        timeout_sec=kwargs.get("timeout_sec"),
    )
    return result.actions[0] if result.success and result.actions else None


# ---------------------------------------------------------------- printing and benchmarks

def format_board(state):
    """Draw the board as three rows; the blank is shown as _."""
    board = validate_state(state)
    return "\n".join(" ".join("_" if t == 0 else str(t) for t in board[r:r + 3]) for r in (0, 3, 6))


def compare_algorithms(state, goal=GOAL_STATE, max_expansions=50_000, timeout_sec=10.0,
                       runs=1, cancel_check=None):
    """Run all 5 configurations; return a list of ComparisonRow with mean time over `runs`."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    rows = []
    for algorithm, heuristic, label in ALGORITHM_CONFIGS:
        total_time, first_result, done = 0.0, None, 0
        for _ in range(runs):
            result = solve(state, algorithm, heuristic or "manhattan", goal,
                           max_expansions, timeout_sec, False, cancel_check)
            first_result = first_result or result      # keep the first run's counts
            total_time += result.execution_time_sec
            done += 1
            if result.status == "cancelled" or (cancel_check and cancel_check()):
                break
        rows.append(ComparisonRow(label, first_result, total_time / done))
        if first_result.status == "cancelled" or (cancel_check and cancel_check()):
            break
    return rows


def format_comparison(rows):
    """Turn comparison rows into an aligned text table."""
    header = f"{'Algorithm':<20} {'Status':<14} {'Moves':>6} {'Expanded':>10} {'Generated':>10} {'Mean (ms)':>11}"
    lines = [header, "-" * len(header)]
    for row in rows:
        r = row.result
        moves = str(r.solution_length) if r.success else "-"
        lines.append(f"{row.label:<20} {r.status:<14} {moves:>6} {r.expanded_nodes:>10,} "
                     f"{r.generated_nodes:>10,} {row.mean_time_sec * 1000:>11.3f}")
    return "\n".join(lines)


def run_random_benchmark(sample_size=1000, seed=2321, max_expansions=50_000,
                         goal=GOAL_STATE, include_unbounded_median=False):
    """Test all 5 configurations on random solvable boards (same seed -> same boards)."""
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    goal = validate_state(goal)
    parity = count_inversions(goal) % 2
    # every board reachable from the goal has the same inversion parity
    all_solvable = [p for p in itertools.permutations(range(9)) if count_inversions(p) % 2 == parity]
    if sample_size > len(all_solvable):
        raise ValueError(f"sample_size cannot exceed {len(all_solvable)}")
    boards = random.Random(seed).sample(all_solvable, sample_size)

    # optimal length of each board (A* + Manhattan is optimal)
    optimal = {b: solve(b, "astar", "manhattan", goal).solution_length or 0 for b in boards}

    summary = {}
    for algorithm, heuristic, label in ALGORITHM_CONFIGS:
        solved = shortest = extra_moves = 0
        expansions = []
        for board in boards:
            res = solve(board, algorithm, heuristic or "manhattan", goal, max_expansions)
            if res.success:
                solved += 1
                shortest += res.solution_length == optimal[board]
                extra_moves += res.solution_length - optimal[board]
            if include_unbounded_median and not res.success:
                # re-run without a limit to get the true expansion count
                res = solve(board, algorithm, heuristic or "manhattan", goal)
            expansions.append(res.expanded_nodes)
        summary[label] = {
            "solved_pct": round(100.0 * solved / sample_size, 1),
            "shortest_pct": round(100.0 * shortest / solved, 1) if solved else 0.0,
            "mean_extra_moves": round(extra_moves / solved, 1) if solved else 0.0,
            "median_expanded": float(statistics.median(expansions)),
            "max_expanded": float(max(expansions)),
        }
    return summary


def format_random_benchmark(summary, sample_size, seed):
    """Format the random benchmark summary as a text table."""
    header = f"{'Method':<20} {'Solved %':>9} {'Shortest %':>11} {'Extra Moves':>12} {'Median Exp':>12} {'Max Exp':>10}"
    lines = [f"Random Solvable Benchmark (n={sample_size}, seed={seed})", header, "-" * len(header)]
    for label, s in summary.items():
        lines.append(f"{label:<20} {s['solved_pct']:>8.1f}% {s['shortest_pct']:>10.1f}% "
                     f"{s['mean_extra_moves']:>12.1f} {s['median_expanded']:>12,.0f} {s['max_expanded']:>10,.0f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- command line

def parse_board(text):
    """Turn '1 2 3 4 0 5 7 8 6' or '1,2,3,...' into a validated board."""
    try:
        return validate_state([int(v) for v in text.replace(",", " ").split()])
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))


def main():
    parser = argparse.ArgumentParser(description="Solve a standard 8-Puzzle board")
    parser.add_argument("state", nargs="*", help="Nine tiles, row-major; 0 is the blank")
    parser.add_argument("--algorithm", choices=("bfs", "greedy", "astar"), default="astar")
    parser.add_argument("--heuristic", choices=tuple(HEURISTICS), default="manhattan")
    parser.add_argument("--max-expansions", type=int, default=None, help="Optional node expansion limit")
    parser.add_argument("--timeout", type=float, default=None, help="Optional time limit in seconds")
    parser.add_argument("--compare", action="store_true", help="Compare all 5 configurations on one board")
    parser.add_argument("--suite", action="store_true", help="Run all 5 configurations on the 9 benchmark boards")
    parser.add_argument("--random-benchmark", type=int, default=None, metavar="N", help="Evaluate N random solvable boards")
    parser.add_argument("--seed", type=int, default=2321, help="Random seed for --random-benchmark")
    parser.add_argument("--track-memory", action="store_true", help="Report peak Python memory (single-board run)")
    parser.add_argument("--runs", type=int, default=1, help="Repetitions per configuration for timing averages")
    args = parser.parse_args()

    # Board may be typed as nine separate numbers or as one comma-separated string
    board = parse_board(" ".join(args.state)) if args.state else None

    # Defaults used by the compare / suite / benchmark modes
    limit = 50_000 if args.max_expansions is None else args.max_expansions
    timeout = 10.0 if args.timeout is None else args.timeout

    if args.random_benchmark is not None:
        summary = run_random_benchmark(args.random_benchmark, args.seed, limit)
        print(format_random_benchmark(summary, args.random_benchmark, args.seed))
        return

    if args.suite:
        for name, case in BENCHMARK_SUITE:
            print(f"\n=== {name} {case} (inv={count_inversions(case)}) ===")
            print(format_comparison(compare_algorithms(case, max_expansions=limit, timeout_sec=timeout, runs=args.runs)))
        return

    if board is None:
        board = (1, 2, 3, 4, 0, 5, 7, 8, 6)  # demo board, used when no state is typed

    if args.compare:
        print(format_board(board))
        print(f"Inversions: {count_inversions(board)} ({'solvable' if is_solvable(board) else 'unsolvable'})\n")
        print(format_comparison(compare_algorithms(board, max_expansions=limit, timeout_sec=timeout, runs=args.runs)))
        return

    # Single run
    if args.track_memory:
        tracemalloc.start()
    result = solve(board, args.algorithm, args.heuristic,
                   max_expansions=args.max_expansions, timeout_sec=args.timeout)
    peak_bytes = 0
    if args.track_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    print(format_board(board))
    if result.success:
        print("Actions:", " ".join(result.actions) if result.actions else "(already solved)")
        print("Moves:", result.solution_length)
    else:
        print("Status:", result.status, "-", result.failure_reason)
    print("Expanded:", result.expanded_nodes)
    print("Generated:", result.generated_nodes)
    print(f"Runtime: {result.execution_time_sec:.6f} s")
    if args.track_memory:
        print(f"Peak traced memory: {peak_bytes / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()