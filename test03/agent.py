"""8-Puzzle solver using BFS, Greedy Best-First Search, and A*.

State format: tuple of nine integers in row-major order; 0 is the blank.
Action format: UP, DOWN, LEFT, RIGHT describe blank movement.

Public API:
    solve(state, algorithm="astar", heuristic="manhattan", goal=GOAL_STATE)
    agent(state, **kwargs)  # returns first action, or None when already solved
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, TypeAlias


PuzzleState: TypeAlias = tuple[int, ...]
Action: TypeAlias = str
GOAL_STATE: PuzzleState = (1, 2, 3, 4, 5, 6, 7, 8, 0)
ACTION_DELTAS: tuple[tuple[Action, int, int], ...] = (
    ("UP", -1, 0),
    ("DOWN", 1, 0),
    ("LEFT", 0, -1),
    ("RIGHT", 0, 1),
)


@dataclass(frozen=True)
class SearchEvent:
    """One generated or expanded state for the visualizer."""

    sequence: int
    event: str
    state: PuzzleState
    parent: Optional[PuzzleState]
    action: Optional[Action]
    depth: int
    g_cost: int
    h_cost: int
    f_cost: int
    frontier_size: int


@dataclass(frozen=True)
class SearchResult:
    """Outcome and measurements from one search run."""

    success: bool
    status: str
    algorithm: str
    heuristic: Optional[str]
    path: tuple[PuzzleState, ...] = ()
    actions: tuple[Action, ...] = ()
    expanded_nodes: int = 0
    generated_nodes: int = 0
    execution_time_sec: float = 0.0
    failure_reason: Optional[str] = None
    trace: tuple[SearchEvent, ...] = ()

    @property
    def solution_length(self) -> Optional[int]:
        return len(self.actions) if self.success else None


def validate_state(state: Sequence[int]) -> PuzzleState:
    """Validate and normalize one 3x3 board."""
    if not isinstance(state, (tuple, list)) or len(state) != 9:
        raise ValueError("State must be a list or tuple of exactly nine tiles")
    if any(type(tile) is not int for tile in state) or set(state) != set(range(9)):
        raise ValueError("State must contain each integer from 0 through 8 exactly once")
    return tuple(state)


def count_inversions(state: Sequence[int]) -> int:
    """Count inversions among numbered tiles; ignore blank tile 0."""
    tiles = [tile for tile in state if tile != 0]
    return sum(tiles[i] > tiles[j] for i in range(8) for j in range(i + 1, 8))


def is_solvable(state: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> bool:
    """For a 3x3 board, solvability requires matching inversion parity."""
    start = validate_state(state)
    target = validate_state(goal)
    return count_inversions(start) % 2 == count_inversions(target) % 2


def get_successors(state: Sequence[int]) -> list[tuple[Action, PuzzleState]]:
    """Return legal blank moves and resulting boards in fixed action order."""
    current = validate_state(state)
    blank = current.index(0)
    row, col = divmod(blank, 3)
    successors: list[tuple[Action, PuzzleState]] = []
    for action, dr, dc in ACTION_DELTAS:
        next_row, next_col = row + dr, col + dc
        if not (0 <= next_row < 3 and 0 <= next_col < 3):
            continue
        target = next_row * 3 + next_col
        child = list(current)
        child[blank], child[target] = child[target], child[blank]
        successors.append((action, tuple(child)))
    return successors


def misplaced_tiles(state: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> int:
    """Count numbered tiles outside their goal positions."""
    current, target = validate_state(state), validate_state(goal)
    return sum(tile != 0 and tile != target[index] for index, tile in enumerate(current))


def manhattan_distance(state: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> int:
    """Sum each numbered tile's row and column distance to its goal."""
    current, target = validate_state(state), validate_state(goal)
    goal_positions = {tile: divmod(index, 3) for index, tile in enumerate(target)}
    total = 0
    for index, tile in enumerate(current):
        if tile == 0:
            continue
        row, col = divmod(index, 3)
        goal_row, goal_col = goal_positions[tile]
        total += abs(row - goal_row) + abs(col - goal_col)
    return total


HEURISTICS = {
    "manhattan": manhattan_distance,
    "misplaced": misplaced_tiles,
}


def _reconstruct(
    end: PuzzleState,
    parents: dict[PuzzleState, tuple[Optional[PuzzleState], Optional[Action]]],
) -> tuple[tuple[PuzzleState, ...], tuple[Action, ...]]:
    states: list[PuzzleState] = []
    actions: list[Action] = []
    current: Optional[PuzzleState] = end
    while current is not None:
        states.append(current)
        parent, action = parents[current]
        if action is not None:
            actions.append(action)
        current = parent
    states.reverse()
    actions.reverse()
    return tuple(states), tuple(actions)


def _result(
    success: bool,
    status: str,
    algorithm: str,
    heuristic: Optional[str],
    started: float,
    expanded: int = 0,
    generated: int = 0,
    parents: Optional[dict[PuzzleState, tuple[Optional[PuzzleState], Optional[Action]]]] = None,
    goal: Optional[PuzzleState] = None,
    reason: Optional[str] = None,
    trace: Optional[list[SearchEvent]] = None,
) -> SearchResult:
    path: tuple[PuzzleState, ...] = ()
    actions: tuple[Action, ...] = ()
    if success and parents is not None and goal is not None:
        path, actions = _reconstruct(goal, parents)
    return SearchResult(
        success=success,
        status=status,
        algorithm=algorithm,
        heuristic=heuristic,
        path=path,
        actions=actions,
        expanded_nodes=expanded,
        generated_nodes=generated,
        execution_time_sec=time.perf_counter() - started,
        failure_reason=reason,
        trace=tuple(trace or ()),
    )


def _search(
    initial: PuzzleState,
    goal: PuzzleState,
    algorithm: str,
    heuristic_name: Optional[str],
    max_expansions: Optional[int],
    timeout_sec: Optional[float],
    record_trace: bool,
    cancel_check: Optional[Callable[[], bool]],
) -> SearchResult:
    started = time.perf_counter()
    trace: list[SearchEvent] = []
    trace_limit = 8_000
    trace_heuristic = HEURISTICS[heuristic_name or "manhattan"]

    def record(event: str, state: PuzzleState, parent: Optional[PuzzleState], action: Optional[Action], depth: int, g: int, frontier_size: int) -> None:
        if not record_trace or len(trace) >= trace_limit:
            return
        h = trace_heuristic(state, goal)
        trace.append(SearchEvent(len(trace) + 1, event, state, parent, action, depth, g, h, g + h, frontier_size))

    if initial == goal:
        parents = {initial: (None, None)}
        record("goal", initial, None, None, 0, 0, 0)
        return _result(True, "success", algorithm, heuristic_name, started, generated=1, parents=parents, goal=goal, trace=trace)
    if not is_solvable(initial, goal):
        record("unsolvable", initial, None, None, 0, 0, 0)
        return _result(
            False, "unsolvable", algorithm, heuristic_name, started,
            reason="Initial and goal states have different inversion parity",
            trace=trace,
        )

    heuristic = HEURISTICS[heuristic_name] if heuristic_name else None
    parents: dict[PuzzleState, tuple[Optional[PuzzleState], Optional[Action]]] = {initial: (None, None)}
    expanded = 0
    generated = 1

    if algorithm == "bfs":
        frontier: deque[PuzzleState] = deque([initial])
        discovered = {initial}
        depths = {initial: 0}
        record("generated", initial, None, None, 0, 0, 1)
        while frontier:
            if cancel_check is not None and cancel_check():
                return _result(False, "cancelled", algorithm, heuristic_name, started, expanded, generated, reason="Search cancelled", trace=trace)
            if timeout_sec is not None and time.perf_counter() - started >= timeout_sec:
                return _result(False, "timeout", algorithm, heuristic_name, started, expanded, generated, reason="Search time limit reached", trace=trace)
            if max_expansions is not None and expanded >= max_expansions:
                return _result(False, "limit_reached", algorithm, heuristic_name, started, expanded, generated, reason="Expansion limit reached", trace=trace)
            state = frontier.popleft()
            expanded += 1
            state_depth = depths[state]
            record("expanded", state, parents[state][0], parents[state][1], state_depth, state_depth, len(frontier))
            for action, child in get_successors(state):
                if child in discovered:
                    continue
                discovered.add(child)
                parents[child] = (state, action)
                depths[child] = state_depth + 1
                generated += 1
                record("generated", child, state, action, state_depth + 1, state_depth + 1, len(frontier) + 1)
                if child == goal:
                    record("goal", child, state, action, state_depth + 1, state_depth + 1, len(frontier) + 1)
                    return _result(True, "success", algorithm, heuristic_name, started, expanded, generated, parents, goal, trace=trace)
                frontier.append(child)
        return _result(False, "failure", algorithm, heuristic_name, started, expanded, generated, reason="Frontier exhausted", trace=trace)

    # Greedy uses h(n); A* uses g(n) + h(n). Both reopen a state if a shorter path appears.
    assert heuristic is not None
    sequence = itertools.count()
    initial_h = heuristic(initial, goal)
    heap: list[tuple[int, int, int, PuzzleState]] = []
    heapq.heappush(heap, (initial_h, initial_h, next(sequence), initial))
    best_cost = {initial: 0}
    closed_cost: dict[PuzzleState, int] = {}
    depths = {initial: 0}
    record("generated", initial, None, None, 0, 0, 1)

    while heap:
        if cancel_check is not None and cancel_check():
            return _result(False, "cancelled", algorithm, heuristic_name, started, expanded, generated, reason="Search cancelled", trace=trace)
        if timeout_sec is not None and time.perf_counter() - started >= timeout_sec:
            return _result(False, "timeout", algorithm, heuristic_name, started, expanded, generated, reason="Search time limit reached", trace=trace)
        if max_expansions is not None and expanded >= max_expansions:
            return _result(False, "limit_reached", algorithm, heuristic_name, started, expanded, generated, reason="Expansion limit reached", trace=trace)
        _priority, _h, _order, state = heapq.heappop(heap)
        cost = best_cost[state]
        if closed_cost.get(state, float("inf")) <= cost:
            continue
        if state == goal:
            record("goal", state, parents[state][0], parents[state][1], depths[state], cost, len(heap))
            return _result(True, "success", algorithm, heuristic_name, started, expanded, generated, parents, goal, trace=trace)
        closed_cost[state] = cost
        expanded += 1
        record("expanded", state, parents[state][0], parents[state][1], depths[state], cost, len(heap))

        for action, child in get_successors(state):
            new_cost = cost + 1
            if new_cost >= best_cost.get(child, float("inf")):
                continue
            best_cost[child] = new_cost
            parents[child] = (state, action)
            depths[child] = depths[state] + 1
            generated += 1
            child_h = heuristic(child, goal)
            priority = child_h if algorithm == "greedy" else new_cost + child_h
            heapq.heappush(heap, (priority, child_h, next(sequence), child))
            record("generated", child, state, action, depths[child], new_cost, len(heap))

    return _result(False, "failure", algorithm, heuristic_name, started, expanded, generated, reason="Frontier exhausted", trace=trace)


def solve(
    state: Sequence[int],
    algorithm: str = "astar",
    heuristic: str = "manhattan",
    goal: Sequence[int] = GOAL_STATE,
    max_expansions: Optional[int] = None,
    timeout_sec: Optional[float] = None,
    record_trace: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> SearchResult:
    """Solve a board with ``bfs``, ``greedy``, or ``astar``."""
    initial, target = validate_state(state), validate_state(goal)
    algorithm_key = algorithm.strip().lower().replace("*", "star").replace("-", "_").replace(" ", "_")
    algorithm_aliases = {"a_star": "astar", "astar": "astar", "bfs": "bfs", "greedy": "greedy", "gbfs": "greedy"}
    if algorithm_key not in algorithm_aliases:
        raise ValueError("algorithm must be 'bfs', 'greedy', or 'astar'")
    selected_algorithm = algorithm_aliases[algorithm_key]
    heuristic_key = heuristic.strip().lower().replace(" ", "_")
    if heuristic_key not in HEURISTICS:
        raise ValueError("heuristic must be 'manhattan' or 'misplaced'")
    if max_expansions is not None and max_expansions < 0:
        raise ValueError("max_expansions must be non-negative")
    if timeout_sec is not None and timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")
    used_heuristic = None if selected_algorithm == "bfs" else heuristic_key
    return _search(initial, target, selected_algorithm, used_heuristic, max_expansions, timeout_sec, record_trace, cancel_check)


def agent(state: Sequence[int], **kwargs: object) -> Optional[Action]:
    """Return first action on an A* solution path, or None if solved/unsolvable."""
    result = solve(
        state,
        algorithm=str(kwargs.get("algorithm", "astar")),
        heuristic=str(kwargs.get("heuristic", "manhattan")),
        goal=kwargs.get("goal", GOAL_STATE),  # type: ignore[arg-type]
        max_expansions=kwargs.get("max_expansions"),  # type: ignore[arg-type]
        timeout_sec=kwargs.get("timeout_sec"),  # type: ignore[arg-type]
    )
    return result.actions[0] if result.success and result.actions else None


def format_board(state: Sequence[int]) -> str:
    """Render a board as three readable rows."""
    board = validate_state(state)
    return "\n".join(" ".join("_" if tile == 0 else str(tile) for tile in board[row:row + 3]) for row in (0, 3, 6))


def _parse_board(text: str) -> PuzzleState:
    try:
        values = [int(value) for value in text.replace(",", " ").split()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Board must contain nine integers") from exc
    try:
        return validate_state(values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve a standard 8-Puzzle board")
    parser.add_argument("state", type=_parse_board, help="Nine tiles, row-major; use 0 for blank")
    parser.add_argument("--algorithm", choices=("bfs", "greedy", "astar"), default="astar")
    parser.add_argument("--heuristic", choices=tuple(HEURISTICS), default="manhattan")
    parser.add_argument("--timeout", type=float, default=None, help="Optional search time limit in seconds")
    args = parser.parse_args()
    result = solve(args.state, args.algorithm, args.heuristic, timeout_sec=args.timeout)
    print(format_board(args.state))
    if result.success:
        print("Actions:", " ".join(result.actions) if result.actions else "(already solved)")
        print("Moves:", result.solution_length)
    else:
        print("Status:", result.status, "-", result.failure_reason)
    print("Expanded:", result.expanded_nodes)
    print("Generated:", result.generated_nodes)
    print(f"Runtime: {result.execution_time_sec:.6f} s")


if __name__ == "__main__":
    main()
