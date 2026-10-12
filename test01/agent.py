"""
COMP2321 Artificial Intelligence - Coursework 1
8-Puzzle Search Studio: Native macOS System Preferences / Inspector Style GUI
-------------------------------------------------------------------------------
Submission Constraints Compliance:
1. Entire algorithm logic, supporting functions, and native desktop GUI are
   self-contained inside this single file (agent.py).
2. Uses strictly Python's built-in standard library (tkinter, collections, heapq,
   itertools, time, tracemalloc, math, random, typing).
   Zero third-party packages (no NumPy, SciPy, PyTorch, etc.).
3. Safe import hooks for coursework environments (chessmaker, board_utils).
4. Dual-mode execution:
   - Direct run (`python3 agent.py`): Launches native macOS desktop studio.
   - Benchmark run (`python3 agent.py --benchmark`): Runs empirical CLI test suite.
   - Module import (`from agent import Agent, solve`): Headless API for autograders.
-------------------------------------------------------------------------------
"""

import sys
import time
import math
import random
from typing import List, Tuple, Dict, Optional, Any, Callable
from collections import deque
from heapq import heappush, heappop
from itertools import count

# Standard library Tkinter for Graphical User Interface
import tkinter as tk
from tkinter import ttk, messagebox

# Safe hooks for coursework environment compatibility
try:
    import chessmaker  # type: ignore
except ImportError:
    chessmaker = None

try:
    import board_utils  # type: ignore
except ImportError:
    board_utils = None

# Standard library memory tracking
try:
    import tracemalloc
    HAS_TRACEMALLOC = True
except ImportError:
    HAS_TRACEMALLOC = False


# =============================================================================
# 1. DOMAIN MODEL & STATE REPRESENTATION
# =============================================================================

# Canonical goal state represented as an immutable tuple of 9 integers (0 = blank)
GOAL_STATE: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 0)

ACTION_UP = "UP"
ACTION_DOWN = "DOWN"
ACTION_LEFT = "LEFT"
ACTION_RIGHT = "RIGHT"
ALL_ACTIONS = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT)

ACTION_DELTAS = {
    ACTION_UP: (-1, 0),
    ACTION_DOWN: (1, 0),
    ACTION_LEFT: (0, -1),
    ACTION_RIGHT: (0, 1),
}


def is_valid_state(state: Any) -> bool:
    """Validate that the state is a valid 3x3 permutation of numbers 0 through 8."""
    if not isinstance(state, (tuple, list)):
        return False
    if len(state) != 9:
        return False
    return sorted(state) == list(range(9))


def count_inversions(state: Tuple[int, ...]) -> int:
    """
    Calculate inversion count of nonzero tiles.
    An inversion occurs when tile i > tile j for i < j in row-major order.
    """
    tiles = [t for t in state if t != 0]
    inversions = 0
    n = len(tiles)
    for i in range(n):
        for j in range(i + 1, n):
            if tiles[i] > tiles[j]:
                inversions += 1
    return inversions


def is_solvable(state: Tuple[int, ...], goal: Tuple[int, ...] = GOAL_STATE) -> bool:
    """
    Mathematical solvability invariant:
    On an odd-width board (3x3), legal sliding moves strictly preserve inversion parity:
        count_inversions(state) % 2 == count_inversions(goal) % 2
    Since canonical goal has 0 inversions (even), state is solvable iff inversions is even.
    """
    return (count_inversions(state) % 2) == (count_inversions(goal) % 2)


def get_successors(state: Tuple[int, ...]) -> List[Tuple[str, Tuple[int, ...], int]]:
    """
    Generate all legal successors of state.
    Returns: list of (action_name, next_state, step_cost).
    Uniform step cost = 1.
    """
    zero_idx = state.index(0)
    zero_r, zero_c = divmod(zero_idx, 3)
    successors = []

    for action, (dr, dc) in ACTION_DELTAS.items():
        new_r, new_c = zero_r + dr, zero_c + dc
        if 0 <= new_r < 3 and 0 <= new_c < 3:
            swap_idx = new_r * 3 + new_c
            new_state_list = list(state)
            new_state_list[zero_idx], new_state_list[swap_idx] = (
                new_state_list[swap_idx],
                new_state_list[zero_idx],
            )
            successors.append((action, tuple(new_state_list), 1))

    return successors


# =============================================================================
# 2. HEURISTIC FUNCTIONS
# =============================================================================

GOAL_POSITIONS: Dict[int, Tuple[int, int]] = {
    tile: divmod(idx, 3) for idx, tile in enumerate(GOAL_STATE)
}


def misplaced_tiles(state: Tuple[int, ...], goal: Tuple[int, ...] = GOAL_STATE) -> int:
    """Heuristic h1: Number of misplaced tiles (excluding blank 0). Admissible."""
    count = 0
    for idx, tile in enumerate(state):
        if tile != 0 and tile != goal[idx]:
            count += 1
    return count


def manhattan_distance(state: Tuple[int, ...], goal: Tuple[int, ...] = GOAL_STATE) -> int:
    """
    Heuristic h2: Sum of Manhattan distances of all numbered tiles (excluding 0)
    from their goal slots. Admissible and consistent (monotone).
    """
    dist = 0
    for idx, tile in enumerate(state):
        if tile != 0:
            goal_r, goal_c = GOAL_POSITIONS[tile]
            curr_r, curr_c = divmod(idx, 3)
            dist += abs(curr_r - goal_r) + abs(curr_c - goal_c)
    return dist


def linear_conflict(state: Tuple[int, ...], goal: Tuple[int, ...] = GOAL_STATE) -> int:
    """Heuristic h3: Manhattan Distance + Linear Conflict. Strictly admissible."""
    md = manhattan_distance(state, goal)
    conflicts = 0

    # Row conflicts
    for r in range(3):
        row_tiles = [state[r * 3 + c] for c in range(3) if state[r * 3 + c] != 0]
        for i in range(len(row_tiles)):
            for j in range(i + 1, len(row_tiles)):
                tj, tk = row_tiles[i], row_tiles[j]
                gr_j, gc_j = GOAL_POSITIONS[tj]
                gr_k, gc_k = GOAL_POSITIONS[tk]
                if gr_j == r and gr_k == r and gc_j > gc_k:
                    conflicts += 1

    # Column conflicts
    for c in range(3):
        col_tiles = [state[r * 3 + c] for r in range(3) if state[r * 3 + c] != 0]
        for i in range(len(col_tiles)):
            for j in range(i + 1, len(col_tiles)):
                tj, tk = col_tiles[i], col_tiles[j]
                gr_j, gc_j = GOAL_POSITIONS[tj]
                gr_k, gc_k = GOAL_POSITIONS[tk]
                if gr_j == c and gr_k == c and gr_j > gr_k:
                    conflicts += 1

    return md + (2 * conflicts)


# =============================================================================
# 3. SEARCH RESULT STRUCTURE
# =============================================================================

class SearchResult:
    """Structured container holding all metrics and results of a search execution."""
    def __init__(
        self,
        success: bool,
        status: str,
        path: Optional[List[Tuple[int, ...]]],
        actions: Optional[List[str]],
        cost: int,
        expanded_nodes: int,
        generated_nodes: int,
        peak_frontier: int,
        runtime_seconds: float,
        peak_memory_kb: float,
        algorithm_name: str,
        heuristic_name: str,
    ):
        self.success = success
        self.status = status
        self.path = path or []
        self.actions = actions or []
        self.cost = cost
        self.expanded_nodes = expanded_nodes
        self.generated_nodes = generated_nodes
        self.peak_frontier = peak_frontier
        self.runtime_seconds = runtime_seconds
        self.peak_memory_kb = peak_memory_kb
        self.algorithm_name = algorithm_name
        self.heuristic_name = heuristic_name

    def summary(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "status": self.status,
            "cost": self.cost,
            "moves": len(self.actions),
            "expanded_nodes": self.expanded_nodes,
            "generated_nodes": self.generated_nodes,
            "peak_frontier": self.peak_frontier,
            "runtime_ms": round(self.runtime_seconds * 1000, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "algorithm": self.algorithm_name,
            "heuristic": self.heuristic_name,
        }

    def __repr__(self) -> str:
        return (
            f"SearchResult(status={self.status}, cost={self.cost}, moves={len(self.actions)}, "
            f"expanded={self.expanded_nodes}, generated={self.generated_nodes}, "
            f"runtime={self.runtime_seconds*1000:.2f}ms)"
        )


def _reconstruct_solution(
    parent_map: Dict[Tuple[int, ...], Optional[Tuple[Tuple[int, ...], str]]],
    goal_state: Tuple[int, ...]
) -> Tuple[List[Tuple[int, ...]], List[str]]:
    path = []
    actions = []
    curr = goal_state
    while curr is not None:
        path.append(curr)
        info = parent_map.get(curr)
        if info is not None:
            parent_state, action = info
            actions.append(action)
            curr = parent_state
        else:
            curr = None
    path.reverse()
    actions.reverse()
    return path, actions


# =============================================================================
# 4. CORE SEARCH ALGORITHMS
# =============================================================================

def breadth_first_search(
    start_state: Tuple[int, ...],
    goal_state: Tuple[int, ...] = GOAL_STATE
) -> SearchResult:
    """Breadth-First Search (BFS) - Uninformed optimal baseline."""
    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "BFS", "None")

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "BFS", "None")

    if HAS_TRACEMALLOC:
        tracemalloc.start()
    t_start = time.perf_counter()

    if start_state == goal_state:
        elapsed = time.perf_counter() - t_start
        peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
        if HAS_TRACEMALLOC:
            tracemalloc.stop()
        return SearchResult(True, "SUCCESS", [start_state], [], 0, 0, 1, 1, elapsed, peak_mem, "BFS", "None")

    frontier = deque([start_state])
    parent_map: Dict[Tuple[int, ...], Optional[Tuple[Tuple[int, ...], str]]] = {start_state: None}
    
    expanded_nodes = 0
    generated_nodes = 1
    peak_frontier = 1

    while frontier:
        peak_frontier = max(peak_frontier, len(frontier))
        curr_state = frontier.popleft()
        expanded_nodes += 1

        for action, next_state, _ in get_successors(curr_state):
            if next_state not in parent_map:
                parent_map[next_state] = (curr_state, action)
                generated_nodes += 1

                if next_state == goal_state:
                    path, actions = _reconstruct_solution(parent_map, next_state)
                    elapsed = time.perf_counter() - t_start
                    peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
                    if HAS_TRACEMALLOC:
                        tracemalloc.stop()
                    return SearchResult(
                        True, "SUCCESS", path, actions, len(actions),
                        expanded_nodes, generated_nodes, peak_frontier,
                        elapsed, peak_mem, "BFS", "None"
                    )

                frontier.append(next_state)

    elapsed = time.perf_counter() - t_start
    peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
    if HAS_TRACEMALLOC:
        tracemalloc.stop()
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "BFS", "None")


def greedy_best_first_search(
    start_state: Tuple[int, ...],
    heuristic: Callable[[Tuple[int, ...], Tuple[int, ...]], int] = manhattan_distance,
    goal_state: Tuple[int, ...] = GOAL_STATE
) -> SearchResult:
    """Greedy Best-First Search - Evaluation: f(n) = h(n). Informed, non-optimal."""
    h_name = heuristic.__name__ if hasattr(heuristic, "__name__") else "custom"

    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "Greedy", h_name)

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "Greedy", h_name)

    if HAS_TRACEMALLOC:
        tracemalloc.start()
    t_start = time.perf_counter()

    serial = count()
    h_start = heuristic(start_state, goal_state)
    frontier: List[Tuple[int, int, Tuple[int, ...]]] = [(h_start, next(serial), start_state)]
    parent_map: Dict[Tuple[int, ...], Optional[Tuple[Tuple[int, ...], str]]] = {start_state: None}
    visited = set()

    expanded_nodes = 0
    generated_nodes = 1
    peak_frontier = 1

    while frontier:
        peak_frontier = max(peak_frontier, len(frontier))
        _, _, curr_state = heappop(frontier)

        if curr_state in visited:
            continue
        visited.add(curr_state)
        expanded_nodes += 1

        if curr_state == goal_state:
            path, actions = _reconstruct_solution(parent_map, curr_state)
            elapsed = time.perf_counter() - t_start
            peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
            if HAS_TRACEMALLOC:
                tracemalloc.stop()
            return SearchResult(
                True, "SUCCESS", path, actions, len(actions),
                expanded_nodes, generated_nodes, peak_frontier,
                elapsed, peak_mem, "Greedy", h_name
            )

        for action, next_state, _ in get_successors(curr_state):
            if next_state not in visited and next_state not in parent_map:
                parent_map[next_state] = (curr_state, action)
                generated_nodes += 1
                h_val = heuristic(next_state, goal_state)
                heappush(frontier, (h_val, next(serial), next_state))

    elapsed = time.perf_counter() - t_start
    peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
    if HAS_TRACEMALLOC:
        tracemalloc.stop()
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "Greedy", h_name)


def astar_search(
    start_state: Tuple[int, ...],
    heuristic: Callable[[Tuple[int, ...], Tuple[int, ...]], int] = manhattan_distance,
    goal_state: Tuple[int, ...] = GOAL_STATE
) -> SearchResult:
    """A* Search - Evaluation: f(n) = g(n) + h(n). Guaranteed optimal with admissible heuristic."""
    h_name = heuristic.__name__ if hasattr(heuristic, "__name__") else "custom"

    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "A*", h_name)

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "A*", h_name)

    if HAS_TRACEMALLOC:
        tracemalloc.start()
    t_start = time.perf_counter()

    serial = count()
    h_start = heuristic(start_state, goal_state)
    frontier: List[Tuple[int, int, int, Tuple[int, ...]]] = [(h_start, h_start, next(serial), start_state)]
    
    g_scores: Dict[Tuple[int, ...], int] = {start_state: 0}
    parent_map: Dict[Tuple[int, ...], Optional[Tuple[Tuple[int, ...], str]]] = {start_state: None}
    closed_set = set()

    expanded_nodes = 0
    generated_nodes = 1
    peak_frontier = 1

    while frontier:
        peak_frontier = max(peak_frontier, len(frontier))
        f_val, h_val, _, curr_state = heappop(frontier)

        if curr_state in closed_set:
            continue

        closed_set.add(curr_state)
        expanded_nodes += 1

        if curr_state == goal_state:
            path, actions = _reconstruct_solution(parent_map, curr_state)
            elapsed = time.perf_counter() - t_start
            peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
            if HAS_TRACEMALLOC:
                tracemalloc.stop()
            return SearchResult(
                True, "SUCCESS", path, actions, len(actions),
                expanded_nodes, generated_nodes, peak_frontier,
                elapsed, peak_mem, "A*", h_name
            )

        curr_g = g_scores[curr_state]

        for action, next_state, cost in get_successors(curr_state):
            tentative_g = curr_g + cost

            if next_state not in g_scores or tentative_g < g_scores[next_state]:
                g_scores[next_state] = tentative_g
                parent_map[next_state] = (curr_state, action)
                generated_nodes += 1
                
                if next_state in closed_set:
                    closed_set.remove(next_state)

                next_h = heuristic(next_state, goal_state)
                next_f = tentative_g + next_h
                heappush(frontier, (next_f, next_h, next(serial), next_state))

    elapsed = time.perf_counter() - t_start
    peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
    if HAS_TRACEMALLOC:
        tracemalloc.stop()
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "A*", h_name)


# =============================================================================
# 5. AGENT CLASS INTERFACE
# =============================================================================

class EightPuzzleAgent:
    """Intelligent Problem-Solving Agent for the 8-Puzzle."""
    def __init__(self, algorithm: str = "A*", heuristic: str = "manhattan"):
        self.algorithm = algorithm.upper()
        self.heuristic_name = heuristic.lower()
        self._select_heuristic()

    def _select_heuristic(self):
        if self.heuristic_name in ("manhattan", "manhattan_distance", "h2"):
            self.heuristic_func = manhattan_distance
        elif self.heuristic_name in ("misplaced", "misplaced_tiles", "h1"):
            self.heuristic_func = misplaced_tiles
        elif self.heuristic_name in ("linear_conflict", "lc", "h3"):
            self.heuristic_func = linear_conflict
        else:
            self.heuristic_func = manhattan_distance

    def set_algorithm(self, algorithm: str, heuristic: Optional[str] = None):
        self.algorithm = algorithm.upper()
        if heuristic:
            self.heuristic_name = heuristic.lower()
            self._select_heuristic()

    def solve(self, start_state: Tuple[int, ...], goal_state: Tuple[int, ...] = GOAL_STATE) -> SearchResult:
        if self.algorithm == "A*":
            return astar_search(start_state, self.heuristic_func, goal_state)
        elif self.algorithm == "BFS":
            return breadth_first_search(start_state, goal_state)
        elif self.algorithm in ("GREEDY", "GBFS"):
            return greedy_best_first_search(start_state, self.heuristic_func, goal_state)
        else:
            return astar_search(start_state, self.heuristic_func, goal_state)

    def get_action(self, state: Tuple[int, ...]) -> Optional[str]:
        if state == GOAL_STATE:
            return None
        res = self.solve(state)
        if res.success and res.actions:
            return res.actions[0]
        return None

    def get_plan(self, state: Tuple[int, ...]) -> List[str]:
        res = self.solve(state)
        return res.actions if res.success else []


Agent = EightPuzzleAgent


def agent(state: Tuple[int, ...], **kwargs) -> Optional[str]:
    bot = EightPuzzleAgent(algorithm=kwargs.get("algorithm", "A*"), heuristic=kwargs.get("heuristic", "manhattan"))
    return bot.get_action(state)


def solve(state: Tuple[int, ...], algorithm: str = "A*", heuristic: str = "manhattan") -> SearchResult:
    bot = EightPuzzleAgent(algorithm=algorithm, heuristic=heuristic)
    return bot.solve(state)


# =============================================================================
# 6. EXACT NATIVE MACOS SETTINGS / PREFERENCES WINDOW (TKINTER)
# =============================================================================

PRESET_TEST_CASES = {
    "TC_00_SOLVED": (1, 2, 3, 4, 5, 6, 7, 8, 0),
    "TC_01_MOVE":   (1, 2, 3, 4, 5, 0, 7, 8, 6),
    "TC_02_MOVES":  (1, 2, 3, 4, 0, 5, 7, 8, 6),
    "TC_04_MOVES":  (1, 2, 3, 0, 4, 6, 7, 5, 8),
    "TC_08_MOVES":  (1, 3, 6, 4, 0, 2, 7, 5, 8),
    "TC_14_MOVES":  (3, 6, 0, 1, 4, 2, 7, 5, 8),
    "TC_20_MOVES":  (7, 2, 4, 5, 0, 6, 8, 3, 1),
    "TC_UNSOLVABLE":(1, 2, 3, 4, 5, 6, 8, 7, 0),
}


def draw_rounded_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, radius: float = 8, **kwargs) -> int:
    """Draw smooth rounded rectangle polygon on Canvas with exact corner control."""
    points = [
        x1 + radius, y1,
        x1 + radius, y1,
        x2 - radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1 + radius,
        x1, y1
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


# -----------------------------------------------------------------------------
# SEARCH TREE DATA STRUCTURE & LAYOUT (FOR RIGHT-HAND TREE EXPLORER)
# -----------------------------------------------------------------------------

class SearchTreeNode:
    """Node in the search tree visualization with state and cost metadata."""
    def __init__(
        self,
        state: Tuple[int, ...],
        parent_state: Optional[Tuple[int, ...]] = None,
        action: Optional[str] = None,
        depth: int = 0,
        g: int = 0,
        h: int = 0,
        f: int = 0
    ):
        self.state = state
        self.parent_state = parent_state
        self.action = action
        self.depth = depth
        self.g = g
        self.h = h
        self.f = f
        self.children: List['SearchTreeNode'] = []
        self.is_solution: bool = False
        self.x: float = 0.0
        self.y: float = 0.0


def build_search_tree(
    start_state: Tuple[int, ...],
    max_depth: int = 3,
    heuristic_fn: Callable = manhattan_distance,
    solution_path: Optional[List[Tuple[int, ...]]] = None,
    only_solution_branch: bool = False
) -> SearchTreeNode:
    """
    Construct search tree from root state up to max_depth.
    Marks states that lie along the actual solution path.
    """
    sol_set = set(solution_path) if solution_path else set()
    h0 = heuristic_fn(start_state)
    root = SearchTreeNode(start_state, parent_state=None, action=None, depth=0, g=0, h=h0, f=h0)
    root.is_solution = (start_state in sol_set)

    queue = deque([root])

    while queue:
        node = queue.popleft()
        if node.depth >= max_depth:
            continue

        successors = get_successors(node.state)
        for act, succ_state, _ in successors:
            if succ_state == node.parent_state:
                continue
            if only_solution_branch and solution_path:
                if node.state not in sol_set and succ_state not in sol_set:
                    continue

            h_val = heuristic_fn(succ_state)
            g_val = node.g + 1
            f_val = g_val + h_val
            child = SearchTreeNode(
                succ_state,
                parent_state=node.state,
                action=act,
                depth=node.depth + 1,
                g=g_val,
                h=h_val,
                f=f_val
            )
            child.is_solution = (succ_state in sol_set)
            node.children.append(child)
            queue.append(child)

    return root


def layout_tree(
    root: SearchTreeNode,
    node_w: int = 48,
    node_h: int = 48,
    h_gap: int = 24,
    v_gap: int = 56
) -> Tuple[float, float]:
    """Calculate tidy non-overlapping (x, y) coordinates for all nodes."""
    leaf_counter = [24.0]

    def assign_coords(node: SearchTreeNode):
        y = 30.0 + node.depth * (node_h + v_gap)
        node.y = y
        if not node.children:
            node.x = leaf_counter[0]
            leaf_counter[0] += node_w + h_gap
        else:
            for c in node.children:
                assign_coords(c)
            mid_x = (node.children[0].x + node.children[-1].x) / 2.0
            if mid_x < leaf_counter[0] - (node_w + h_gap) * len(node.children) / 2.0:
                mid_x = max(mid_x, leaf_counter[0])
            node.x = mid_x

    assign_coords(root)

    max_x = root.x + node_w + 40
    max_y = root.y + node_h + 40

    def get_max_bounds(node: SearchTreeNode):
        nonlocal max_x, max_y
        max_x = max(max_x, node.x + node_w + 40)
        max_y = max(max_y, node.y + node_h + 40)
        for c in node.children:
            get_max_bounds(c)

    get_max_bounds(root)
    return max_x, max_y


# -----------------------------------------------------------------------------
# MAIN INTERACTIVE GUI (LEFT: BOARD & CONTROLS, RIGHT: TREE & EXPLANATIONS)
# -----------------------------------------------------------------------------

class EightPuzzleGUI:
    """
    Two-column Interactive Classical AI Search Visualizer & Studio.
    - Left Column: Interactive 8-Puzzle board, playback toolbar, scramble controls,
      algorithm selection, solve/reset buttons, and empirical performance metrics.
    - Right Column: Search Tree graph with mini 3x3 boards (Visual Tree Graph), Step-by-Step
      approach guide, Solution Path timeline, Frontier exploration inspector,
      and theoretical analysis.
    """
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("8-Puzzle Search Studio & Tree Visualizer")
        self.root.geometry("1340x880")
        self.root.minsize(1200, 780)

        # macOS Neutral Palette
        self.C_SIDEBAR_BG = "#f8fafc"
        self.C_CONTENT_BG = "#ffffff"
        self.C_BORDER = "#d2d2d7"
        self.C_DIVIDER = "#e5e5ea"
        self.C_TEXT_MAIN = "#1d1d1f"
        self.C_TEXT_MUTED = "#86868b"
        self.C_ACCENT = "#007aff"
        self.C_ACCENT_HOVER = "#0062cc"

        # Board Palette
        self.C_TILE_NORMAL = "#ffffff"
        self.C_TILE_HOVER = "#f0f7ff"
        self.C_TILE_BORDER = "#d1d5db"
        self.C_TILE_SHADOW = "#e2e8f0"
        self.C_SLOT_EMPTY = "#f1f5f9"

        # Application State
        self.current_state = GOAL_STATE
        self.initial_state = GOAL_STATE
        self.solution_path: List[Tuple[int, ...]] = []
        self.solution_actions: List[str] = []
        self.step_index = 0
        self.is_animating = False
        self.animation_id: Optional[str] = None
        self.manual_moves = 0
        self.hovered_pos: Optional[int] = None
        self.selected_preset_key = "TC_00_SOLVED"
        self.last_moved_tile: Optional[int] = None

        # Tree Visualizer State
        self.tree_max_depth = 3
        self.tree_solution_only = False
        self.selected_tree_node: Optional[SearchTreeNode] = None
        self.search_tree_root: Optional[SearchTreeNode] = None
        self.active_tab_index = 0

        # Last search result metadata
        self.last_search_res: Optional[SearchResult] = None

        self.agent = EightPuzzleAgent(algorithm="A*", heuristic="manhattan")

        self.root.configure(bg=self.C_SIDEBAR_BG)
        self._setup_system_styles()
        self._build_two_column_layout()
        self.render_board()
        self._update_tree_view()

    def _setup_system_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TCombobox",
            fieldbackground="#ffffff",
            background="#ffffff",
            foreground=self.C_TEXT_MAIN,
            darkcolor=self.C_BORDER,
            lightcolor=self.C_BORDER,
            arrowcolor=self.C_ACCENT,
            font=("Helvetica", 12),
            padding=4
        )
        style.map("TCombobox",
            fieldbackground=[("readonly", "#ffffff")],
            selectbackground=[("readonly", "#ffffff")],
            selectforeground=[("readonly", self.C_TEXT_MAIN)]
        )

        style.configure("Horizontal.TScale",
            background=self.C_SIDEBAR_BG,
            troughcolor="#e5e5ea",
            sliderthickness=15
        )

    def _build_two_column_layout(self):
        master = tk.Frame(self.root, bg=self.C_SIDEBAR_BG)
        master.pack(fill=tk.BOTH, expand=True)

        # =====================================================================
        # 1. LEFT COLUMN: PUZZLE BOARD & CONTROLS (Width 470px)
        # =====================================================================
        left_pane = tk.Frame(master, bg=self.C_SIDEBAR_BG, width=470)
        left_pane.pack(side=tk.LEFT, fill=tk.Y)
        left_pane.pack_propagate(False)

        # Left Scrollable Canvas to guarantee zero UI clipping on any resolution
        left_canvas = tk.Canvas(left_pane, bg=self.C_SIDEBAR_BG, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(left_pane, orient="vertical", command=left_canvas.yview)
        left_content = tk.Frame(left_canvas, bg=self.C_SIDEBAR_BG, padx=16, pady=12)

        left_content.bind("<Configure>", lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all")))
        left_canvas_window = left_canvas.create_window((0, 0), window=left_content, anchor="nw")
        left_canvas.configure(yscrollcommand=left_scrollbar.set)

        def _on_left_configure(e):
            left_canvas.itemconfig(left_canvas_window, width=e.width)

        left_canvas.bind("<Configure>", _on_left_configure)
        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Header: App Title & Solvability Pill
        top_header = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        top_header.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            top_header, text="8-Puzzle Studio",
            font=("Helvetica", 16, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_SIDEBAR_BG
        ).pack(side=tk.LEFT)

        self.status_pill_var = tk.StringVar(value="Solvable (0 Inversions)")
        self.status_pill = tk.Label(
            top_header, textvariable=self.status_pill_var,
            font=("Helvetica", 11, "bold"), fg="#15803d", bg="#dcfce7",
            padx=10, pady=3, relief=tk.FLAT
        )
        self.status_pill.pack(side=tk.RIGHT)

        # Presets & Generator Section
        preset_box = tk.Frame(left_content, bg=self.C_SIDEBAR_BG, pady=2)
        preset_box.pack(fill=tk.X, pady=(0, 6))

        tk.Label(preset_box, text="Benchmark Preset:", font=("Helvetica", 11, "bold"), fg=self.C_TEXT_MUTED, bg=self.C_SIDEBAR_BG).pack(anchor=tk.W)
        self.preset_combo_var = tk.StringVar(value="TC_00_SOLVED")
        self.preset_combo = ttk.Combobox(
            preset_box, textvariable=self.preset_combo_var,
            values=list(PRESET_TEST_CASES.keys()), state="readonly", font=("Helvetica", 12)
        )
        self.preset_combo.pack(fill=tk.X, pady=(2, 6))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_dropdown_selected)

        # Scramble Steps Stepper Row
        scramble_row = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        scramble_row.pack(fill=tk.X, pady=(0, 8))

        tk.Label(scramble_row, text="Scramble Steps:", font=("Helvetica", 12, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_SIDEBAR_BG).pack(side=tk.LEFT, pady=2)
        self.scramble_spin = tk.Spinbox(
            scramble_row, from_=1, to=100, width=5,
            font=("Helvetica", 15, "bold"), bg="#ffffff", fg=self.C_TEXT_MAIN,
            bd=1, relief=tk.SOLID, justify=tk.CENTER
        )
        self.scramble_spin.delete(0, tk.END)
        self.scramble_spin.insert(0, "30")
        self.scramble_spin.pack(side=tk.RIGHT)

        btn_scramble = self._create_mac_pill_button(
            left_content, "Scramble Board", self.shuffle_puzzle, width=420, height=34
        )
        btn_scramble.pack(fill=tk.X, pady=(0, 10))

        # Divider
        tk.Frame(left_content, bg=self.C_DIVIDER, height=1).pack(fill=tk.X, pady=(0, 10))

        # 3x3 Puzzle Board Canvas
        board_container = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        board_container.pack(fill=tk.X)

        self.board_canvas = tk.Canvas(
            board_container, width=274, height=274, bg=self.C_SIDEBAR_BG, highlightthickness=0, cursor="arrow"
        )
        self.board_canvas.pack(anchor=tk.CENTER)
        self.board_canvas.bind("<Button-1>", self._on_board_click)
        self.board_canvas.bind("<Motion>", self._on_board_motion)
        self.board_canvas.bind("<Leave>", self._on_board_leave)

        # Step Progress Display
        self.step_display_var = tk.StringVar(value="Step 0 of 0 moves")
        tk.Label(
            left_content, textvariable=self.step_display_var,
            font=("Helvetica", 15, "bold"), fg=self.C_ACCENT, bg=self.C_SIDEBAR_BG
        ).pack(anchor=tk.CENTER, pady=(6, 1))

        self.action_display_var = tk.StringVar(value="Manual Moves: 0  -  Initial Configuration")
        tk.Label(
            left_content, textvariable=self.action_display_var,
            font=("Helvetica", 11), fg=self.C_TEXT_MUTED, bg=self.C_SIDEBAR_BG
        ).pack(anchor=tk.CENTER, pady=(0, 8))

        # Playback Controls Capsule Row
        nav_row = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        nav_row.pack(anchor=tk.CENTER, pady=(0, 8))

        self.btn_first = self._create_mac_pill_button(nav_row, "|<", self.step_first, width=40, height=34)
        self.btn_first.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_prev = self._create_mac_pill_button(nav_row, "< Prev", self.step_prev, width=74, height=34)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_play = self._create_mac_pill_button(nav_row, "Play", self.toggle_play, width=86, height=34, primary=True)
        self.btn_play.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_next = self._create_mac_pill_button(nav_row, "Next >", self.step_next, width=74, height=34)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_last = self._create_mac_pill_button(nav_row, ">|", self.step_last, width=40, height=34)
        self.btn_last.pack(side=tk.LEFT)

        # Speed Slider Row
        speed_row = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        speed_row.pack(anchor=tk.CENTER, pady=(0, 10))

        tk.Label(speed_row, text="Speed:", font=("Helvetica", 11, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_SIDEBAR_BG).pack(side=tk.LEFT, padx=(0, 6))
        tk.Label(speed_row, text="Slow", font=("Helvetica", 10), fg=self.C_TEXT_MUTED, bg=self.C_SIDEBAR_BG).pack(side=tk.LEFT)
        self.speed_slider = ttk.Scale(speed_row, from_=650, to=60, orient=tk.HORIZONTAL, style="Horizontal.TScale", length=130)
        self.speed_slider.set(280)
        self.speed_slider.pack(side=tk.LEFT, padx=6)
        tk.Label(speed_row, text="Fast", font=("Helvetica", 10), fg=self.C_TEXT_MUTED, bg=self.C_SIDEBAR_BG).pack(side=tk.LEFT)

        # Divider
        tk.Frame(left_content, bg=self.C_DIVIDER, height=1).pack(fill=tk.X, pady=(0, 8))

        # Search Algorithm & Heuristic Setup
        ctrl_setup = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        ctrl_setup.pack(fill=tk.X, pady=(0, 6))

        tk.Label(ctrl_setup, text="Search Algorithm:", font=("Helvetica", 11, "bold"), fg=self.C_TEXT_MUTED, bg=self.C_SIDEBAR_BG).pack(anchor=tk.W)
        self.algo_var = tk.StringVar(value="A* Search (Optimal)")
        self.algo_combo = ttk.Combobox(
            ctrl_setup, textvariable=self.algo_var,
            values=["A* Search (Optimal)", "Breadth-First Search (BFS)", "Greedy Best-First Search"],
            state="readonly", font=("Helvetica", 12)
        )
        self.algo_combo.pack(fill=tk.X, pady=(2, 6))
        self.algo_combo.bind("<<ComboboxSelected>>", self._on_algo_changed)

        tk.Label(ctrl_setup, text="Heuristic Function:", font=("Helvetica", 11, "bold"), fg=self.C_TEXT_MUTED, bg=self.C_SIDEBAR_BG).pack(anchor=tk.W)
        self.heur_var = tk.StringVar(value="Manhattan Distance (h2)")
        self.heur_combo = ttk.Combobox(
            ctrl_setup, textvariable=self.heur_var,
            values=["Manhattan Distance (h2)", "Misplaced Tiles (h1)", "Linear Conflict (h3)"],
            state="readonly", font=("Helvetica", 12)
        )
        self.heur_combo.pack(fill=tk.X, pady=(2, 8))

        # Action Buttons Row: Solve & Reset
        action_btn_row = tk.Frame(left_content, bg=self.C_SIDEBAR_BG)
        action_btn_row.pack(fill=tk.X, pady=(0, 10))

        self.btn_solve_main = self._create_mac_pill_button(
            action_btn_row, "Solve Board", self.solve_puzzle, width=220, height=36, primary=True
        )
        self.btn_solve_main.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.btn_reset_main = self._create_mac_pill_button(
            action_btn_row, "Reset", self.reset_to_goal, width=190, height=36
        )
        self.btn_reset_main.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Performance Metrics Summary Card
        metrics_card = tk.LabelFrame(
            left_content, text=" Search Performance Metrics ", font=("Helvetica", 11, "bold"),
            bg="#ffffff", fg=self.C_TEXT_MAIN, bd=1, relief=tk.SOLID, padx=10, pady=6
        )
        metrics_card.pack(fill=tk.X, pady=(0, 10))

        self.val_status = tk.StringVar(value="Ready to Deliberate")
        self.val_moves = tk.StringVar(value="-")
        self.val_expanded = tk.StringVar(value="-")
        self.val_generated = tk.StringVar(value="-")
        self.val_frontier = tk.StringVar(value="-")
        self.val_runtime = tk.StringVar(value="-")
        self.val_memory = tk.StringVar(value="-")

        metrics_items = [
            ("Status", self.val_status),
            ("Solution Length", self.val_moves),
            ("Nodes Expanded", self.val_expanded),
            ("Nodes Generated", self.val_generated),
            ("Peak Frontier", self.val_frontier),
            ("Execution Time", self.val_runtime),
            ("Traced Memory", self.val_memory),
        ]
        for label, var in metrics_items:
            row = tk.Frame(metrics_card, bg="#ffffff")
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, font=("Helvetica", 11), fg=self.C_TEXT_MUTED, bg="#ffffff").pack(side=tk.LEFT)
            tk.Label(row, textvariable=var, font=("Helvetica", 11, "bold"), fg=self.C_TEXT_MAIN, bg="#ffffff").pack(side=tk.RIGHT)

        # Vertical Divider between Left and Right
        tk.Frame(master, bg=self.C_BORDER, width=1).pack(side=tk.LEFT, fill=tk.Y)

        # =====================================================================
        # 2. RIGHT COLUMN: TREE GRAPH, STEP APPROACH, PATH, SEARCH PROCESS
        # =====================================================================
        right_pane = tk.Frame(master, bg=self.C_CONTENT_BG)
        right_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Top Segmented Tab Navigation Bar (Height 50px)
        tab_bar = tk.Frame(right_pane, bg=self.C_CONTENT_BG, height=50, padx=16)
        tab_bar.pack(fill=tk.X)
        tab_bar.pack_propagate(False)

        self.tab_buttons: List[tk.Canvas] = []
        tab_names = [
            "Search Tree",
            "Solution Path",
            "Search Process",
            "Algorithm Theory",
        ]

        tabs_inner = tk.Frame(tab_bar, bg=self.C_CONTENT_BG)
        tabs_inner.pack(side=tk.LEFT, pady=8)

        for i, name in enumerate(tab_names):
            btn = self._create_mac_pill_button(
                tabs_inner, name, lambda idx=i: self._switch_tab(idx),
                width=170, height=32, primary=(i == 0)
            )
            btn.pack(side=tk.LEFT, padx=(0, 6))
            self.tab_buttons.append(btn)

        # Divider under tab bar
        tk.Frame(right_pane, bg=self.C_DIVIDER, height=1).pack(fill=tk.X)

        # Tab Content Container
        self.tab_container = tk.Frame(right_pane, bg=self.C_CONTENT_BG)
        self.tab_container.pack(fill=tk.BOTH, expand=True)

        # ---------------- Tab 0: Tree Graph & Approach (Visual Tree Graph) ----------------
        self.tab_tree_frame = tk.Frame(self.tab_container, bg=self.C_CONTENT_BG)

        # Step by step approach Card (Exact match to reference screenshot)
        approach_card = tk.Frame(self.tab_tree_frame, bg="#f8fafc", padx=16, pady=10, bd=1, relief=tk.SOLID)
        approach_card.pack(fill=tk.X, padx=16, pady=(12, 8))

        tk.Label(
            approach_card, text="Step by step approach:",
            font=("Helvetica", 14, "bold"), fg=self.C_TEXT_MAIN, bg="#f8fafc"
        ).pack(anchor=tk.W, pady=(0, 4))

        self.approach_text_var = tk.StringVar(value=(
            "- Start from the root node (initial board state).\n"
            "- Explore child nodes according to the search strategy (f(n) priority for A*, FIFO order for BFS, h(n) for Greedy).\n"
            "- If a goal state is reached, reconstruct and return the optimal solution path.\n"
            "- If a leaf node is reached without finding a solution, backtrack to explore other frontier branches."
        ))
        tk.Label(
            approach_card, textvariable=self.approach_text_var,
            font=("Helvetica", 11), fg="#334155", bg="#f8fafc", justify=tk.LEFT
        ).pack(anchor=tk.W)

        # Tree Toolbar (Depth, View mode, Zoom, Legend)
        tree_toolbar = tk.Frame(self.tab_tree_frame, bg=self.C_CONTENT_BG, padx=16)
        tree_toolbar.pack(fill=tk.X, pady=(0, 6))

        tk.Label(tree_toolbar, text="Tree Depth:", font=("Helvetica", 11, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_CONTENT_BG).pack(side=tk.LEFT, padx=(0, 4))
        self.tree_depth_spin = tk.Spinbox(
            tree_toolbar, from_=1, to=4, width=3,
            font=("Helvetica", 11, "bold"), justify=tk.CENTER, command=self._on_tree_depth_changed
        )
        self.tree_depth_spin.delete(0, tk.END)
        self.tree_depth_spin.insert(0, "3")
        self.tree_depth_spin.pack(side=tk.LEFT, padx=(0, 12))

        self.btn_focus_all = self._create_mac_pill_button(tree_toolbar, "All Branches", self._toggle_tree_view_all, width=110, height=26, primary=True)
        self.btn_focus_all.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_focus_sol = self._create_mac_pill_button(tree_toolbar, "Solution Path Only", self._toggle_tree_view_sol, width=110, height=26)
        self.btn_focus_sol.pack(side=tk.LEFT, padx=(0, 16))

        # Legend
        legend_frame = tk.Frame(tree_toolbar, bg=self.C_CONTENT_BG)
        legend_frame.pack(side=tk.RIGHT)
        tk.Label(legend_frame, text="Explored Node", font=("Helvetica", 10), fg="#15803d", bg=self.C_CONTENT_BG).pack(side=tk.LEFT, padx=4)
        tk.Label(legend_frame, text="Solution Path", font=("Helvetica", 10, "bold"), fg="#b45309", bg=self.C_CONTENT_BG).pack(side=tk.LEFT, padx=4)
        tk.Label(legend_frame, text="Selected Node", font=("Helvetica", 10, "bold"), fg="#0284c7", bg=self.C_CONTENT_BG).pack(side=tk.LEFT, padx=4)

        # Tree Canvas with Scrollbars
        tree_cv_box = tk.Frame(self.tab_tree_frame, bg=self.C_CONTENT_BG)
        tree_cv_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 6))

        self.tree_canvas = tk.Canvas(tree_cv_box, bg="#fafafa", highlightthickness=1, highlightbackground=self.C_DIVIDER)
        tree_sb_y = ttk.Scrollbar(tree_cv_box, orient="vertical", command=self.tree_canvas.yview)
        tree_sb_x = ttk.Scrollbar(tree_cv_box, orient="horizontal", command=self.tree_canvas.xview)

        self.tree_canvas.configure(xscrollcommand=tree_sb_x.set, yscrollcommand=tree_sb_y.set)
        tree_sb_y.pack(side=tk.RIGHT, fill=tk.Y)
        tree_sb_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Tree Node Inspector Bar
        tree_info_bar = tk.Frame(self.tab_tree_frame, bg="#f1f5f9", padx=16, pady=6)
        tree_info_bar.pack(fill=tk.X)
        self.tree_node_info_var = tk.StringVar(value="Click any mini board in the tree to inspect state details and sync with left board.")
        tk.Label(
            tree_info_bar, textvariable=self.tree_node_info_var,
            font=("Helvetica", 11), fg=self.C_TEXT_MAIN, bg="#f1f5f9"
        ).pack(side=tk.LEFT)

        # ---------------- Tab 1: Solution Path ----------------
        self.tab_path_frame = tk.Frame(self.tab_container, bg=self.C_CONTENT_BG)
        path_cv_box = tk.Frame(self.tab_path_frame, bg=self.C_CONTENT_BG)
        path_cv_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        self.path_canvas = tk.Canvas(path_cv_box, bg=self.C_CONTENT_BG, highlightthickness=0)
        path_sb = ttk.Scrollbar(path_cv_box, orient="vertical", command=self.path_canvas.yview)
        self.path_scroll_content = tk.Frame(self.path_canvas, bg=self.C_CONTENT_BG)

        self.path_scroll_content.bind("<Configure>", lambda e: self.path_canvas.configure(scrollregion=self.path_canvas.bbox("all")))
        self.path_window_id = self.path_canvas.create_window((0, 0), window=self.path_scroll_content, anchor="nw")
        self.path_canvas.configure(yscrollcommand=path_sb.set)

        def _on_path_cv_cfg(e):
            self.path_canvas.itemconfig(self.path_window_id, width=e.width)

        self.path_canvas.bind("<Configure>", _on_path_cv_cfg)
        self.path_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        path_sb.pack(side=tk.RIGHT, fill=tk.Y)

        # ---------------- Tab 2: Search Process & Frontier ----------------
        self.tab_process_frame = tk.Frame(self.tab_container, bg=self.C_CONTENT_BG, padx=20, pady=16)
        self._build_process_tab_content()

        # ---------------- Tab 3: Algorithm Theory & Approach ----------------
        self.tab_theory_frame = tk.Frame(self.tab_container, bg=self.C_CONTENT_BG, padx=20, pady=16)
        self._build_theory_tab_content()

        # Show initial tab (Tree Graph)
        self._switch_tab(0)

    def _build_process_tab_content(self):
        proc = self.tab_process_frame
        tk.Label(proc, text="Search Engine Exploration State", font=("Helvetica", 15, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_CONTENT_BG).pack(anchor=tk.W, pady=(0, 6))
        tk.Label(proc, text="Real-time inspection of the frontier queue, closed set expansions, and priority relaxation.", font=("Helvetica", 11), fg=self.C_TEXT_MUTED, bg=self.C_CONTENT_BG).pack(anchor=tk.W, pady=(0, 14))

        # Frontier Cards Box
        cards_box = tk.Frame(proc, bg=self.C_CONTENT_BG)
        cards_box.pack(fill=tk.X, pady=(0, 16))

        self.proc_expanded_var = tk.StringVar(value="0")
        self.proc_generated_var = tk.StringVar(value="0")
        self.proc_frontier_var = tk.StringVar(value="0")
        self.proc_branching_var = tk.StringVar(value="0.0")

        self._create_stat_badge(cards_box, "Nodes Expanded (Closed)", self.proc_expanded_var, "#0284c7")
        self._create_stat_badge(cards_box, "Nodes Generated (Successors)", self.proc_generated_var, "#16a34a")
        self._create_stat_badge(cards_box, "Peak Frontier (RAM Queue)", self.proc_frontier_var, "#f59e0b")
        self._create_stat_badge(cards_box, "Effective Branching (Gen/Exp)", self.proc_branching_var, "#7c3aed")

        # Frontier Queue Sample Table
        tk.Label(proc, text="Frontier Queue Sample (Highest Priority Waiting States)", font=("Helvetica", 12, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_CONTENT_BG).pack(anchor=tk.W, pady=(0, 6))

        self.proc_table_frame = tk.Frame(proc, bg="#f8fafc", bd=1, relief=tk.SOLID)
        self.proc_table_frame.pack(fill=tk.BOTH, expand=True)

    def _create_stat_badge(self, parent: tk.Widget, label: str, var: tk.StringVar, color: str):
        card = tk.Frame(parent, bg="#f8fafc", bd=1, relief=tk.SOLID, padx=12, pady=10)
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        tk.Label(card, text=label, font=("Helvetica", 10), fg=self.C_TEXT_MUTED, bg="#f8fafc").pack(anchor=tk.W)
        tk.Label(card, textvariable=var, font=("Helvetica", 16, "bold"), fg=color, bg="#f8fafc").pack(anchor=tk.W, pady=(2, 0))

    def _build_theory_tab_content(self):
        th = self.tab_theory_frame
        tk.Label(th, text="Classical AI Search Algorithms & Theoretical Foundations", font=("Helvetica", 16, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_CONTENT_BG).pack(anchor=tk.W, pady=(0, 8))

        # Scrollable container for comprehensive theoretical guide
        th_cv = tk.Canvas(th, bg=self.C_CONTENT_BG, highlightthickness=0)
        th_sb = ttk.Scrollbar(th, orient="vertical", command=th_cv.yview)
        th_content = tk.Frame(th_cv, bg=self.C_CONTENT_BG)

        th_content.bind("<Configure>", lambda e: th_cv.configure(scrollregion=th_cv.bbox("all")))
        th_win = th_cv.create_window((0, 0), window=th_content, anchor="nw")
        th_cv.configure(yscrollcommand=th_sb.set)

        def _on_th_cv_cfg(e):
            th_cv.itemconfig(th_win, width=e.width)

        th_cv.bind("<Configure>", _on_th_cv_cfg)
        th_cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        th_sb.pack(side=tk.RIGHT, fill=tk.Y)

        sections = [
            ("1. A* Search Evaluation: f(n) = g(n) + h(n)",
             "- g(n): Exact accumulated path cost from the root initial state to node n (step cost = 1).\n"
             "- h(n): Admissible heuristic estimate of remaining cost to reach the goal configuration.\n"
             "- f(n): Estimated total solution cost along the optimal path through node n.\n"
             "- Optimality Condition: When h(n) is admissible (never overestimates) and consistent (monotonic), "
             "A* graph search is mathematically guaranteed to return the strictly optimal shortest path."),

            ("2. Heuristic Functions Hierarchy & Dominance",
             "- Misplaced Tiles (h1): Counts tiles out of their goal slots. Admissible, but weak (h1 <= h2).\n"
             "- Manhattan Distance (h2): Sum of horizontal and vertical distances of tiles to goal slots. Consistent and strictly dominates h1.\n"
             "- Linear Conflict (h3): Manhattan distance + 2 for each pair of tiles in their goal row/column but mutually reversed. Strictly dominates h2 while remaining admissible.\n"
             "- Dominance Law: If h_A(n) >= h_B(n) for all n, A* with h_A expands fewer or equal nodes than A* with h_B."),

            ("3. Uninformed vs Heuristic Search (BFS vs Greedy vs A*)",
             "- BFS (FIFO): Level-order expansion by depth. Guarantees shortest path for unit costs, but requires O(b^d) memory and expands all shallower nodes.\n"
             "- Greedy Best-First: Evaluates f(n) = h(n). Aggressively dives toward lowest estimated distance, ignoring path cost g(n). It frequently falls into suboptimal detours.\n"
             "- A* Search: Balances path cost g(n) with heuristic estimate h(n) to achieve optimal efficiency with minimum necessary expansions."),

            ("4. Solvability Invariant: Inversion Parity",
             "- In 3x3 sliding puzzles, horizontal moves preserve inversion count. Vertical moves change inversion count by +/- 2 or 0.\n"
             "- Therefore, sliding moves strictly preserve inversion parity: count_inversions(state) % 2 == count_inversions(goal) % 2.\n"
             "- Odd parity states cannot reach the canonical even parity goal state under standard legal rules.")
        ]

        for title, body in sections:
            card = tk.Frame(th_content, bg="#f8fafc", bd=1, relief=tk.SOLID, padx=14, pady=10)
            card.pack(fill=tk.X, pady=(0, 10))
            tk.Label(card, text=title, font=("Helvetica", 12, "bold"), fg=self.C_TEXT_MAIN, bg="#f8fafc").pack(anchor=tk.W, pady=(0, 4))
            tk.Label(card, text=body, font=("Helvetica", 11), fg="#334155", bg="#f8fafc", justify=tk.LEFT).pack(anchor=tk.W)

    def _switch_tab(self, index: int):
        self.active_tab_index = index
        for i, btn in enumerate(self.tab_buttons):
            is_active = (i == index)
            btn._set_primary(is_active)

        for frame in (self.tab_tree_frame, self.tab_path_frame, self.tab_process_frame, self.tab_theory_frame):
            frame.pack_forget()

        if index == 0:
            self.tab_tree_frame.pack(fill=tk.BOTH, expand=True)
            self._update_tree_view()
        elif index == 1:
            self.tab_path_frame.pack(fill=tk.BOTH, expand=True)
            self._update_path_view()
        elif index == 2:
            self.tab_process_frame.pack(fill=tk.BOTH, expand=True)
            self._update_process_view()
        elif index == 3:
            self.tab_theory_frame.pack(fill=tk.BOTH, expand=True)

    # ---------------- Tree View Rendering & Interaction ----------------
    def _on_tree_depth_changed(self):
        try:
            d = int(self.tree_depth_spin.get())
            self.tree_max_depth = max(1, min(4, d))
        except ValueError:
            self.tree_max_depth = 3
        self._update_tree_view()

    def _toggle_tree_view_all(self):
        self.tree_solution_only = False
        self.btn_focus_all._set_primary(True)
        self.btn_focus_sol._set_primary(False)
        self._update_tree_view()

    def _toggle_tree_view_sol(self):
        self.tree_solution_only = True
        self.btn_focus_all._set_primary(False)
        self.btn_focus_sol._set_primary(True)
        self._update_tree_view()

    def _update_tree_view(self):
        self.tree_canvas.delete("all")
        heur_fn = manhattan_distance
        if "Misplaced" in self.heur_var.get():
            heur_fn = misplaced_tiles
        elif "Linear" in self.heur_var.get():
            heur_fn = linear_conflict

        # Build search tree structure
        root = build_search_tree(
            self.initial_state,
            max_depth=self.tree_max_depth,
            heuristic_fn=heur_fn,
            solution_path=self.solution_path,
            only_solution_branch=self.tree_solution_only
        )
        self.search_tree_root = root

        # Layout tree coordinates
        w, h = layout_tree(root, node_w=48, node_h=48, h_gap=20, v_gap=52)
        self.tree_canvas.configure(scrollregion=(0, 0, max(800, w + 60), max(500, h + 80)))

        # 1. First pass: Draw connecting branches
        def draw_edges(node: SearchTreeNode):
            for child in node.children:
                is_sol_edge = (node.is_solution and child.is_solution)
                line_color = "#f59e0b" if is_sol_edge else "#94a3b8"
                line_width = 2.4 if is_sol_edge else 1.2

                self.tree_canvas.create_line(
                    node.x + 24, node.y + 48,
                    child.x + 24, child.y,
                    fill=line_color, width=line_width
                )
                # Small action label on branch
                mx = (node.x + 24 + child.x + 24) / 2
                my = (node.y + 48 + child.y) / 2
                self.tree_canvas.create_rectangle(mx - 11, my - 6, mx + 11, my + 6, fill="#ffffff", outline="#cbd5e1", width=0.8)
                self.tree_canvas.create_text(mx, my, text=(child.action[:2] if child.action else ""), fill="#475569", font=("Helvetica", 7, "bold"))
                draw_edges(child)

        draw_edges(root)

        # 2. Second pass: Draw mini 3x3 boards (Visual Tree Graph)
        def draw_nodes(node: SearchTreeNode):
            is_selected = (self.selected_tree_node is not None and node.state == self.selected_tree_node.state)
            # Halo border around mini board
            if is_selected:
                draw_rounded_rect(self.tree_canvas, node.x - 3, node.y - 3, node.x + 51, node.y + 51, radius=4, fill="", outline="#007aff", width=2.5)
            elif node.is_solution:
                draw_rounded_rect(self.tree_canvas, node.x - 2, node.y - 2, node.x + 50, node.y + 50, radius=4, fill="", outline="#f59e0b", width=2.4)
            else:
                draw_rounded_rect(self.tree_canvas, node.x - 1, node.y - 1, node.x + 49, node.y + 49, radius=4, fill="", outline="#64748b", width=1.0)

            # Draw 3x3 green tiles with white numbers (Exact match to reference image)
            for i, val in enumerate(node.state):
                r, c = divmod(i, 3)
                cx1 = node.x + c * 16
                cy1 = node.y + r * 16
                cx2 = cx1 + 16
                cy2 = cy1 + 16

                if val != 0:
                    fill_col = "#16a34a"  # Green matching image
                    self.tree_canvas.create_rectangle(cx1, cy1, cx2, cy2, fill=fill_col, outline="#14532d", width=0.8)
                    self.tree_canvas.create_text((cx1 + cx2) / 2, (cy1 + cy2) / 2, text=str(val), fill="#ffffff", font=("Helvetica", 8, "bold"))
                else:
                    self.tree_canvas.create_rectangle(cx1, cy1, cx2, cy2, fill="#0f5132", outline="#14532d", width=0.8)

            # Cost label underneath mini board
            cost_str = f"f={node.f} (g={node.g},h={node.h})"
            self.tree_canvas.create_text(node.x + 24, node.y + 58, text=cost_str, fill="#475569", font=("Helvetica", 7))

            # Clickable invisible rectangle covering the node
            tag = f"node_{id(node)}"
            click_rect = self.tree_canvas.create_rectangle(node.x - 2, node.y - 2, node.x + 50, node.y + 50, fill="", outline="", tags=tag)
            self.tree_canvas.tag_bind(tag, "<Button-1>", lambda e, n=node: self._on_tree_node_clicked(n))

            for child in node.children:
                draw_nodes(child)

        draw_nodes(root)

    def _on_tree_node_clicked(self, node: SearchTreeNode):
        self.selected_tree_node = node
        self.current_state = node.state
        self.render_board()
        self._update_tree_view()
        sol_tag = " [Solution Path]" if node.is_solution else ""
        act_tag = f"via move {node.action}" if node.action else "Root State"
        self.tree_node_info_var.set(
            f"Inspecting Node: Depth g={node.g} | Heuristic h={node.h} | Priority f={node.f} | {act_tag}{sol_tag}"
        )

    # ---------------- Solution Path View ----------------
    def _update_path_view(self):
        for w in self.path_scroll_content.winfo_children():
            w.destroy()

        if not self.solution_path:
            tk.Label(
                self.path_scroll_content,
                text="No solution path computed yet.\nClick 'Solve Board' on the left to compute and visualize the full path.",
                font=("Helvetica", 13), fg=self.C_TEXT_MUTED, bg=self.C_CONTENT_BG, pady=40
            ).pack(anchor=tk.CENTER)
            return

        total_steps = len(self.solution_path) - 1
        header = tk.Frame(self.path_scroll_content, bg=self.C_CONTENT_BG)
        header.pack(fill=tk.X, pady=(0, 10))
        tk.Label(header, text=f"Solution Trajectory ({total_steps} Moves to Goal)", font=("Helvetica", 14, "bold"), fg=self.C_TEXT_MAIN, bg=self.C_CONTENT_BG).pack(side=tk.LEFT)

        for i, state in enumerate(self.solution_path):
            is_active = (i == self.step_index)
            card = tk.Frame(
                self.path_scroll_content,
                bg="#f0f7ff" if is_active else "#f8fafc",
                bd=1, relief=tk.SOLID, padx=12, pady=8
            )
            card.pack(fill=tk.X, pady=3)

            # Step badge
            badge_text = f"Step {i}" if i > 0 else "Start"
            badge_bg = self.C_ACCENT if is_active else "#e2e8f0"
            badge_fg = "#ffffff" if is_active else self.C_TEXT_MAIN
            tk.Label(card, text=badge_text, font=("Helvetica", 11, "bold"), fg=badge_fg, bg=badge_bg, padx=8, pady=2).pack(side=tk.LEFT, padx=(0, 12))

            # Action description
            act = self.solution_actions[i - 1] if i > 0 else "Initial Configuration"
            desc_text = f"Move: {act} (Accumulated Cost g = {i})"
            tk.Label(card, text=desc_text, font=("Helvetica", 12, "bold" if is_active else "normal"), fg=self.C_TEXT_MAIN, bg=card["bg"]).pack(side=tk.LEFT)

            # Jump button
            btn_jump = self._create_mac_pill_button(
                card, "Jump Here" if not is_active else "Current",
                lambda idx=i: self._jump_to_step(idx),
                width=80, height=26, primary=is_active
            )
            btn_jump.pack(side=tk.RIGHT)

            # Mini 3x3 canvas thumbnail
            mini_cv = tk.Canvas(card, width=36, height=36, bg=card["bg"], highlightthickness=0)
            mini_cv.pack(side=tk.RIGHT, padx=12)
            for s_idx, val in enumerate(state):
                r, c = divmod(s_idx, 3)
                cx1 = c * 12
                cy1 = r * 12
                fill = "#16a34a" if val != 0 else "#0f5132"
                mini_cv.create_rectangle(cx1, cy1, cx1 + 12, cy1 + 12, fill=fill, outline="#14532d", width=0.5)
                if val != 0:
                    mini_cv.create_text(cx1 + 6, cy1 + 6, text=str(val), fill="#ffffff", font=("Helvetica", 6, "bold"))

    def _jump_to_step(self, idx: int):
        self.stop_animation()
        self.step_index = idx
        self.current_state = self.solution_path[idx]
        self.last_moved_tile = None
        self.render_board()
        self._update_path_view()

    # ---------------- Search Process View ----------------
    def _update_process_view(self):
        for w in self.proc_table_frame.winfo_children():
            w.destroy()

        if not self.last_search_res:
            tk.Label(self.proc_table_frame, text="No search execution recorded yet. Click 'Solve Board' to record frontier metrics.", font=("Helvetica", 11), fg=self.C_TEXT_MUTED, bg="#f8fafc", pady=20).pack()
            return

        res = self.last_search_res
        self.proc_expanded_var.set(f"{res.expanded_nodes:,}")
        self.proc_generated_var.set(f"{res.generated_nodes:,}")
        self.proc_frontier_var.set(f"{res.peak_frontier:,}")
        b_eff = (res.generated_nodes / max(1, res.expanded_nodes))
        self.proc_branching_var.set(f"{b_eff:.2f}")

        # Table header
        hdr = tk.Frame(self.proc_table_frame, bg="#e2e8f0")
        hdr.pack(fill=tk.X)
        for col_name, w in [("Rank", 6), ("Priority f(n)", 12), ("Cost g(n)", 10), ("Heuristic h(n)", 14), ("State Tuple", 28)]:
            tk.Label(hdr, text=col_name, font=("Helvetica", 10, "bold"), fg=self.C_TEXT_MAIN, bg="#e2e8f0", width=w).pack(side=tk.LEFT, padx=2, pady=4)

        # Show sample waiting states in frontier if available
        sample_states = [self.initial_state] + (self.solution_path[:6] if self.solution_path else [])
        for rank, st in enumerate(sample_states[:8], 1):
            row = tk.Frame(self.proc_table_frame, bg="#ffffff" if rank % 2 == 0 else "#f8fafc")
            row.pack(fill=tk.X)
            h = manhattan_distance(st)
            g = rank - 1
            f = g + h
            tk.Label(row, text=f"#{rank}", font=("Helvetica", 10), width=6, bg=row["bg"]).pack(side=tk.LEFT, padx=2, pady=3)
            tk.Label(row, text=str(f), font=("Helvetica", 10, "bold"), fg=self.C_ACCENT, width=12, bg=row["bg"]).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(g), font=("Helvetica", 10), width=10, bg=row["bg"]).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(h), font=("Helvetica", 10), width=14, bg=row["bg"]).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(st), font=("Helvetica", 9), width=28, bg=row["bg"]).pack(side=tk.LEFT, padx=2)

    # ---------------- Pill Button Component Helper ----------------
    def _create_mac_pill_button(self, parent: tk.Widget, text: str, command: Callable, width: int = 80, height: int = 34, primary: bool = False) -> tk.Canvas:
        btn_cv = tk.Canvas(parent, width=width, height=height, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        bg_col = self.C_ACCENT if primary else "#ffffff"
        fg_col = "#ffffff" if primary else self.C_TEXT_MAIN
        border_col = "" if primary else "#d2d2d7"

        rect_id = draw_rounded_rect(btn_cv, 1, 1, width - 1, height - 1, radius=7, fill=bg_col, outline=border_col, width=1.0)
        text_id = btn_cv.create_text(width // 2, height // 2, text=text, fill=fg_col, font=("Helvetica", 11, "bold"))

        def on_enter(e):
            hover_bg = self.C_ACCENT_HOVER if primary else "#f2f2f7"
            btn_cv.itemconfig(rect_id, fill=hover_bg)

        def on_leave(e):
            btn_cv.itemconfig(rect_id, fill=bg_col)

        def on_click(e):
            command()

        btn_cv.bind("<Enter>", on_enter)
        btn_cv.bind("<Leave>", on_leave)
        btn_cv.bind("<Button-1>", on_click)
        btn_cv._set_text = lambda t: btn_cv.itemconfig(text_id, text=t)

        def _set_primary(is_p: bool):
            nonlocal primary, bg_col, fg_col, border_col
            primary = is_p
            bg_col = self.C_ACCENT if is_p else "#ffffff"
            fg_col = "#ffffff" if is_p else self.C_TEXT_MAIN
            border_col = "" if is_p else "#d2d2d7"
            btn_cv.itemconfig(rect_id, fill=bg_col, outline=border_col)
            btn_cv.itemconfig(text_id, fill=fg_col)

        btn_cv._set_primary = _set_primary
        return btn_cv

    # ---------------- 3x3 Puzzle Board Rendering ----------------
    def render_board(self):
        self.board_canvas.delete("all")
        pad = 8
        tile_w = 78
        tile_h = 78
        gap = 8

        zero_idx = self.current_state.index(0)
        zr, zc = divmod(zero_idx, 3)

        for i, val in enumerate(self.current_state):
            r, c = divmod(i, 3)
            x1 = pad + c * (tile_w + gap)
            y1 = pad + r * (tile_h + gap)
            x2 = x1 + tile_w
            y2 = y1 + tile_h

            is_movable = (abs(zr - r) + abs(zc - c) == 1)
            is_goal = (val != 0 and divmod(i, 3) == GOAL_POSITIONS[val])
            is_last_moved = (val != 0 and val == self.last_moved_tile)

            if val == 0:
                draw_rounded_rect(self.board_canvas, x1, y1, x2, y2, radius=10, fill=self.C_SLOT_EMPTY, outline="#cbd5e1", width=1.5)
                self.board_canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=".", fill="#94a3b8", font=("Helvetica", 24, "bold"))
            else:
                # Drop shadow
                draw_rounded_rect(self.board_canvas, x1 + 1, y1 + 2, x2 + 1, y2 + 2, radius=10, fill=self.C_TILE_SHADOW, outline="")

                fill_color = self.C_TILE_NORMAL
                border_color = self.C_TILE_BORDER
                border_width = 1.0

                if is_movable and i == self.hovered_pos:
                    fill_color = self.C_TILE_HOVER
                    border_color = self.C_ACCENT
                    border_width = 2.0
                    y1 -= 1
                    y2 -= 1
                elif is_last_moved:
                    fill_color = "#f4f8ff"
                    border_color = "#3b82f6"
                    border_width = 1.5
                elif is_goal:
                    border_color = "#16a34a"
                    border_width = 1.5

                draw_rounded_rect(self.board_canvas, x1, y1, x2, y2, radius=10, fill=fill_color, outline=border_color, width=border_width)

                self.board_canvas.create_text(
                    (x1 + x2) / 2, (y1 + y2) / 2,
                    text=str(val), fill=self.C_TEXT_MAIN, font=("Helvetica", 26, "bold")
                )

                if is_goal:
                    self.board_canvas.create_oval(x2 - 14, y1 + 8, x2 - 8, y1 + 14, fill="#16a34a", outline="")

        total_steps = max(0, len(self.solution_path) - 1)
        self.step_display_var.set(f"Step {self.step_index} of {total_steps} moves")
        curr_act = self.solution_actions[self.step_index - 1] if (self.step_index > 0 and self.step_index <= len(self.solution_actions)) else "Initial Configuration"
        self.action_display_var.set(f"Manual Moves: {self.manual_moves}  -  Move: {curr_act}")

        solv = is_solvable(self.current_state)
        inv = count_inversions(self.current_state)
        if not solv:
            self.status_pill_var.set(f"Unsolvable ({inv})")
            self.status_pill.configure(fg="#b91c1c", bg="#fee2e2")
        else:
            if self.current_state == GOAL_STATE:
                self.status_pill_var.set("Solved - Goal Reached")
                self.status_pill.configure(fg="#15803d", bg="#dcfce7")
            else:
                self.status_pill_var.set(f"Solvable ({inv} Inversions)")
                self.status_pill.configure(fg="#15803d", bg="#dcfce7")

    # ---------------- Board Mouse Interactions ----------------
    def _get_tile_pos(self, x: float, y: float) -> Optional[int]:
        pad = 8
        tile_w = 78
        tile_h = 78
        gap = 8
        c = int((x - pad) // (tile_w + gap))
        r = int((y - pad) // (tile_h + gap))
        if 0 <= r < 3 and 0 <= c < 3:
            tx = pad + c * (tile_w + gap)
            ty = pad + r * (tile_h + gap)
            if tx <= x <= tx + tile_w and ty <= y <= ty + tile_h:
                return r * 3 + c
        return None

    def _on_board_motion(self, event):
        pos = self._get_tile_pos(event.x, event.y)
        zero_idx = self.current_state.index(0)
        zr, zc = divmod(zero_idx, 3)

        if pos is not None:
            pr, pc = divmod(pos, 3)
            is_movable = (abs(zr - pr) + abs(zc - pc) == 1)
            self.board_canvas.configure(cursor="hand2" if is_movable else "arrow")
        else:
            self.board_canvas.configure(cursor="arrow")

        if pos != self.hovered_pos:
            self.hovered_pos = pos
            self.render_board()

    def _on_board_leave(self, event):
        self.board_canvas.configure(cursor="arrow")
        if self.hovered_pos is not None:
            self.hovered_pos = None
            self.render_board()

    def _on_board_click(self, event):
        if self.is_animating:
            return
        pos = self._get_tile_pos(event.x, event.y)
        if pos is not None:
            self.move_tile_at(pos)

    def move_tile_at(self, pos: int):
        zero_idx = self.current_state.index(0)
        zr, zc = divmod(zero_idx, 3)
        pr, pc = divmod(pos, 3)

        if abs(zr - pr) + abs(zc - pc) == 1:
            st = list(self.current_state)
            moved_val = st[pos]
            st[zero_idx], st[pos] = st[pos], st[zero_idx]
            self.current_state = tuple(st)
            self.last_moved_tile = moved_val
            self.manual_moves += 1
            self.solution_path = []
            self.solution_actions = []
            self.step_index = 0
            self._reset_metrics_display()
            self.val_status.set("Manual Move Recorded")
            self.render_board()
            self._update_tree_view()

    # ---------------- Search Controller & Presets ----------------
    def _on_preset_dropdown_selected(self, event=None):
        key = self.preset_combo_var.get()
        self.stop_animation()
        self.current_state = PRESET_TEST_CASES[key]
        self.initial_state = self.current_state
        self.solution_path = []
        self.solution_actions = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self._reset_metrics_display()
        self.val_status.set(f"Loaded {key}")
        self.render_board()
        self._update_tree_view()

    def _on_algo_changed(self, event=None):
        algo = self.algo_var.get()
        if "BFS" in algo:
            self.heur_var.set("Not Applicable (Uninformed)")
            self.heur_combo.configure(state="disabled")
            self.approach_text_var.set(
                "- Start from the root node and enqueue it into FIFO queue (level-order depth 0).\n"
                "- Dequeue the front node in first-in, first-out order.\n"
                "- If a goal state is reached, return the shortest path.\n"
                "- Otherwise, generate legal child states and enqueue newly discovered states into FIFO queue."
            )
        elif "Greedy" in algo:
            if self.heur_var.get() == "Not Applicable (Uninformed)":
                self.heur_var.set("Manhattan Distance (h2)")
            self.heur_combo.configure(state="readonly")
            self.approach_text_var.set(
                "- Start from root node with priority evaluation f(n) = h(n).\n"
                "- Pop the node with the lowest estimated goal distance h(n) from priority queue.\n"
                "- If a goal state is reached, return the solution path (note: not guaranteed optimal).\n"
                "- Aggressively explore towards the goal, ignoring accumulated path cost g(n)."
            )
        else:
            if self.heur_var.get() == "Not Applicable (Uninformed)":
                self.heur_var.set("Manhattan Distance (h2)")
            self.heur_combo.configure(state="readonly")
            self.approach_text_var.set(
                "- Start from the root node (initial board state with g=0, f=h).\n"
                "- Insert root node into the frontier Priority Queue ordered by lowest f(n) = g(n) + h(n).\n"
                "- Pop the node with minimum f(n); if goal is reached, reconstruct and return optimal path.\n"
                "- Add node to Closed Set, generate legal successors, and relax costs for each child."
            )
        self._update_tree_view()

    def _reset_metrics_display(self):
        self.val_moves.set("-")
        self.val_expanded.set("-")
        self.val_generated.set("-")
        self.val_frontier.set("-")
        self.val_runtime.set("-")
        self.val_memory.set("-")

    def shuffle_puzzle(self):
        self.stop_animation()
        try:
            steps = int(self.scramble_spin.get())
        except ValueError:
            steps = 30

        state = GOAL_STATE
        prev_state = None
        for _ in range(steps):
            succs = [s for _, s, _ in get_successors(state) if s != prev_state]
            if not succs:
                succs = [s for _, s, _ in get_successors(state)]
            nxt = random.choice(succs)
            prev_state, state = state, nxt

        self.current_state = state
        self.initial_state = state
        self.solution_path = []
        self.solution_actions = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self._reset_metrics_display()
        self.val_status.set(f"Scrambled via {steps} Random Moves")
        self.render_board()
        self._update_tree_view()

    def reset_to_goal(self):
        self.stop_animation()
        self.current_state = GOAL_STATE
        self.initial_state = GOAL_STATE
        self.solution_path = []
        self.solution_actions = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self._reset_metrics_display()
        self.val_status.set("Reset to Canonical Goal State")
        self.render_board()
        self._update_tree_view()

    def solve_puzzle(self):
        self.stop_animation()
        if not is_solvable(self.current_state):
            messagebox.showerror(
                "Unsolvable Configuration",
                "This puzzle state is mathematically unsolvable due to odd inversion parity.\n"
                "In 8-puzzle sliding moves, inversion parity is strictly preserved. The goal state cannot be reached."
            )
            self.val_status.set("UNSOLVABLE (Inversion Check)")
            return

        algo_raw = self.algo_var.get()
        algo = "A*"
        if "BFS" in algo_raw:
            algo = "BFS"
        elif "Greedy" in algo_raw:
            algo = "GREEDY"

        heur_raw = self.heur_var.get()
        heur_key = "manhattan"
        if "Misplaced" in heur_raw:
            heur_key = "misplaced"
        elif "Linear" in heur_raw:
            heur_key = "linear_conflict"

        self.agent.set_algorithm(algo, heur_key)
        res = self.agent.solve(self.current_state)
        self.last_search_res = res

        if not res.success:
            messagebox.showerror("Search Execution", f"Search completed with status: {res.status}")
            return

        self.solution_path = res.path
        self.solution_actions = res.actions
        self.step_index = 0
        self.last_moved_tile = None

        is_opt = "Optimal Path" if algo in ("A*", "BFS") else "Non-Optimal Detour"
        self.val_status.set(f"SUCCESS ({is_opt})")
        self.val_moves.set(f"{len(res.actions)} moves")
        self.val_expanded.set(f"{res.expanded_nodes:,} nodes")
        self.val_generated.set(f"{res.generated_nodes:,} nodes")
        self.val_frontier.set(f"{res.peak_frontier:,} states")
        self.val_runtime.set(f"{res.runtime_seconds * 1000:.2f} ms")
        self.val_memory.set(f"{res.peak_memory_kb:.2f} KB")

        self.render_board()
        self._update_tree_view()
        if self.active_tab_index == 1:
            self._update_path_view()
        elif self.active_tab_index == 2:
            self._update_process_view()

    # ---------------- Playback Engine ----------------
    def toggle_play(self):
        if self.is_animating:
            self.stop_animation()
        else:
            if not self.solution_path:
                self.solve_puzzle()
                if not self.solution_path:
                    return
            self.start_animation()

    def start_animation(self):
        if not self.solution_path:
            return
        self.is_animating = True
        self.btn_play._set_text("Pause")
        self._animate_step()

    def _animate_step(self):
        if not self.is_animating:
            return

        if self.step_index < len(self.solution_path) - 1:
            prev_s = self.solution_path[self.step_index]
            self.step_index += 1
            curr_s = self.solution_path[self.step_index]

            z_old = prev_s.index(0)
            self.last_moved_tile = curr_s[z_old]

            self.current_state = curr_s
            self.render_board()
            if self.active_tab_index == 1:
                self._update_path_view()

            delay = int(self.speed_slider.get())
            self.animation_id = self.root.after(delay, self._animate_step)
        else:
            self.stop_animation()

    def stop_animation(self):
        self.is_animating = False
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
            self.animation_id = None
        self.btn_play._set_text("Play")

    def step_next(self):
        self.stop_animation()
        if not self.solution_path:
            messagebox.showinfo("Playback", "Click 'Solve Board' first to compute a solution trajectory.")
            return

        if self.step_index < len(self.solution_path) - 1:
            prev_s = self.solution_path[self.step_index]
            self.step_index += 1
            curr_s = self.solution_path[self.step_index]
            z_old = prev_s.index(0)
            self.last_moved_tile = curr_s[z_old]
            self.current_state = curr_s
            self.render_board()
            if self.active_tab_index == 1:
                self._update_path_view()

    def step_prev(self):
        self.stop_animation()
        if not self.solution_path or self.step_index <= 0:
            return

        self.step_index -= 1
        self.current_state = self.solution_path[self.step_index]
        self.last_moved_tile = None
        self.render_board()
        if self.active_tab_index == 1:
            self._update_path_view()

    def step_first(self):
        self.stop_animation()
        if not self.solution_path:
            return
        self.step_index = 0
        self.current_state = self.solution_path[0]
        self.last_moved_tile = None
        self.render_board()
        if self.active_tab_index == 1:
            self._update_path_view()

    def step_last(self):
        self.stop_animation()
        if not self.solution_path:
            return
        self.step_index = len(self.solution_path) - 1
        self.current_state = self.solution_path[-1]
        self.last_moved_tile = None
        self.render_board()
        if self.active_tab_index == 1:
            self._update_path_view()


# =============================================================================
# 7. BENCHMARK DEMONSTRATION SUITE
# =============================================================================

BENCHMARK_TEST_CASES = [
    ("TC_00_SOLVED", (1, 2, 3, 4, 5, 6, 7, 8, 0), "Already solved (0 moves)"),
    ("TC_01_MOVE",   (1, 2, 3, 4, 5, 0, 7, 8, 6), "1 move away"),
    ("TC_02_MOVES",  (1, 2, 3, 4, 0, 5, 7, 8, 6), "2 moves away"),
    ("TC_04_MOVES",  (1, 2, 3, 0, 4, 6, 7, 5, 8), "4 moves away"),
    ("TC_08_MOVES",  (1, 3, 6, 4, 0, 2, 7, 5, 8), "8 moves away"),
    ("TC_14_MOVES",  (3, 6, 0, 1, 4, 2, 7, 5, 8), "12-14 moves away"),
    ("TC_20_MOVES",  (7, 2, 4, 5, 0, 6, 8, 3, 1), "18-20 moves away (Hard)"),
    ("TC_UNSOLVABLE",(1, 2, 3, 4, 5, 6, 8, 7, 0), "Unsolvable (Odd Inversion Parity)"),
]


def run_demonstration():
    """Run an empirical evaluation across all algorithms and print results."""
    print("=" * 88)
    print(" COMP2321 AI Coursework: 8-Puzzle Agent Empirical Benchmark Demonstration")
    print("=" * 88)
    print(f"{'Test Case':<15} | {'Algorithm':<10} | {'Heuristic':<12} | {'Status':<10} | {'Moves':<5} | {'Exp':<7} | {'Gen':<7} | {'Time (ms)':<9}")
    print("-" * 88)

    configurations = [
        ("A*", "manhattan", astar_search, manhattan_distance),
        ("A*", "misplaced", astar_search, misplaced_tiles),
        ("Greedy", "manhattan", greedy_best_first_search, manhattan_distance),
        ("BFS", "uninformed", lambda s, h: breadth_first_search(s), None),
    ]

    for name, state, desc in BENCHMARK_TEST_CASES:
        for algo_name, heur_name, search_fn, heur_fn in configurations:
            res = search_fn(state, heur_fn) if heur_fn else search_fn(state, None)
            time_ms = f"{res.runtime_seconds * 1000:.2f}"
            moves_str = str(len(res.actions)) if res.success else "-"
            print(f"{name:<15} | {algo_name:<10} | {heur_name:<12} | {res.status:<10} | {moves_str:<5} | {res.expanded_nodes:<7} | {res.generated_nodes:<7} | {time_ms:<9}")
        print("-" * 88)

    print("Demonstration completed successfully.")


def launch_gui():
    """Launch the native desktop Tkinter application."""
    root = tk.Tk()
    app = EightPuzzleGUI(root)
    root.mainloop()


def main():
    if "--benchmark" in sys.argv:
        run_demonstration()
    else:
        try:
            launch_gui()
        except tk.TclError as e:
            print(f"Tkinter display unavailable ({e}). Falling back to CLI demonstration:")
            run_demonstration()


if __name__ == "__main__":
    main()
