"""
COMP2321 Artificial Intelligence - Coursework 1
8-Puzzle Problem Solver and Interactive Visualizer

This module implements:
1. The 8-puzzle domain model and legal moves.
2. Solvability check based on inversion count parity.
3. Heuristic functions (Misplaced Tiles, Manhattan Distance, Linear Conflict).
4. Classical search algorithms (BFS, Greedy Best-First Search, A* Search).
5. An interactive Tkinter desktop GUI for step-by-step playback and tree visualization.
6. A benchmark demonstration for evaluating search performance.
"""

import sys
import time
import random
from collections import deque
from heapq import heappush, heappop
import tkinter as tk
from tkinter import ttk, messagebox

# Optional standard library module for memory measurement
try:
    import tracemalloc
    HAS_TRACEMALLOC = True
except ImportError:
    HAS_TRACEMALLOC = False

# Optional environment hooks for coursework compatibility
try:
    import chessmaker  # type: ignore
except ImportError:
    chessmaker = None

try:
    import board_utils  # type: ignore
except ImportError:
    board_utils = None


# =============================================================================
# 1. Puzzle Representation and Rules
# =============================================================================

# Standard 8-puzzle goal state (0 represents the blank space)
GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

ACTION_UP = "UP"
ACTION_DOWN = "DOWN"
ACTION_LEFT = "LEFT"
ACTION_RIGHT = "RIGHT"
ALL_ACTIONS = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT)

# Row and column movement deltas for the blank space
ACTION_DELTAS = {
    ACTION_UP: (-1, 0),
    ACTION_DOWN: (1, 0),
    ACTION_LEFT: (0, -1),
    ACTION_RIGHT: (0, 1),
}


def is_valid_state(state):
    """Check if state is a valid 9-element permutation of numbers 0 to 8."""
    if not isinstance(state, (tuple, list)):
        return False
    if len(state) != 9:
        return False
    return sorted(state) == list(range(9))


def count_inversions(state):
    """Count the number of inversions in the state, ignoring the blank tile (0)."""
    tiles = [tile for tile in state if tile != 0]
    inversions = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                inversions += 1
    return inversions


def is_solvable(state, goal=GOAL_STATE):
    """
    Check if a state can reach the goal.
    In a 3x3 sliding puzzle, each legal move preserves the inversion parity.
    Because the goal has 0 inversions (even), a state is solvable if and only if
    its inversion count is also even.
    """
    return (count_inversions(state) % 2) == (count_inversions(goal) % 2)


def get_successors(state):
    """
    Generate all legal next states from the current state.
    Returns a list of tuples: (action, next_state, step_cost).
    Every move has a step cost of 1.
    """
    zero_idx = state.index(0)
    zero_row = zero_idx // 3
    zero_col = zero_idx % 3
    successors = []

    for action, (d_row, d_col) in ACTION_DELTAS.items():
        new_row = zero_row + d_row
        new_col = zero_col + d_col

        # Check if the new blank position is within the 3x3 board
        if 0 <= new_row < 3 and 0 <= new_col < 3:
            swap_idx = new_row * 3 + new_col
            state_list = list(state)
            # Swap blank with adjacent tile
            state_list[zero_idx], state_list[swap_idx] = state_list[swap_idx], state_list[zero_idx]
            next_state = tuple(state_list)
            successors.append((action, next_state, 1))

    return successors


# =============================================================================
# 2. Heuristic Functions
# =============================================================================

# Precompute goal positions: {tile: (row, col)}
GOAL_POSITIONS = {tile: (idx // 3, idx % 3) for idx, tile in enumerate(GOAL_STATE)}


def misplaced_tiles(state, goal=GOAL_STATE):
    """Heuristic h1: Count tiles that are not in their goal position (ignoring 0)."""
    count = 0
    for i in range(9):
        tile = state[i]
        if tile != 0 and tile != goal[i]:
            count += 1
    return count


def manhattan_distance(state, goal=GOAL_STATE):
    """
    Heuristic h2: Sum of horizontal and vertical distances of tiles to goal slots.
    Admissible and consistent for unit-cost moves.
    """
    total_dist = 0
    for i in range(9):
        tile = state[i]
        if tile != 0:
            current_row = i // 3
            current_col = i % 3
            goal_row, goal_col = GOAL_POSITIONS[tile]
            total_dist += abs(current_row - goal_row) + abs(current_col - goal_col)
    return total_dist


def linear_conflict(state, goal=GOAL_STATE):
    """
    Heuristic h3: Manhattan distance plus 2 for each linear conflict.
    A conflict occurs when two tiles are in their goal row or column,
    but in reversed order.
    """
    md = manhattan_distance(state, goal)
    conflicts = 0

    # Check conflicts in each row
    for r in range(3):
        row_tiles = [state[r * 3 + c] for c in range(3) if state[r * 3 + c] != 0]
        for i in range(len(row_tiles)):
            for j in range(i + 1, len(row_tiles)):
                tile_a = row_tiles[i]
                tile_b = row_tiles[j]
                gr_a, gc_a = GOAL_POSITIONS[tile_a]
                gr_b, gc_b = GOAL_POSITIONS[tile_b]
                if gr_a == r and gr_b == r and gc_a > gc_b:
                    conflicts += 1

    # Check conflicts in each column
    for c in range(3):
        col_tiles = [state[r * 3 + c] for r in range(3) if state[r * 3 + c] != 0]
        for i in range(len(col_tiles)):
            for j in range(i + 1, len(col_tiles)):
                tile_a = col_tiles[i]
                tile_b = col_tiles[j]
                gr_a, gc_a = GOAL_POSITIONS[tile_a]
                gr_b, gc_b = GOAL_POSITIONS[tile_b]
                if gr_a == c and gr_b == c and gr_a > gr_b:
                    conflicts += 1

    return md + (2 * conflicts)


# =============================================================================
# 3. Search Result Container
# =============================================================================

class SearchResult:
    """Stores the metrics and results of a search execution."""
    def __init__(
        self,
        success,
        status,
        path,
        actions,
        cost,
        expanded_nodes,
        generated_nodes,
        peak_frontier,
        runtime_seconds,
        peak_memory_kb,
        algorithm_name,
        heuristic_name,
    ):
        self.success = success
        self.status = status
        self.path = path if path is not None else []
        self.actions = actions if actions is not None else []
        self.cost = cost
        self.expanded_nodes = expanded_nodes
        self.generated_nodes = generated_nodes
        self.peak_frontier = peak_frontier
        self.runtime_seconds = runtime_seconds
        self.peak_memory_kb = peak_memory_kb
        self.algorithm_name = algorithm_name
        self.heuristic_name = heuristic_name

    def summary(self):
        """Return a dictionary summary of the search result."""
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

    def __repr__(self):
        return (
            f"SearchResult(status={self.status}, cost={self.cost}, moves={len(self.actions)}, "
            f"expanded={self.expanded_nodes}, generated={self.generated_nodes}, "
            f"runtime={self.runtime_seconds*1000:.2f}ms)"
        )


def _reconstruct_solution(parent_map, goal_state):
    """Trace back from goal to start using parent pointers."""
    path = []
    actions = []
    current = goal_state

    while current is not None:
        path.append(current)
        parent_info = parent_map.get(current)
        if parent_info is not None:
            parent_state, action = parent_info
            actions.append(action)
            current = parent_state
        else:
            current = None

    # Reverse because we traced backwards from goal to start
    path.reverse()
    actions.reverse()
    return path, actions


# =============================================================================
# 4. Search Algorithms
# =============================================================================

def breadth_first_search(start_state, goal_state=GOAL_STATE):
    """
    Breadth-First Search (BFS).
    Explores the state space level by level using a FIFO queue.
    Guarantees an optimal solution for unit-cost actions.
    """
    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "BFS", "None")

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "BFS", "None")

    if HAS_TRACEMALLOC:
        tracemalloc.start()
    t_start = time.perf_counter()

    # If the start state is already the goal
    if start_state == goal_state:
        elapsed = time.perf_counter() - t_start
        peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
        if HAS_TRACEMALLOC:
            tracemalloc.stop()
        return SearchResult(True, "SUCCESS", [start_state], [], 0, 0, 1, 1, elapsed, peak_mem, "BFS", "None")

    frontier = deque([start_state])
    parent_map = {start_state: None}

    expanded_nodes = 0
    generated_nodes = 1
    peak_frontier = 1

    while len(frontier) > 0:
        if len(frontier) > peak_frontier:
            peak_frontier = len(frontier)

        current_state = frontier.popleft()
        expanded_nodes += 1

        for action, next_state, _ in get_successors(current_state):
            if next_state not in parent_map:
                parent_map[next_state] = (current_state, action)
                generated_nodes += 1

                # Early goal test when generating nodes in BFS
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


def greedy_best_first_search(start_state, heuristic=manhattan_distance, goal_state=GOAL_STATE):
    """
    Greedy Best-First Search.
    Selects the node with the lowest heuristic value: f(n) = h(n).
    Fast, but not guaranteed to find the shortest path.
    """
    h_name = heuristic.__name__ if hasattr(heuristic, "__name__") else "custom"

    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "Greedy", h_name)

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "Greedy", h_name)

    if HAS_TRACEMALLOC:
        tracemalloc.start()
    t_start = time.perf_counter()

    entry_count = 0
    h_start = heuristic(start_state, goal_state)
    # Frontier stores (priority, tie_breaker, state)
    frontier = [(h_start, entry_count, start_state)]
    parent_map = {start_state: None}
    visited = set()

    expanded_nodes = 0
    generated_nodes = 1
    peak_frontier = 1

    while len(frontier) > 0:
        if len(frontier) > peak_frontier:
            peak_frontier = len(frontier)

        _, _, current_state = heappop(frontier)

        if current_state in visited:
            continue
        visited.add(current_state)
        expanded_nodes += 1

        if current_state == goal_state:
            path, actions = _reconstruct_solution(parent_map, current_state)
            elapsed = time.perf_counter() - t_start
            peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
            if HAS_TRACEMALLOC:
                tracemalloc.stop()
            return SearchResult(
                True, "SUCCESS", path, actions, len(actions),
                expanded_nodes, generated_nodes, peak_frontier,
                elapsed, peak_mem, "Greedy", h_name
            )

        for action, next_state, _ in get_successors(current_state):
            if next_state not in visited and next_state not in parent_map:
                parent_map[next_state] = (current_state, action)
                generated_nodes += 1
                h_val = heuristic(next_state, goal_state)
                entry_count += 1
                heappush(frontier, (h_val, entry_count, next_state))

    elapsed = time.perf_counter() - t_start
    peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
    if HAS_TRACEMALLOC:
        tracemalloc.stop()
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "Greedy", h_name)


def astar_search(start_state, heuristic=manhattan_distance, goal_state=GOAL_STATE):
    """
    A* Search.
    Evaluation function: f(n) = g(n) + h(n).
    Guaranteed to return the optimal path when h(n) is admissible and consistent.
    """
    h_name = heuristic.__name__ if hasattr(heuristic, "__name__") else "custom"

    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "A*", h_name)

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "A*", h_name)

    if HAS_TRACEMALLOC:
        tracemalloc.start()
    t_start = time.perf_counter()

    entry_count = 0
    h_start = heuristic(start_state, goal_state)
    # Frontier stores (f, h, tie_breaker, state)
    frontier = [(h_start, h_start, entry_count, start_state)]

    g_scores = {start_state: 0}
    parent_map = {start_state: None}
    closed_set = set()

    expanded_nodes = 0
    generated_nodes = 1
    peak_frontier = 1

    while len(frontier) > 0:
        if len(frontier) > peak_frontier:
            peak_frontier = len(frontier)

        f_val, h_val, _, current_state = heappop(frontier)

        if current_state in closed_set:
            continue
        closed_set.add(current_state)
        expanded_nodes += 1

        if current_state == goal_state:
            path, actions = _reconstruct_solution(parent_map, current_state)
            elapsed = time.perf_counter() - t_start
            peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
            if HAS_TRACEMALLOC:
                tracemalloc.stop()
            return SearchResult(
                True, "SUCCESS", path, actions, len(actions),
                expanded_nodes, generated_nodes, peak_frontier,
                elapsed, peak_mem, "A*", h_name
            )

        current_g = g_scores[current_state]

        for action, next_state, cost in get_successors(current_state):
            tentative_g = current_g + cost

            # If we found a cheaper path to next_state
            if next_state not in g_scores or tentative_g < g_scores[next_state]:
                g_scores[next_state] = tentative_g
                parent_map[next_state] = (current_state, action)
                generated_nodes += 1

                # Reopen node if previously closed and a shorter path is found
                if next_state in closed_set:
                    closed_set.remove(next_state)

                next_h = heuristic(next_state, goal_state)
                next_f = tentative_g + next_h
                entry_count += 1
                heappush(frontier, (next_f, next_h, entry_count, next_state))

    elapsed = time.perf_counter() - t_start
    peak_mem = (tracemalloc.get_traced_memory()[1] / 1024) if HAS_TRACEMALLOC else 0.0
    if HAS_TRACEMALLOC:
        tracemalloc.stop()
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "A*", h_name)


# =============================================================================
# 5. Agent Class & Helper Functions
# =============================================================================

class EightPuzzleAgent:
    """Problem-solving agent interface for the 8-puzzle."""
    def __init__(self, algorithm="A*", heuristic="manhattan"):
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

    def set_algorithm(self, algorithm, heuristic=None):
        self.algorithm = algorithm.upper()
        if heuristic:
            self.heuristic_name = heuristic.lower()
            self._select_heuristic()

    def solve(self, start_state, goal_state=GOAL_STATE):
        if self.algorithm == "A*":
            return astar_search(start_state, self.heuristic_func, goal_state)
        elif self.algorithm == "BFS":
            return breadth_first_search(start_state, goal_state)
        elif self.algorithm in ("GREEDY", "GBFS"):
            return greedy_best_first_search(start_state, self.heuristic_func, goal_state)
        else:
            return astar_search(start_state, self.heuristic_func, goal_state)

    def get_action(self, state):
        """Return the next recommended action for the state, or None if already solved."""
        if state == GOAL_STATE:
            return None
        res = self.solve(state)
        if res.success and len(res.actions) > 0:
            return res.actions[0]
        return None

    def get_plan(self, state):
        """Return the full sequence of actions to reach the goal."""
        res = self.solve(state)
        return res.actions if res.success else []


Agent = EightPuzzleAgent


def agent(state, **kwargs):
    """Coursework helper function returning the first action."""
    algo = kwargs.get("algorithm", "A*")
    heur = kwargs.get("heuristic", "manhattan")
    bot = EightPuzzleAgent(algorithm=algo, heuristic=heur)
    return bot.get_action(state)


def solve(state, algorithm="A*", heuristic="manhattan"):
    """Coursework helper function returning the SearchResult."""
    bot = EightPuzzleAgent(algorithm=algorithm, heuristic=heuristic)
    return bot.solve(state)


# =============================================================================
# 6. Search Tree Data Structure & Layout
# =============================================================================

class SearchTreeNode:
    """Represents a node in the visualized search tree."""
    def __init__(self, state, parent_state=None, action=None, depth=0, g=0, h=0, f=0):
        self.state = state
        self.parent_state = parent_state
        self.action = action
        self.depth = depth
        self.g = g
        self.h = h
        self.f = f
        self.children = []
        self.is_solution = False
        self.x = 0.0
        self.y = 0.0


def build_search_tree(start_state, max_depth=3, heuristic_fn=manhattan_distance, solution_path=None, only_solution_branch=False):
    """
    Build a small search tree up to max_depth for visual inspection.
    Marks nodes that belong to the solution path.
    """
    sol_set = set(solution_path) if solution_path else set()
    h0 = heuristic_fn(start_state)
    root = SearchTreeNode(start_state, parent_state=None, action=None, depth=0, g=0, h=h0, f=h0)
    root.is_solution = (start_state in sol_set)

    queue = deque([root])

    while len(queue) > 0:
        node = queue.popleft()
        if node.depth >= max_depth:
            continue

        for action, next_state, _ in get_successors(node.state):
            # Avoid immediately bouncing back to parent
            if next_state == node.parent_state:
                continue

            if only_solution_branch and solution_path:
                if node.state not in sol_set and next_state not in sol_set:
                    continue

            h_val = heuristic_fn(next_state)
            g_val = node.g + 1
            f_val = g_val + h_val

            child = SearchTreeNode(
                next_state,
                parent_state=node.state,
                action=action,
                depth=node.depth + 1,
                g=g_val,
                h=h_val,
                f=f_val
            )
            child.is_solution = (next_state in sol_set)
            node.children.append(child)
            queue.append(child)

    return root


def layout_tree(root, node_w=48, node_h=48, h_gap=20, v_gap=52):
    """Compute (x, y) coordinates for each node in the tree."""
    leaf_x = [24.0]

    def set_coords(node):
        node.y = 30.0 + node.depth * (node_h + v_gap)
        if len(node.children) == 0:
            node.x = leaf_x[0]
            leaf_x[0] += node_w + h_gap
        else:
            for child in node.children:
                set_coords(child)
            mid_x = (node.children[0].x + node.children[-1].x) / 2.0
            if mid_x < leaf_x[0] - (node_w + h_gap) * len(node.children) / 2.0:
                mid_x = max(mid_x, leaf_x[0])
            node.x = mid_x

    set_coords(root)

    # Calculate overall bounding box
    max_x = [root.x + node_w + 40]
    max_y = [root.y + node_h + 40]

    def find_bounds(node):
        max_x[0] = max(max_x[0], node.x + node_w + 40)
        max_y[0] = max(max_y[0], node.y + node_h + 40)
        for child in node.children:
            find_bounds(child)

    find_bounds(root)
    return max_x[0], max_y[0]


# =============================================================================
# 7. Preset Test Cases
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


# =============================================================================
# 8. Interactive Tkinter Desktop Application
# =============================================================================

class ModernCanvasSlider(tk.Canvas):
    """
    Smooth, custom-drawn slider widget providing pixel-perfect mouse tracking,
    linear speed progression, and clean Apple-style aesthetic.
    """
    def __init__(self, parent, height=28, min_speed=0.4, max_speed=4.0, default_delay=280, command=None, bg=None):
        super().__init__(parent, height=height, bg=bg or parent["bg"], highlightthickness=0, cursor="hand2")
        self.x_min = 10
        self.x_max = 160
        self.track_len = max(10, self.x_max - self.x_min)
        self.y_mid = height // 2
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.command = command
        self.current_delay = default_delay

        # Trough & Thumb elements
        self.bg_track = self.create_line(self.x_min, self.y_mid, self.x_max, self.y_mid, fill="#e2e8f0", width=6, capstyle=tk.ROUND)
        self.active_track = self.create_line(self.x_min, self.y_mid, self.x_min, self.y_mid, fill="#007aff", width=6, capstyle=tk.ROUND)
        self.thumb = self.create_oval(0, 0, 0, 0, fill="#ffffff", outline="#007aff", width=2.5)

        self.bind("<Configure>", self._on_configure)
        self.bind("<Button-1>", self._on_mouse)
        self.bind("<B1-Motion>", self._on_mouse)

    def _on_configure(self, event):
        if event.width > 24:
            self.x_max = event.width - 10
            self.track_len = max(10, self.x_max - self.x_min)
            self.coords(self.bg_track, self.x_min, self.y_mid, self.x_max, self.y_mid)
            self.set(self.current_delay)

    def _delay_to_x(self, delay):
        speed = 280.0 / max(30.0, float(delay))
        t = (speed - self.min_speed) / (self.max_speed - self.min_speed)
        t = max(0.0, min(1.0, t))
        return self.x_min + t * self.track_len

    def _x_to_delay(self, x):
        t = (x - self.x_min) / float(self.track_len)
        t = max(0.0, min(1.0, t))
        speed = self.min_speed + t * (self.max_speed - self.min_speed)
        return max(40, min(1200, int(280.0 / speed)))

    def _redraw(self, x):
        r = 8
        self.coords(self.active_track, self.x_min, self.y_mid, x, self.y_mid)
        self.coords(self.thumb, x - r, self.y_mid - r, x + r, self.y_mid + r)

    def _on_mouse(self, event):
        clamped_x = max(self.x_min, min(self.x_max, event.x))
        self.current_delay = self._x_to_delay(clamped_x)
        self._redraw(clamped_x)
        if self.command:
            self.command(self.current_delay)
        return "break"

    def set(self, delay):
        self.current_delay = int(float(delay))
        x = self._delay_to_x(self.current_delay)
        self._redraw(x)

    def get(self):
        return self.current_delay


class EightPuzzleGUI:
    """
    Interactive 8-Puzzle Visualizer and Search Studio.
    Left panel: Interactive puzzle board, algorithm selector, playback controls, metrics.
    Right panel: Search tree visualizer, solution path steps, search process, algorithm theory.
    """
    def __init__(self, root):
        self.root = root
        self.root.title("8-Puzzle Search Studio & Tree Visualizer")
        self.root.geometry("1340x880")
        self.root.minsize(1200, 780)

        # Color palette
        self.BG_SIDEBAR = "#f8fafc"
        self.BG_CONTENT = "#ffffff"
        self.BORDER_COLOR = "#d2d2d7"
        self.DIVIDER_COLOR = "#e5e5ea"
        self.TEXT_MAIN = "#1d1d1f"
        self.TEXT_MUTED = "#86868b"
        self.COLOR_ACCENT = "#007aff"

        # Application state
        self.current_state = GOAL_STATE
        self.initial_state = GOAL_STATE
        self.solution_path = []
        self.solution_actions = []
        self.step_index = 0
        self.is_animating = False
        self.animation_id = None
        self.animation_step_time = None
        self.manual_moves = 0
        self.hovered_pos = None
        self.last_moved_tile = None

        # Tree settings
        self.tree_max_depth = 3
        self.tree_solution_only = False
        self.selected_tree_node = None
        self.active_tab_index = 0
        self.last_search_res = None

        self.agent = EightPuzzleAgent(algorithm="A*", heuristic="manhattan")

        self.root.configure(bg=self.BG_SIDEBAR)
        self._build_layout()
        self.render_board()
        self._update_tree_view()

    def _build_layout(self):
        """Construct the two-column interface."""
        main_frame = tk.Frame(self.root, bg=self.BG_SIDEBAR)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ---------------- Left Panel: Board & Controls ----------------
        left_pane = tk.Frame(main_frame, bg=self.BG_SIDEBAR, width=470)
        left_pane.pack(side=tk.LEFT, fill=tk.Y)
        left_pane.pack_propagate(False)

        # Scrollable container on the left
        left_canvas = tk.Canvas(left_pane, bg=self.BG_SIDEBAR, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(left_pane, orient="vertical", command=left_canvas.yview)
        left_content = tk.Frame(left_canvas, bg=self.BG_SIDEBAR, padx=16, pady=12)

        left_content.bind("<Configure>", lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all")))
        canvas_window = left_canvas.create_window((0, 0), window=left_content, anchor="nw")
        left_canvas.configure(yscrollcommand=left_scrollbar.set)
        left_canvas.bind("<Configure>", lambda e: left_canvas.itemconfig(canvas_window, width=e.width))

        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Header title and solvability badge
        header_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        header_row.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            header_row, text="8-Puzzle Studio",
            font=("Helvetica", 16, "bold"), fg=self.TEXT_MAIN, bg=self.BG_SIDEBAR
        ).pack(side=tk.LEFT)

        self.status_pill_var = tk.StringVar(value="Solvable (0 Inversions)")
        self.status_pill = tk.Label(
            header_row, textvariable=self.status_pill_var,
            font=("Helvetica", 11, "bold"), fg="#15803d", bg="#dcfce7",
            padx=10, pady=3, relief=tk.FLAT
        )
        self.status_pill.pack(side=tk.RIGHT)

        # Preset test cases dropdown
        preset_box = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        preset_box.pack(fill=tk.X, pady=(0, 6))

        tk.Label(preset_box, text="Benchmark Preset:", font=("Helvetica", 11, "bold"), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR).pack(anchor=tk.W)
        self.preset_combo_var = tk.StringVar(value="TC_00_SOLVED")
        self.preset_combo = ttk.Combobox(
            preset_box, textvariable=self.preset_combo_var,
            values=list(PRESET_TEST_CASES.keys()), state="readonly", font=("Helvetica", 12)
        )
        self.preset_combo.pack(fill=tk.X, pady=(2, 6))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        # Scramble controls
        scramble_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        scramble_row.pack(fill=tk.X, pady=(0, 8))

        tk.Label(scramble_row, text="Scramble Steps:", font=("Helvetica", 12, "bold"), fg=self.TEXT_MAIN, bg=self.BG_SIDEBAR).pack(side=tk.LEFT)
        self.scramble_spin = tk.Spinbox(
            scramble_row, from_=1, to=100, width=5,
            font=("Helvetica", 14, "bold"), bg="#ffffff", fg=self.TEXT_MAIN,
            bd=1, relief=tk.SOLID, justify=tk.CENTER
        )
        self.scramble_spin.delete(0, tk.END)
        self.scramble_spin.insert(0, "30")
        self.scramble_spin.pack(side=tk.RIGHT)

        btn_scramble = self._create_pill_button(left_content, "Scramble Board", self.shuffle_puzzle, width=420, height=34)
        btn_scramble.pack(fill=tk.X, pady=(0, 10))

        # Divider line
        tk.Frame(left_content, bg=self.DIVIDER_COLOR, height=1).pack(fill=tk.X, pady=(0, 10))

        # 3x3 Puzzle Canvas
        board_container = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        board_container.pack(fill=tk.X)

        self.board_canvas = tk.Canvas(board_container, width=274, height=274, bg=self.BG_SIDEBAR, highlightthickness=0)
        self.board_canvas.pack(anchor=tk.CENTER)
        self.board_canvas.bind("<Button-1>", self._on_board_click)
        self.board_canvas.bind("<Motion>", self._on_board_motion)
        self.board_canvas.bind("<Leave>", self._on_board_leave)

        # Step count display
        self.step_display_var = tk.StringVar(value="Step 0 of 0 moves")
        tk.Label(
            left_content, textvariable=self.step_display_var,
            font=("Helvetica", 15, "bold"), fg=self.COLOR_ACCENT, bg=self.BG_SIDEBAR
        ).pack(anchor=tk.CENTER, pady=(6, 1))

        self.action_display_var = tk.StringVar(value="Manual Moves: 0  -  Initial Configuration")
        tk.Label(
            left_content, textvariable=self.action_display_var,
            font=("Helvetica", 11), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR
        ).pack(anchor=tk.CENTER, pady=(0, 8))

        # Playback navigation buttons
        nav_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        nav_row.pack(anchor=tk.CENTER, pady=(0, 8))

        self.btn_first = self._create_pill_button(nav_row, "|<", self.step_first, width=40, height=34)
        self.btn_first.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_prev = self._create_pill_button(nav_row, "< Prev", self.step_prev, width=74, height=34)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_play = self._create_pill_button(nav_row, "Play", self.toggle_play, width=86, height=34, primary=True)
        self.btn_play.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_next = self._create_pill_button(nav_row, "Next >", self.step_next, width=74, height=34)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_last = self._create_pill_button(nav_row, ">|", self.step_last, width=40, height=34)
        self.btn_last.pack(side=tk.LEFT)

        # Animation speed control container
        speed_box = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        speed_box.pack(fill=tk.X, pady=(0, 10))

        # Speed title & real-time badge
        speed_header = tk.Frame(speed_box, bg=self.BG_SIDEBAR)
        speed_header.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            speed_header, text="Playback Speed:", font=("Helvetica", 11, "bold"),
            fg=self.TEXT_MAIN, bg=self.BG_SIDEBAR
        ).pack(side=tk.LEFT)

        self.speed_display_var = tk.StringVar(value="1.0x (280ms)")
        tk.Label(
            speed_header, textvariable=self.speed_display_var,
            font=("Helvetica", 11, "bold"), fg=self.COLOR_ACCENT, bg=self.BG_SIDEBAR
        ).pack(side=tk.RIGHT)

        # Continuous speed slider with Slow and Fast markers
        slider_row = tk.Frame(speed_box, bg=self.BG_SIDEBAR)
        slider_row.pack(fill=tk.X, pady=(0, 6))

        tk.Label(slider_row, text="Slow", font=("Helvetica", 10), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR).pack(side=tk.LEFT)

        self.speed_slider = ModernCanvasSlider(
            slider_row, height=28, min_speed=0.4, max_speed=4.0, default_delay=280,
            command=self._on_speed_slider_moved, bg=self.BG_SIDEBAR
        )
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        tk.Label(slider_row, text="Fast", font=("Helvetica", 10), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR).pack(side=tk.RIGHT)

        # Quick preset buttons (0.5x, 1.0x, 2.0x, 4.0x)
        presets_row = tk.Frame(speed_box, bg=self.BG_SIDEBAR)
        presets_row.pack(anchor=tk.CENTER)

        self.speed_presets = [
            ("0.5x", 560),
            ("1.0x", 280),
            ("2.0x", 140),
            ("4.0x", 70),
        ]
        self.speed_preset_buttons = []
        for p_label, p_delay in self.speed_presets:
            btn = self._create_pill_button(
                presets_row, p_label,
                lambda d=p_delay: self._set_speed_preset(d),
                width=58, height=26, primary=(p_delay == 280)
            )
            btn.pack(side=tk.LEFT, padx=3)
            self.speed_preset_buttons.append((btn, p_delay))

        tk.Frame(left_content, bg=self.DIVIDER_COLOR, height=1).pack(fill=tk.X, pady=(0, 8))

        # Algorithm and Heuristic dropdowns
        ctrl_setup = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        ctrl_setup.pack(fill=tk.X, pady=(0, 6))

        tk.Label(ctrl_setup, text="Search Algorithm:", font=("Helvetica", 11, "bold"), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR).pack(anchor=tk.W)
        self.algo_var = tk.StringVar(value="A* Search (Optimal)")
        self.algo_combo = ttk.Combobox(
            ctrl_setup, textvariable=self.algo_var,
            values=["A* Search (Optimal)", "Breadth-First Search (BFS)", "Greedy Best-First Search"],
            state="readonly", font=("Helvetica", 12)
        )
        self.algo_combo.pack(fill=tk.X, pady=(2, 6))
        self.algo_combo.bind("<<ComboboxSelected>>", self._on_algo_changed)

        tk.Label(ctrl_setup, text="Heuristic Function:", font=("Helvetica", 11, "bold"), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR).pack(anchor=tk.W)
        self.heur_var = tk.StringVar(value="Manhattan Distance (h2)")
        self.heur_combo = ttk.Combobox(
            ctrl_setup, textvariable=self.heur_var,
            values=["Manhattan Distance (h2)", "Misplaced Tiles (h1)", "Linear Conflict (h3)"],
            state="readonly", font=("Helvetica", 12)
        )
        self.heur_combo.pack(fill=tk.X, pady=(2, 8))

        # Solve and Reset action buttons
        action_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        action_row.pack(fill=tk.X, pady=(0, 10))

        self.btn_solve_main = self._create_pill_button(action_row, "Solve Board", self.solve_puzzle, width=220, height=36, primary=True)
        self.btn_solve_main.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.btn_reset_main = self._create_pill_button(action_row, "Reset", self.reset_to_goal, width=190, height=36)
        self.btn_reset_main.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Performance metrics box
        metrics_card = tk.LabelFrame(
            left_content, text=" Search Performance Metrics ", font=("Helvetica", 11, "bold"),
            bg="#ffffff", fg=self.TEXT_MAIN, bd=1, relief=tk.SOLID, padx=10, pady=6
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
            tk.Label(row, text=label, font=("Helvetica", 11), fg=self.TEXT_MUTED, bg="#ffffff").pack(side=tk.LEFT)
            tk.Label(row, textvariable=var, font=("Helvetica", 11, "bold"), fg=self.TEXT_MAIN, bg="#ffffff").pack(side=tk.RIGHT)

        # Divider between left and right columns
        tk.Frame(main_frame, bg=self.BORDER_COLOR, width=1).pack(side=tk.LEFT, fill=tk.Y)

        # ---------------- Right Panel: Tabs ----------------
        right_pane = tk.Frame(main_frame, bg=self.BG_CONTENT)
        right_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tab_bar = tk.Frame(right_pane, bg=self.BG_CONTENT, height=50, padx=16)
        tab_bar.pack(fill=tk.X)
        tab_bar.pack_propagate(False)

        self.tab_buttons = []
        tab_names = ["Search Tree", "Solution Path", "Search Process", "Algorithm Theory"]

        tabs_inner = tk.Frame(tab_bar, bg=self.BG_CONTENT)
        tabs_inner.pack(side=tk.LEFT, pady=8)

        for i, name in enumerate(tab_names):
            btn = self._create_pill_button(
                tabs_inner, name, lambda idx=i: self._switch_tab(idx),
                width=170, height=32, primary=(i == 0)
            )
            btn.pack(side=tk.LEFT, padx=(0, 6))
            self.tab_buttons.append(btn)

        tk.Frame(right_pane, bg=self.DIVIDER_COLOR, height=1).pack(fill=tk.X)

        self.tab_container = tk.Frame(right_pane, bg=self.BG_CONTENT)
        self.tab_container.pack(fill=tk.BOTH, expand=True)

        # Tab 0: Tree Graph
        self.tab_tree_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT)
        self._build_tree_tab_content()

        # Tab 1: Solution Path
        self.tab_path_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT)
        self._build_path_tab_content()

        # Tab 2: Search Process
        self.tab_process_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT, padx=20, pady=16)
        self._build_process_tab_content()

        # Tab 3: Algorithm Theory
        self.tab_theory_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT, padx=20, pady=16)
        self._build_theory_tab_content()

        self._switch_tab(0)

    # ---------------- Tab Builders ----------------

    def _build_tree_tab_content(self):
        """Construct the Search Tree view tab."""
        approach_card = tk.Frame(self.tab_tree_frame, bg="#f8fafc", padx=16, pady=10, bd=1, relief=tk.SOLID)
        approach_card.pack(fill=tk.X, padx=16, pady=(12, 8))

        tk.Label(
            approach_card, text="Step by step approach:",
            font=("Helvetica", 14, "bold"), fg=self.TEXT_MAIN, bg="#f8fafc"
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

        # Tree toolbar
        tree_toolbar = tk.Frame(self.tab_tree_frame, bg=self.BG_CONTENT, padx=16)
        tree_toolbar.pack(fill=tk.X, pady=(0, 6))

        tk.Label(tree_toolbar, text="Tree Depth:", font=("Helvetica", 11, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=(0, 4))
        self.tree_depth_spin = tk.Spinbox(
            tree_toolbar, from_=1, to=4, width=3,
            font=("Helvetica", 11, "bold"), justify=tk.CENTER, command=self._on_tree_depth_changed
        )
        self.tree_depth_spin.delete(0, tk.END)
        self.tree_depth_spin.insert(0, "3")
        self.tree_depth_spin.pack(side=tk.LEFT, padx=(0, 12))

        self.btn_focus_all = self._create_pill_button(tree_toolbar, "All Branches", self._toggle_tree_view_all, width=110, height=26, primary=True)
        self.btn_focus_all.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_focus_sol = self._create_pill_button(tree_toolbar, "Solution Path Only", self._toggle_tree_view_sol, width=110, height=26)
        self.btn_focus_sol.pack(side=tk.LEFT, padx=(0, 16))

        legend_frame = tk.Frame(tree_toolbar, bg=self.BG_CONTENT)
        legend_frame.pack(side=tk.RIGHT)
        tk.Label(legend_frame, text="Explored Node", font=("Helvetica", 10), fg="#15803d", bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=4)
        tk.Label(legend_frame, text="Solution Path", font=("Helvetica", 10, "bold"), fg="#b45309", bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=4)
        tk.Label(legend_frame, text="Selected Node", font=("Helvetica", 10, "bold"), fg="#0284c7", bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=4)

        # Tree canvas
        tree_cv_box = tk.Frame(self.tab_tree_frame, bg=self.BG_CONTENT)
        tree_cv_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 6))

        self.tree_canvas = tk.Canvas(tree_cv_box, bg="#fafafa", highlightthickness=1, highlightbackground=self.DIVIDER_COLOR)
        tree_sb_y = ttk.Scrollbar(tree_cv_box, orient="vertical", command=self.tree_canvas.yview)
        tree_sb_x = ttk.Scrollbar(tree_cv_box, orient="horizontal", command=self.tree_canvas.xview)

        self.tree_canvas.configure(xscrollcommand=tree_sb_x.set, yscrollcommand=tree_sb_y.set)
        tree_sb_y.pack(side=tk.RIGHT, fill=tk.Y)
        tree_sb_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tree_info_bar = tk.Frame(self.tab_tree_frame, bg="#f1f5f9", padx=16, pady=6)
        tree_info_bar.pack(fill=tk.X)
        self.tree_node_info_var = tk.StringVar(value="Click any mini board in the tree to inspect state details and sync with left board.")
        tk.Label(
            tree_info_bar, textvariable=self.tree_node_info_var,
            font=("Helvetica", 11), fg=self.TEXT_MAIN, bg="#f1f5f9"
        ).pack(side=tk.LEFT)

    def _build_path_tab_content(self):
        """Construct the Solution Path timeline tab."""
        path_box = tk.Frame(self.tab_path_frame, bg=self.BG_CONTENT)
        path_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        self.path_canvas = tk.Canvas(path_box, bg=self.BG_CONTENT, highlightthickness=0)
        path_sb = ttk.Scrollbar(path_box, orient="vertical", command=self.path_canvas.yview)
        self.path_scroll_content = tk.Frame(self.path_canvas, bg=self.BG_CONTENT)

        self.path_scroll_content.bind("<Configure>", lambda e: self.path_canvas.configure(scrollregion=self.path_canvas.bbox("all")))
        self.path_window_id = self.path_canvas.create_window((0, 0), window=self.path_scroll_content, anchor="nw")
        self.path_canvas.configure(yscrollcommand=path_sb.set)
        self.path_canvas.bind("<Configure>", lambda e: self.path_canvas.itemconfig(self.path_window_id, width=e.width))

        self.path_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        path_sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_process_tab_content(self):
        """Construct the Search Process & Frontier inspector tab."""
        proc = self.tab_process_frame
        tk.Label(proc, text="Search Engine Exploration State", font=("Helvetica", 15, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(anchor=tk.W, pady=(0, 6))
        tk.Label(proc, text="Real-time inspection of the frontier queue, closed set expansions, and priority relaxation.", font=("Helvetica", 11), fg=self.TEXT_MUTED, bg=self.BG_CONTENT).pack(anchor=tk.W, pady=(0, 14))

        cards_box = tk.Frame(proc, bg=self.BG_CONTENT)
        cards_box.pack(fill=tk.X, pady=(0, 16))

        self.proc_expanded_var = tk.StringVar(value="0")
        self.proc_generated_var = tk.StringVar(value="0")
        self.proc_frontier_var = tk.StringVar(value="0")
        self.proc_branching_var = tk.StringVar(value="0.0")

        self._create_stat_badge(cards_box, "Nodes Expanded (Closed)", self.proc_expanded_var, "#0284c7")
        self._create_stat_badge(cards_box, "Nodes Generated (Successors)", self.proc_generated_var, "#16a34a")
        self._create_stat_badge(cards_box, "Peak Frontier (RAM Queue)", self.proc_frontier_var, "#f59e0b")
        self._create_stat_badge(cards_box, "Effective Branching (Gen/Exp)", self.proc_branching_var, "#7c3aed")

        tk.Label(proc, text="Frontier Queue Sample (Highest Priority Waiting States)", font=("Helvetica", 12, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(anchor=tk.W, pady=(0, 6))

        self.proc_table_frame = tk.Frame(proc, bg="#f8fafc", bd=1, relief=tk.SOLID)
        self.proc_table_frame.pack(fill=tk.BOTH, expand=True)

    def _create_stat_badge(self, parent, label, var, color):
        card = tk.Frame(parent, bg="#f8fafc", bd=1, relief=tk.SOLID, padx=12, pady=10)
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        tk.Label(card, text=label, font=("Helvetica", 10), fg=self.TEXT_MUTED, bg="#f8fafc").pack(anchor=tk.W)
        tk.Label(card, textvariable=var, font=("Helvetica", 16, "bold"), fg=color, bg="#f8fafc").pack(anchor=tk.W, pady=(2, 0))

    def _build_theory_tab_content(self):
        """Construct the Algorithm Theory explanation tab."""
        th = self.tab_theory_frame
        tk.Label(th, text="Classical AI Search Algorithms & Theoretical Foundations", font=("Helvetica", 16, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(anchor=tk.W, pady=(0, 8))

        th_cv = tk.Canvas(th, bg=self.BG_CONTENT, highlightthickness=0)
        th_sb = ttk.Scrollbar(th, orient="vertical", command=th_cv.yview)
        th_content = tk.Frame(th_cv, bg=self.BG_CONTENT)

        th_content.bind("<Configure>", lambda e: th_cv.configure(scrollregion=th_cv.bbox("all")))
        th_win = th_cv.create_window((0, 0), window=th_content, anchor="nw")
        th_cv.configure(yscrollcommand=th_sb.set)
        th_cv.bind("<Configure>", lambda e: th_cv.itemconfig(th_win, width=e.width))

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
            tk.Label(card, text=title, font=("Helvetica", 12, "bold"), fg=self.TEXT_MAIN, bg="#f8fafc").pack(anchor=tk.W, pady=(0, 4))
            tk.Label(card, text=body, font=("Helvetica", 11), fg="#334155", bg="#f8fafc", justify=tk.LEFT).pack(anchor=tk.W)

    def _switch_tab(self, index):
        self.active_tab_index = index
        for i, btn in enumerate(self.tab_buttons):
            btn._set_primary(i == index)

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

    # ---------------- UI Button Component ----------------

    def _create_pill_button(self, parent, text, command, width=80, height=34, primary=False):
        """Create a clean rounded-look button on a Canvas."""
        btn_cv = tk.Canvas(parent, width=width, height=height, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        bg_col = self.COLOR_ACCENT if primary else "#ffffff"
        fg_col = "#ffffff" if primary else self.TEXT_MAIN
        border_col = "" if primary else "#d2d2d7"

        # Rounded rectangle outline using simple polygon
        radius = 7
        pts = [
            1 + radius, 1,
            width - 1 - radius, 1,
            width - 1, 1 + radius,
            width - 1, height - 1 - radius,
            width - 1 - radius, height - 1,
            1 + radius, height - 1,
            1, height - 1 - radius,
            1, 1 + radius
        ]
        rect_id = btn_cv.create_polygon(pts, smooth=True, fill=bg_col, outline=border_col, width=1.0)
        text_id = btn_cv.create_text(width // 2, height // 2, text=text, fill=fg_col, font=("Helvetica", 11, "bold"))

        def on_enter(e):
            hover_bg = "#0062cc" if primary else "#f2f2f7"
            btn_cv.itemconfig(rect_id, fill=hover_bg)

        def on_leave(e):
            btn_cv.itemconfig(rect_id, fill=bg_col)

        def on_click(e):
            command()

        btn_cv.bind("<Enter>", on_enter)
        btn_cv.bind("<Leave>", on_leave)
        btn_cv.bind("<Button-1>", on_click)
        btn_cv._set_text = lambda t: btn_cv.itemconfig(text_id, text=t)

        def _set_primary(is_p):
            nonlocal primary, bg_col, fg_col, border_col
            primary = is_p
            bg_col = self.COLOR_ACCENT if is_p else "#ffffff"
            fg_col = "#ffffff" if is_p else self.TEXT_MAIN
            border_col = "" if is_p else "#d2d2d7"
            btn_cv.itemconfig(rect_id, fill=bg_col, outline=border_col)
            btn_cv.itemconfig(text_id, fill=fg_col)

        btn_cv._set_primary = _set_primary
        return btn_cv

    # ---------------- 3x3 Puzzle Board Rendering ----------------

    def render_board(self):
        """Draw the 3x3 tiles on the board canvas."""
        self.board_canvas.delete("all")
        pad = 8
        tile_w = 78
        tile_h = 78
        gap = 8

        zero_idx = self.current_state.index(0)
        zr = zero_idx // 3
        zc = zero_idx % 3

        for i in range(9):
            val = self.current_state[i]
            r = i // 3
            c = i % 3
            x1 = pad + c * (tile_w + gap)
            y1 = pad + r * (tile_h + gap)
            x2 = x1 + tile_w
            y2 = y1 + tile_h

            is_movable = (abs(zr - r) + abs(zc - c) == 1)
            is_goal = (val != 0 and (r, c) == GOAL_POSITIONS[val])
            is_last_moved = (val != 0 and val == self.last_moved_tile)

            if val == 0:
                # Blank space slot
                self.board_canvas.create_rectangle(x1, y1, x2, y2, fill="#f1f5f9", outline="#cbd5e1", width=1.5)
                self.board_canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=".", fill="#94a3b8", font=("Helvetica", 24, "bold"))
            else:
                # Numbered tile
                fill_color = "#ffffff"
                border_color = "#d1d5db"
                border_width = 1.0

                if is_movable and i == self.hovered_pos:
                    fill_color = "#f0f7ff"
                    border_color = self.COLOR_ACCENT
                    border_width = 2.0
                elif is_last_moved:
                    fill_color = "#f4f8ff"
                    border_color = "#3b82f6"
                    border_width = 1.5
                elif is_goal:
                    border_color = "#16a34a"
                    border_width = 1.5

                # Draw drop shadow then tile
                self.board_canvas.create_rectangle(x1 + 1, y1 + 2, x2 + 1, y2 + 2, fill="#e2e8f0", outline="")
                self.board_canvas.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline=border_color, width=border_width)

                self.board_canvas.create_text(
                    (x1 + x2) / 2, (y1 + y2) / 2,
                    text=str(val), fill=self.TEXT_MAIN, font=("Helvetica", 26, "bold")
                )

                if is_goal:
                    self.board_canvas.create_oval(x2 - 14, y1 + 8, x2 - 8, y1 + 14, fill="#16a34a", outline="")

        total_steps = max(0, len(self.solution_path) - 1)
        self.step_display_var.set(f"Step {self.step_index} of {total_steps} moves")
        curr_act = self.solution_actions[self.step_index - 1] if (0 < self.step_index <= len(self.solution_actions)) else "Initial Configuration"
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

    def _get_tile_pos(self, x, y):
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
        zr = zero_idx // 3
        zc = zero_idx % 3

        if pos is not None:
            pr = pos // 3
            pc = pos % 3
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

    def move_tile_at(self, pos):
        """Handle manual sliding of a tile when clicked."""
        zero_idx = self.current_state.index(0)
        zr = zero_idx // 3
        zc = zero_idx % 3
        pr = pos // 3
        pc = pos % 3

        # Only allow move if adjacent to blank space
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

    # ---------------- Presets & Algorithms ----------------

    def _on_preset_selected(self, event=None):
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
        """Scramble the board using random legal moves to ensure solvability."""
        self.stop_animation()
        try:
            steps = int(self.scramble_spin.get())
        except ValueError:
            steps = 30

        state = GOAL_STATE
        prev_state = None
        for _ in range(steps):
            successors = [s for _, s, _ in get_successors(state) if s != prev_state]
            if not successors:
                successors = [s for _, s, _ in get_successors(state)]
            next_s = random.choice(successors)
            prev_state, state = state, next_s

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
        """Reset board to solved goal state."""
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
        """Execute selected algorithm on current state."""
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

    # ---------------- Search Tree View Rendering ----------------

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

        root = build_search_tree(
            self.initial_state,
            max_depth=self.tree_max_depth,
            heuristic_fn=heur_fn,
            solution_path=self.solution_path,
            only_solution_branch=self.tree_solution_only
        )

        w, h = layout_tree(root, node_w=48, node_h=48, h_gap=20, v_gap=52)
        self.tree_canvas.configure(scrollregion=(0, 0, max(800, w + 60), max(500, h + 80)))

        # Draw branch edges
        def draw_edges(node):
            for child in node.children:
                is_sol_edge = (node.is_solution and child.is_solution)
                line_color = "#f59e0b" if is_sol_edge else "#94a3b8"
                line_width = 2.4 if is_sol_edge else 1.2

                self.tree_canvas.create_line(
                    node.x + 24, node.y + 48,
                    child.x + 24, child.y,
                    fill=line_color, width=line_width
                )
                mx = (node.x + 24 + child.x + 24) / 2
                my = (node.y + 48 + child.y) / 2
                self.tree_canvas.create_rectangle(mx - 11, my - 6, mx + 11, my + 6, fill="#ffffff", outline="#cbd5e1", width=0.8)
                self.tree_canvas.create_text(mx, my, text=(child.action[:2] if child.action else ""), fill="#475569", font=("Helvetica", 7, "bold"))
                draw_edges(child)

        draw_edges(root)

        # Draw mini 3x3 board nodes
        def draw_nodes(node):
            is_selected = (self.selected_tree_node is not None and node.state == self.selected_tree_node.state)
            if is_selected:
                self.tree_canvas.create_rectangle(node.x - 3, node.y - 3, node.x + 51, node.y + 51, fill="", outline="#007aff", width=2.5)
            elif node.is_solution:
                self.tree_canvas.create_rectangle(node.x - 2, node.y - 2, node.x + 50, node.y + 50, fill="", outline="#f59e0b", width=2.4)
            else:
                self.tree_canvas.create_rectangle(node.x - 1, node.y - 1, node.x + 49, node.y + 49, fill="", outline="#64748b", width=1.0)

            for i in range(9):
                val = node.state[i]
                r = i // 3
                c = i % 3
                cx1 = node.x + c * 16
                cy1 = node.y + r * 16
                cx2 = cx1 + 16
                cy2 = cy1 + 16

                if val != 0:
                    self.tree_canvas.create_rectangle(cx1, cy1, cx2, cy2, fill="#16a34a", outline="#14532d", width=0.8)
                    self.tree_canvas.create_text((cx1 + cx2) / 2, (cy1 + cy2) / 2, text=str(val), fill="#ffffff", font=("Helvetica", 8, "bold"))
                else:
                    self.tree_canvas.create_rectangle(cx1, cy1, cx2, cy2, fill="#0f5132", outline="#14532d", width=0.8)

            cost_str = f"f={node.f} (g={node.g},h={node.h})"
            self.tree_canvas.create_text(node.x + 24, node.y + 58, text=cost_str, fill="#475569", font=("Helvetica", 7))

            tag = f"node_{id(node)}"
            self.tree_canvas.create_rectangle(node.x - 2, node.y - 2, node.x + 50, node.y + 50, fill="", outline="", tags=tag)
            self.tree_canvas.tag_bind(tag, "<Button-1>", lambda e, n=node: self._on_tree_node_clicked(n))

            for child in node.children:
                draw_nodes(child)

        draw_nodes(root)

    def _on_tree_node_clicked(self, node):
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
                font=("Helvetica", 13), fg=self.TEXT_MUTED, bg=self.BG_CONTENT, pady=40
            ).pack(anchor=tk.CENTER)
            return

        total_steps = len(self.solution_path) - 1
        header = tk.Frame(self.path_scroll_content, bg=self.BG_CONTENT)
        header.pack(fill=tk.X, pady=(0, 10))
        tk.Label(header, text=f"Solution Trajectory ({total_steps} Moves to Goal)", font=("Helvetica", 14, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(side=tk.LEFT)

        for i, state in enumerate(self.solution_path):
            is_active = (i == self.step_index)
            card = tk.Frame(
                self.path_scroll_content,
                bg="#f0f7ff" if is_active else "#f8fafc",
                bd=1, relief=tk.SOLID, padx=12, pady=8
            )
            card.pack(fill=tk.X, pady=3)

            badge_text = f"Step {i}" if i > 0 else "Start"
            badge_bg = self.COLOR_ACCENT if is_active else "#e2e8f0"
            badge_fg = "#ffffff" if is_active else self.TEXT_MAIN
            tk.Label(card, text=badge_text, font=("Helvetica", 11, "bold"), fg=badge_fg, bg=badge_bg, padx=8, pady=2).pack(side=tk.LEFT, padx=(0, 12))

            act = self.solution_actions[i - 1] if i > 0 else "Initial Configuration"
            desc_text = f"Move: {act} (Accumulated Cost g = {i})"
            tk.Label(card, text=desc_text, font=("Helvetica", 12, "bold" if is_active else "normal"), fg=self.TEXT_MAIN, bg=card["bg"]).pack(side=tk.LEFT)

            btn_jump = self._create_pill_button(
                card, "Jump Here" if not is_active else "Current",
                lambda idx=i: self._jump_to_step(idx),
                width=80, height=26, primary=is_active
            )
            btn_jump.pack(side=tk.RIGHT)

            # Mini 3x3 thumbnail
            mini_cv = tk.Canvas(card, width=36, height=36, bg=card["bg"], highlightthickness=0)
            mini_cv.pack(side=tk.RIGHT, padx=12)
            for s_idx in range(9):
                val = state[s_idx]
                r = s_idx // 3
                c = s_idx % 3
                cx1 = c * 12
                cy1 = r * 12
                fill = "#16a34a" if val != 0 else "#0f5132"
                mini_cv.create_rectangle(cx1, cy1, cx1 + 12, cy1 + 12, fill=fill, outline="#14532d", width=0.5)
                if val != 0:
                    mini_cv.create_text(cx1 + 6, cy1 + 6, text=str(val), fill="#ffffff", font=("Helvetica", 6, "bold"))

    def _jump_to_step(self, idx):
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
            tk.Label(self.proc_table_frame, text="No search execution recorded yet. Click 'Solve Board' to record frontier metrics.", font=("Helvetica", 11), fg=self.TEXT_MUTED, bg="#f8fafc", pady=20).pack()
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
            tk.Label(hdr, text=col_name, font=("Helvetica", 10, "bold"), fg=self.TEXT_MAIN, bg="#e2e8f0", width=w).pack(side=tk.LEFT, padx=2, pady=4)

        sample_states = [self.initial_state] + (self.solution_path[:6] if self.solution_path else [])
        for rank, st in enumerate(sample_states[:8], 1):
            row = tk.Frame(self.proc_table_frame, bg="#ffffff" if rank % 2 == 0 else "#f8fafc")
            row.pack(fill=tk.X)
            h = manhattan_distance(st)
            g = rank - 1
            f = g + h
            tk.Label(row, text=f"#{rank}", font=("Helvetica", 10), width=6, bg=row["bg"]).pack(side=tk.LEFT, padx=2, pady=3)
            tk.Label(row, text=str(f), font=("Helvetica", 10, "bold"), fg=self.COLOR_ACCENT, width=12, bg=row["bg"]).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(g), font=("Helvetica", 10), width=10, bg=row["bg"]).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(h), font=("Helvetica", 10), width=14, bg=row["bg"]).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(st), font=("Helvetica", 9), width=28, bg=row["bg"]).pack(side=tk.LEFT, padx=2)

    # ---------------- Playback Controls ----------------

    def _on_speed_slider_event(self, event):
        """Allow clicking and dragging anywhere on the slider bar to smoothly jump and set speed."""
        return self.speed_slider._on_mouse(event)

    def _set_speed_preset(self, delay_ms):
        """Set a preset speed value directly."""
        self.speed_slider.set(delay_ms)
        self._on_speed_slider_moved(delay_ms)

    def _on_speed_slider_moved(self, val):
        """Update live speed readout, preset highlights, and ongoing animation delay."""
        delay = max(40, min(1200, int(float(val))))
        mult = 280.0 / delay
        if hasattr(self, "speed_display_var"):
            self.speed_display_var.set(f"{mult:.1f}x ({delay}ms)")

        # Update preset button highlight states only when changed
        if hasattr(self, "speed_preset_buttons"):
            for btn, p_delay in self.speed_preset_buttons:
                is_close = abs(delay - p_delay) < 25
                if getattr(btn, "_active_preset_state", None) != is_close:
                    btn._active_preset_state = is_close
                    btn._set_primary(is_close)

        # If currently animating, dynamically update pending timer
        if self.is_animating and self.animation_id is not None:
            if hasattr(self, "animation_step_time") and self.animation_step_time:
                elapsed = (time.perf_counter() - self.animation_step_time) * 1000.0
                if delay <= elapsed:
                    self.root.after_cancel(self.animation_id)
                    self.animation_id = self.root.after(10, self._animate_step)
                else:
                    remaining = max(10, int(delay - elapsed))
                    self.root.after_cancel(self.animation_id)
                    self.animation_id = self.root.after(remaining, self._animate_step)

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
        if self.step_index >= len(self.solution_path) - 1:
            self.step_index = 0
            self.current_state = self.solution_path[0]
            self.last_moved_tile = None
            self.render_board()
            if self.active_tab_index == 1:
                self._update_path_view()

        self.is_animating = True
        self.btn_play._set_text("Pause")
        self.animation_step_time = time.perf_counter()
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

            self.animation_step_time = time.perf_counter()
            delay = int(float(self.speed_slider.get()))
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
# 9. Benchmark Demonstration Suite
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
    """Run empirical benchmark across all algorithms and print table."""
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
    """Launch the Tkinter desktop GUI."""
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
