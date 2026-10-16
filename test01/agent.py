"""
COMP2321 Artificial Intelligence - Coursework 1
8-Puzzle Problem Solver and Interactive Visualizer
"""

import sys
import time
import random
from collections import deque
from heapq import heappush, heappop
import tkinter as tk
from tkinter import ttk, messagebox

try:
    import tracemalloc
    tracemalloc.start()
    HAS_TRACEMALLOC = True
except ImportError:
    HAS_TRACEMALLOC = False

# Optional coursework imports
try:
    import chessmaker
except ImportError:
    chessmaker = None

try:
    import board_utils
except ImportError:
    board_utils = None


# =============================================================================
# 1. Puzzle Representation and Rules
# =============================================================================

GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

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

OPPOSITE_DIRECTIONS = {
    ACTION_UP: "Down",
    ACTION_DOWN: "Up",
    ACTION_LEFT: "Right",
    ACTION_RIGHT: "Left",
}


def is_valid_state(state):
    if not isinstance(state, (tuple, list)):
        return False
    if len(state) != 9:
        return False
    try:
        sorted_tiles = sorted(state)
    except TypeError:
        return False
    return sorted_tiles == [0, 1, 2, 3, 4, 5, 6, 7, 8]


def count_inversions(state):
    # Ignore the blank tile (0) when counting inversions
    tiles = []
    for tile in state:
        if tile != 0:
            tiles.append(tile)

    inversions = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                inversions += 1
    return inversions


def is_solvable(state, goal=GOAL_STATE):
    # A 3x3 puzzle is solvable if start and goal have the same inversion parity
    state_parity = count_inversions(state) % 2
    goal_parity = count_inversions(goal) % 2
    return state_parity == goal_parity


def get_successors(state):
    zero_idx = state.index(0)
    zero_row = zero_idx // 3
    zero_col = zero_idx % 3
    successors = []

    for action in ALL_ACTIONS:
        d_row, d_col = ACTION_DELTAS[action]
        new_row = zero_row + d_row
        new_col = zero_col + d_col

        if 0 <= new_row < 3 and 0 <= new_col < 3:
            swap_idx = new_row * 3 + new_col
            state_list = list(state)

            # Swap the blank space with the adjacent tile
            temp = state_list[zero_idx]
            state_list[zero_idx] = state_list[swap_idx]
            state_list[swap_idx] = temp

            next_state = tuple(state_list)
            successors.append((action, next_state, 1))

    return successors


def describe_move(prev_state, next_state, action):
    """Return a clear description showing both blank movement and tile movement."""
    if prev_state is None or next_state is None or not action:
        return "Initial Configuration"
    zero_old = prev_state.index(0)
    moved_tile = next_state[zero_old]
    tile_dir = OPPOSITE_DIRECTIONS.get(action, "")
    return f"Blank {action} (Tile {moved_tile} {tile_dir})"


# =============================================================================
# 2. Heuristic Functions
# =============================================================================

# Store goal (row, col) for each tile
GOAL_POSITIONS = {}
for idx in range(len(GOAL_STATE)):
    tile = GOAL_STATE[idx]
    GOAL_POSITIONS[tile] = (idx // 3, idx % 3)


def misplaced_tiles(state, goal=GOAL_STATE):
    count = 0
    for i in range(9):
        tile = state[i]
        if tile != 0 and tile != goal[i]:
            count += 1
    return count


def manhattan_distance(state, goal=GOAL_STATE):
    if goal == GOAL_STATE:
        goal_pos = GOAL_POSITIONS
    else:
        goal_pos = {}
        for idx in range(9):
            goal_pos[goal[idx]] = (idx // 3, idx % 3)

    total_dist = 0
    for i in range(9):
        tile = state[i]
        if tile != 0:
            current_row = i // 3
            current_col = i % 3
            goal_row, goal_col = goal_pos[tile]
            total_dist += abs(current_row - goal_row) + abs(current_col - goal_col)
    return total_dist


def linear_conflict(state, goal=GOAL_STATE):
    if goal == GOAL_STATE:
        goal_pos = GOAL_POSITIONS
    else:
        goal_pos = {}
        for idx in range(9):
            goal_pos[goal[idx]] = (idx // 3, idx % 3)

    md = manhattan_distance(state, goal)
    conflicts = 0

    # Check row conflicts
    for r in range(3):
        row_tiles = []
        for c in range(3):
            tile = state[r * 3 + c]
            if tile != 0:
                row_tiles.append(tile)

        for i in range(len(row_tiles)):
            for j in range(i + 1, len(row_tiles)):
                tile_a = row_tiles[i]
                tile_b = row_tiles[j]
                gr_a, gc_a = goal_pos[tile_a]
                gr_b, gc_b = goal_pos[tile_b]
                if gr_a == r and gr_b == r and gc_a > gc_b:
                    conflicts += 1

    # Check column conflicts
    for c in range(3):
        col_tiles = []
        for r in range(3):
            tile = state[r * 3 + c]
            if tile != 0:
                col_tiles.append(tile)

        for i in range(len(col_tiles)):
            for j in range(i + 1, len(col_tiles)):
                tile_a = col_tiles[i]
                tile_b = col_tiles[j]
                gr_a, gc_a = goal_pos[tile_a]
                gr_b, gc_b = goal_pos[tile_b]
                if gc_a == c and gc_b == c and gr_a > gr_b:
                    conflicts += 1

    return md + (2 * conflicts)


# =============================================================================
# 3. Search Result Container
# =============================================================================

class SearchResult:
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
        if path is not None:
            self.path = path
        else:
            self.path = []

        if actions is not None:
            self.actions = actions
        else:
            self.actions = []

        self.cost = cost
        self.expanded_nodes = expanded_nodes
        self.generated_nodes = generated_nodes
        self.peak_frontier = peak_frontier
        self.runtime_seconds = runtime_seconds
        self.peak_memory_kb = peak_memory_kb
        self.algorithm_name = algorithm_name
        self.heuristic_name = heuristic_name

    def summary(self):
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
        ms = self.runtime_seconds * 1000
        return (
            f"SearchResult(status={self.status}, cost={self.cost}, moves={len(self.actions)}, "
            f"expanded={self.expanded_nodes}, generated={self.generated_nodes}, "
            f"runtime={ms:.2f}ms)"
        )


def _reconstruct_solution(parent_map, goal_state):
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

    path.reverse()
    actions.reverse()
    return path, actions


def _start_tracking():
    if HAS_TRACEMALLOC:
        tracemalloc.start()
    return time.perf_counter()


def _stop_tracking(start_time):
    elapsed = time.perf_counter() - start_time
    peak_mem = 0.0
    if HAS_TRACEMALLOC:
        peak_mem = tracemalloc.get_traced_memory()[1] / 1024.0
        tracemalloc.stop()
    return elapsed, peak_mem


# =============================================================================
# 4. Search Algorithms
# =============================================================================

def breadth_first_search(start_state, goal_state=GOAL_STATE):
    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "BFS", "None")

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "BFS", "None")

    t_start = _start_tracking()

    if start_state == goal_state:
        elapsed, peak_mem = _stop_tracking(t_start)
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

                if next_state == goal_state:
                    path, actions = _reconstruct_solution(parent_map, next_state)
                    elapsed, peak_mem = _stop_tracking(t_start)
                    return SearchResult(
                        True, "SUCCESS", path, actions, len(actions),
                        expanded_nodes, generated_nodes, peak_frontier,
                        elapsed, peak_mem, "BFS", "None"
                    )

                frontier.append(next_state)

    elapsed, peak_mem = _stop_tracking(t_start)
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "BFS", "None")


def greedy_best_first_search(start_state, heuristic=manhattan_distance, goal_state=GOAL_STATE):
    if hasattr(heuristic, "__name__"):
        h_name = heuristic.__name__
    else:
        h_name = "custom"

    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "Greedy", h_name)

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "Greedy", h_name)

    t_start = _start_tracking()

    entry_count = 0
    h_start = heuristic(start_state, goal_state)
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
            elapsed, peak_mem = _stop_tracking(t_start)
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

    elapsed, peak_mem = _stop_tracking(t_start)
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "Greedy", h_name)


def astar_search(start_state, heuristic=manhattan_distance, goal_state=GOAL_STATE):
    if hasattr(heuristic, "__name__"):
        h_name = heuristic.__name__
    else:
        h_name = "custom"

    if not is_valid_state(start_state):
        return SearchResult(False, "INVALID_STATE", None, None, 0, 0, 0, 0, 0.0, 0.0, "A*", h_name)

    if not is_solvable(start_state, goal_state):
        return SearchResult(False, "UNSOLVABLE", None, None, 0, 0, 0, 0, 0.0, 0.0, "A*", h_name)

    t_start = _start_tracking()

    entry_count = 0
    h_start = heuristic(start_state, goal_state)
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
            elapsed, peak_mem = _stop_tracking(t_start)
            return SearchResult(
                True, "SUCCESS", path, actions, len(actions),
                expanded_nodes, generated_nodes, peak_frontier,
                elapsed, peak_mem, "A*", h_name
            )

        current_g = g_scores[current_state]

        for action, next_state, cost in get_successors(current_state):
            tentative_g = current_g + cost

            if next_state not in g_scores or tentative_g < g_scores[next_state]:
                g_scores[next_state] = tentative_g
                parent_map[next_state] = (current_state, action)
                generated_nodes += 1

                if next_state in closed_set:
                    closed_set.remove(next_state)

                next_h = heuristic(next_state, goal_state)
                next_f = tentative_g + next_h
                entry_count += 1
                heappush(frontier, (next_f, next_h, entry_count, next_state))

    elapsed, peak_mem = _stop_tracking(t_start)
    return SearchResult(False, "FAILED", None, None, 0, expanded_nodes, generated_nodes, peak_frontier, elapsed, peak_mem, "A*", h_name)


# =============================================================================
# 5. Agent Class & Helper Functions
# =============================================================================

class EightPuzzleAgent:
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
        if state == GOAL_STATE:
            return None
        res = self.solve(state)
        if res.success and len(res.actions) > 0:
            return res.actions[0]
        return None

    def get_plan(self, state):
        res = self.solve(state)
        if res.success:
            return res.actions
        return []


Agent = EightPuzzleAgent


def agent(state, **kwargs):
    algo = kwargs.get("algorithm", "A*")
    heur = kwargs.get("heuristic", "manhattan")
    bot = EightPuzzleAgent(algorithm=algo, heuristic=heur)
    return bot.get_action(state)


def solve(state, algorithm="A*", heuristic="manhattan"):
    bot = EightPuzzleAgent(algorithm=algorithm, heuristic=heuristic)
    return bot.solve(state)


# =============================================================================
# 6. Search Tree Data Structure & Layout
# =============================================================================

class SearchTreeNode:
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
    if solution_path:
        sol_set = set(solution_path)
    else:
        sol_set = set()

    h0 = heuristic_fn(start_state)
    root = SearchTreeNode(start_state, parent_state=None, action=None, depth=0, g=0, h=h0, f=h0)
    root.is_solution = (start_state in sol_set)

    queue = deque([root])

    while len(queue) > 0:
        node = queue.popleft()
        if node.depth >= max_depth:
            continue

        for action, next_state, _ in get_successors(node.state):
            # Do not move directly back to the parent state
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
    current_leaf_x = 24.0

    def set_coords(node):
        nonlocal current_leaf_x
        node.y = 30.0 + node.depth * (node_h + v_gap)
        if len(node.children) == 0:
            node.x = current_leaf_x
            current_leaf_x += node_w + h_gap
        else:
            for child in node.children:
                set_coords(child)
            mid_x = (node.children[0].x + node.children[-1].x) / 2.0
            min_allowed_x = current_leaf_x - (node_w + h_gap) * len(node.children) / 2.0
            if mid_x < min_allowed_x:
                if current_leaf_x > mid_x:
                    mid_x = current_leaf_x
            node.x = mid_x

    set_coords(root)

    max_x = root.x + node_w + 40
    max_y = root.y + node_h + 40

    def find_bounds(node):
        nonlocal max_x, max_y
        if node.x + node_w + 40 > max_x:
            max_x = node.x + node_w + 40
        if node.y + node_h + 40 > max_y:
            max_y = node.y + node_h + 40
        for child in node.children:
            find_bounds(child)

    find_bounds(root)
    return max_x, max_y


# =============================================================================
# 7. Preset Test Cases
# =============================================================================

PRESET_TEST_CASES = {
    "TC_00_SOLVED":  (1, 2, 3, 4, 5, 6, 7, 8, 0),
    "TC_01_MOVE":    (1, 2, 3, 4, 5, 0, 7, 8, 6),
    "TC_02_MOVES":   (1, 2, 3, 4, 0, 5, 7, 8, 6),
    "TC_04_MOVES":   (1, 2, 3, 0, 4, 6, 7, 5, 8),
    "TC_08_MOVES":   (1, 3, 6, 4, 0, 2, 7, 5, 8),
    "TC_14_MOVES":   (3, 6, 0, 1, 4, 2, 7, 5, 8),
    "TC_20_MOVES":   (7, 2, 4, 5, 0, 6, 8, 3, 1),
    "TC_UNSOLVABLE": (1, 2, 3, 4, 5, 6, 8, 7, 0),
}


# =============================================================================
# 8. Interactive Tkinter Desktop Application
# =============================================================================

class _SpeedSliderProxy:
    """Compatibility proxy for legacy test and code accessing gui.speed_slider."""
    def __init__(self, gui):
        self._gui = gui

    def get(self):
        return self._gui._get_current_delay_ms()

    def set(self, val):
        self._gui._set_speed_preset(val)


class EightPuzzleGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("8-Puzzle Search Studio & Tree Visualizer")
        self.root.geometry("1340x880")
        self.root.minsize(1200, 780)

        self.BG_SIDEBAR = "#f8fafc"
        self.BG_CONTENT = "#ffffff"
        self.BORDER_COLOR = "#d2d2d7"
        self.DIVIDER_COLOR = "#e5e5ea"
        self.TEXT_MAIN = "#1d1d1f"
        self.TEXT_MUTED = "#475569"
        self.COLOR_ACCENT = "#007aff"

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
        self.hint_tile = None
        self.last_action_desc = "Initial Configuration"

        self.tree_max_depth = 3
        self.tree_solution_only = False
        self.selected_tree_node = None
        self.active_tab_index = 0
        self.last_search_res = None
        self.comparison_results = []

        self.agent = EightPuzzleAgent(algorithm="A*", heuristic="manhattan")

        # Configure ttk style so Comboboxes and Spinboxes always use dark readable text
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCombobox", foreground=self.TEXT_MAIN, fieldbackground="#ffffff", background="#ffffff")
        self.root.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.foreground", self.TEXT_MAIN)

        self.root.configure(bg=self.BG_SIDEBAR)
        self.speed_slider = _SpeedSliderProxy(self)
        self._init_smooth_scrolling()
        self._build_layout()
        self.render_board()
        self._update_tree_view()

    def _create_button(self, parent, text, command, width=10, primary=False):
        """
        Create a clickable button using tk.Label.
        Unlike tk.Button on macOS, tk.Label always honors both bg and fg colors
        across Windows, macOS, and Linux, preventing white-on-white text issues.
        """
        bg_col = self.COLOR_ACCENT if primary else "#e2e8f0"
        fg_col = "#ffffff" if primary else self.TEXT_MAIN

        btn = tk.Label(
            parent,
            text=text,
            width=width,
            font=("Helvetica", 10, "bold"),
            bg=bg_col,
            fg=fg_col,
            relief=tk.RAISED,
            bd=1,
            cursor="hand2",
            padx=6,
            pady=5,
        )
        btn._is_primary = primary

        def on_enter(event):
            if btn._is_primary:
                btn.configure(bg="#0062cc", fg="#ffffff")
            else:
                btn.configure(bg="#cbd5e1", fg=self.TEXT_MAIN)

        def on_leave(event):
            if btn._is_primary:
                btn.configure(bg=self.COLOR_ACCENT, fg="#ffffff")
            else:
                btn.configure(bg="#e2e8f0", fg=self.TEXT_MAIN)

        def on_click(event):
            command()

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        btn.bind("<Button-1>", on_click)
        return btn

    def _set_button_primary(self, btn, is_primary):
        """Update button colors to show active/inactive state."""
        btn._is_primary = is_primary
        if is_primary:
            btn.configure(bg=self.COLOR_ACCENT, fg="#ffffff")
        else:
            btn.configure(bg="#e2e8f0", fg=self.TEXT_MAIN)

    def _init_smooth_scrolling(self):
        """
        Setup high-performance, non-blocking scroll and trackpad handling.
        Eliminates lag, dropped frames, and stuttering when scrolling a full screen
        on macOS trackpads, Windows mousewheels, and Linux.
        """
        self._pending_scroll = {}  # {canvas: [dy, dx]}
        self._scroll_after_id = None

        # Bind to root window globally so scrolling works anywhere over the application,
        # whether hovering over buttons, labels, entries, or board tiles.
        self.root.bind_all("<MouseWheel>", self._on_global_mousewheel, add="+")
        self.root.bind_all("<Shift-MouseWheel>", self._on_global_shift_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_global_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_global_mousewheel, add="+")

        # Full-page scrolling (PageUp, PageDown)
        self.root.bind_all("<Prior>", lambda e: self._scroll_active_page(-1), add="+")
        self.root.bind_all("<Next>", lambda e: self._scroll_active_page(1), add="+")

    def _get_target_canvas_under_mouse(self, event=None):
        """Locate the scrollable canvas beneath the mouse pointer or return active canvas."""
        try:
            x = self.root.winfo_pointerx()
            y = self.root.winfo_pointery()
            widget = self.root.winfo_containing(x, y)
        except Exception:
            widget = None

        curr = widget
        while curr is not None:
            if curr in (getattr(self, "left_pane", None), getattr(self, "left_canvas", None), getattr(self, "left_content", None)):
                return getattr(self, "left_canvas", None)
            if curr in (getattr(self, "tree_canvas", None), getattr(self, "tab_tree_frame", None)):
                return getattr(self, "tree_canvas", None)
            if curr in (getattr(self, "path_canvas", None), getattr(self, "path_scroll_content", None), getattr(self, "tab_path_frame", None)):
                return getattr(self, "path_canvas", None)
            if curr in (getattr(self, "proc_table_canvas", None), getattr(self, "tab_process_frame", None), getattr(self, "proc_table_frame", None)):
                return getattr(self, "proc_table_canvas", None)
            if curr in (getattr(self, "theory_canvas", None), getattr(self, "tab_theory_frame", None)):
                return getattr(self, "theory_canvas", None)
            curr = getattr(curr, "master", None)

        if self.active_tab_index == 0 and hasattr(self, "tree_canvas"):
            return self.tree_canvas
        elif self.active_tab_index == 1 and hasattr(self, "path_canvas"):
            return self.path_canvas
        elif self.active_tab_index == 2 and hasattr(self, "proc_table_canvas"):
            return self.proc_table_canvas
        elif self.active_tab_index == 3 and hasattr(self, "theory_canvas"):
            return self.theory_canvas
        return getattr(self, "left_canvas", None)

    def _on_global_mousewheel(self, event):
        target = self._get_target_canvas_under_mouse(event)
        if not target:
            return

        dy = 0
        if getattr(event, "num", None) == 4:
            dy = -3
        elif getattr(event, "num", None) == 5:
            dy = 3
        elif hasattr(event, "delta") and event.delta:
            if sys.platform == "darwin":
                raw = event.delta
                if abs(raw) < 1.0:
                    dy = -1 if raw > 0 else 1
                else:
                    dy = int(max(-30, min(30, -1.0 * raw)))
            elif sys.platform.startswith("win"):
                dy = -int(event.delta / 120.0 * 3)
            else:
                dy = -1 if event.delta > 0 else 1

        if dy != 0:
            self._queue_smooth_scroll(target, dy, 0)

    def _on_global_shift_mousewheel(self, event):
        target = self._get_target_canvas_under_mouse(event)
        if not target or not hasattr(target, "xview_scroll"):
            return

        dx = 0
        if hasattr(event, "delta") and event.delta:
            if sys.platform == "darwin":
                dx = int(max(-30, min(30, -1.0 * event.delta)))
            elif sys.platform.startswith("win"):
                dx = -int(event.delta / 120.0 * 3)
            else:
                dx = -1 if event.delta > 0 else 1

        if dx != 0:
            self._queue_smooth_scroll(target, 0, dx)

    def _queue_smooth_scroll(self, target_canvas, dy, dx=0):
        if target_canvas not in self._pending_scroll:
            self._pending_scroll[target_canvas] = [0, 0]
        self._pending_scroll[target_canvas][0] += dy
        self._pending_scroll[target_canvas][1] += dx

        if self._scroll_after_id is None:
            self._scroll_after_id = self.root.after_idle(self._flush_smooth_scroll)

    def _flush_smooth_scroll(self):
        self._scroll_after_id = None
        for target, (dy, dx) in list(self._pending_scroll.items()):
            try:
                if dy != 0:
                    target.yview_scroll(dy, "units")
                if dx != 0 and hasattr(target, "xview_scroll"):
                    target.xview_scroll(dx, "units")
            except tk.TclError:
                pass
        self._pending_scroll.clear()

    def _scroll_active_page(self, direction):
        target = self._get_target_canvas_under_mouse()
        if target:
            try:
                target.yview_scroll(direction, "pages")
            except tk.TclError:
                pass

    def _bind_mousewheel(self, widget, target_canvas):
        """Compatibility hook; global dispatcher handles all scrollable surfaces."""
        pass

    def _build_layout(self):
        main_frame = tk.Frame(self.root, bg=self.BG_SIDEBAR)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left Panel: Board & Controls
        self.left_pane = tk.Frame(main_frame, bg=self.BG_SIDEBAR, width=470)
        self.left_pane.pack(side=tk.LEFT, fill=tk.Y)
        self.left_pane.pack_propagate(False)

        self.left_canvas = tk.Canvas(self.left_pane, bg=self.BG_SIDEBAR, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(self.left_pane, orient="vertical", command=self.left_canvas.yview)
        self.left_content = tk.Frame(self.left_canvas, bg=self.BG_SIDEBAR, padx=16, pady=12)
        left_content = self.left_content

        def update_left_scroll(event):
            self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))

        self.left_content.bind("<Configure>", update_left_scroll)
        canvas_window = self.left_canvas.create_window((0, 0), window=self.left_content, anchor="nw")
        self.left_canvas.configure(yscrollcommand=left_scrollbar.set)

        def resize_left_window(event):
            self.left_canvas.itemconfig(canvas_window, width=event.width)

        self.left_canvas.bind("<Configure>", resize_left_window)

        self.left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Header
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

        # Preset selector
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

        # Custom Board Input
        custom_box = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        custom_box.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            custom_box, text="Custom Board (9 digits 0-8, e.g. 7,2,4,5,0,6,8,3,1):",
            font=("Helvetica", 11, "bold"), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR
        ).pack(anchor=tk.W)

        custom_row = tk.Frame(custom_box, bg=self.BG_SIDEBAR)
        custom_row.pack(fill=tk.X, pady=(2, 0))

        self.custom_entry = tk.Entry(
            custom_row, font=("Helvetica", 12),
            bg="#ffffff", fg=self.TEXT_MAIN, insertbackground=self.TEXT_MAIN,
            relief=tk.SOLID, bd=1
        )
        self.custom_entry.insert(0, "1, 2, 3, 4, 5, 6, 7, 8, 0")
        self.custom_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6), ipady=3)
        self.custom_entry.bind("<Return>", lambda event: self.apply_custom_state())

        btn_apply_custom = self._create_button(custom_row, "Apply", self.apply_custom_state, width=8, primary=True)
        btn_apply_custom.pack(side=tk.RIGHT)

        # Scramble controls
        scramble_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        scramble_row.pack(fill=tk.X, pady=(0, 6))

        tk.Label(scramble_row, text="Scramble Steps:", font=("Helvetica", 11, "bold"), fg=self.TEXT_MAIN, bg=self.BG_SIDEBAR).pack(side=tk.LEFT)
        self.scramble_spin = tk.Spinbox(
            scramble_row, from_=1, to=100, width=5,
            font=("Helvetica", 12, "bold"), bg="#ffffff", fg=self.TEXT_MAIN,
            buttonbackground="#e2e8f0", bd=1, relief=tk.SOLID, justify=tk.CENTER
        )
        self.scramble_spin.delete(0, tk.END)
        self.scramble_spin.insert(0, "30")
        self.scramble_spin.pack(side=tk.RIGHT)

        btn_scramble = self._create_button(left_content, "Scramble Board", self.shuffle_puzzle, width=40)
        btn_scramble.pack(fill=tk.X, pady=(0, 10))

        tk.Frame(left_content, bg=self.DIVIDER_COLOR, height=1).pack(fill=tk.X, pady=(0, 10))

        # 3x3 Puzzle Canvas
        board_container = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        board_container.pack(fill=tk.X)

        self.board_canvas = tk.Canvas(board_container, width=274, height=274, bg=self.BG_SIDEBAR, highlightthickness=0)
        self.board_canvas.pack(anchor=tk.CENTER)
        self.board_canvas.bind("<Button-1>", self._on_board_click)
        self.board_canvas.bind("<Motion>", self._on_board_motion)
        self.board_canvas.bind("<Leave>", self._on_board_leave)

        # Step counters
        self.step_display_var = tk.StringVar(value="Step 0 of 0 moves")
        tk.Label(
            left_content, textvariable=self.step_display_var,
            font=("Helvetica", 14, "bold"), fg=self.COLOR_ACCENT, bg=self.BG_SIDEBAR
        ).pack(anchor=tk.CENTER, pady=(6, 1))

        self.action_display_var = tk.StringVar(value="Manual Moves: 0  |  Initial Configuration")
        tk.Label(
            left_content, textvariable=self.action_display_var,
            font=("Helvetica", 10), fg=self.TEXT_MUTED, bg=self.BG_SIDEBAR
        ).pack(anchor=tk.CENTER, pady=(0, 8))

        # Playback controls
        nav_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        nav_row.pack(anchor=tk.CENTER, pady=(0, 8))

        self.btn_first = self._create_button(nav_row, "|<", self.step_first, width=4)
        self.btn_first.pack(side=tk.LEFT, padx=2)

        self.btn_prev = self._create_button(nav_row, "< Prev", self.step_prev, width=7)
        self.btn_prev.pack(side=tk.LEFT, padx=2)

        self.btn_play = self._create_button(nav_row, "Play", self.toggle_play, width=8, primary=True)
        self.btn_play.pack(side=tk.LEFT, padx=2)

        self.btn_next = self._create_button(nav_row, "Next >", self.step_next, width=7)
        self.btn_next.pack(side=tk.LEFT, padx=2)

        self.btn_last = self._create_button(nav_row, ">|", self.step_last, width=4)
        self.btn_last.pack(side=tk.LEFT, padx=2)

        # Standard tk.Scale for Speed Control
        speed_box = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        speed_box.pack(fill=tk.X, pady=(0, 10))

        speed_header = tk.Frame(speed_box, bg=self.BG_SIDEBAR)
        speed_header.pack(fill=tk.X)

        tk.Label(
            speed_header, text="Playback Speed (Multiplier):", font=("Helvetica", 11, "bold"),
            fg=self.TEXT_MAIN, bg=self.BG_SIDEBAR
        ).pack(side=tk.LEFT)

        self.speed_display_var = tk.StringVar(value="1.0x (280ms)")
        tk.Label(
            speed_header, textvariable=self.speed_display_var,
            font=("Helvetica", 11, "bold"), fg=self.COLOR_ACCENT, bg=self.BG_SIDEBAR
        ).pack(side=tk.RIGHT)

        self.speed_scale = tk.Scale(
            speed_box,
            from_=0.5,
            to=4.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            bg=self.BG_SIDEBAR,
            fg=self.TEXT_MAIN,
            troughcolor="#cbd5e1",
            highlightthickness=0,
            command=self._on_speed_scale_changed,
        )
        self.speed_scale.set(1.0)
        self.speed_scale.pack(fill=tk.X, pady=(0, 4))

        presets_row = tk.Frame(speed_box, bg=self.BG_SIDEBAR)
        presets_row.pack(anchor=tk.CENTER)

        self.speed_presets = [0.5, 1.0, 2.0, 4.0]
        self.speed_preset_buttons = []
        for mult in self.speed_presets:
            def make_speed_cmd(m_val):
                def cmd():
                    self._set_speed_preset(m_val)
                return cmd

            btn = self._create_button(
                presets_row, f"{mult:.1f}x",
                make_speed_cmd(mult),
                width=6, primary=(mult == 1.0)
            )
            btn.pack(side=tk.LEFT, padx=3)
            self.speed_preset_buttons.append((btn, mult))

        tk.Frame(left_content, bg=self.DIVIDER_COLOR, height=1).pack(fill=tk.X, pady=(0, 8))

        # Algorithm and Heuristic selectors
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

        # Solve, Hint, and Reset to Goal buttons
        action_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        action_row.pack(fill=tk.X, pady=(0, 6))

        self.btn_solve_main = self._create_button(action_row, "Solve Board", self.solve_puzzle, width=12, primary=True)
        self.btn_solve_main.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_hint_main = self._create_button(action_row, "Hint", self.show_hint, width=7)
        self.btn_hint_main.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_reset_main = self._create_button(action_row, "Reset Goal", self.reset_to_goal, width=10)
        self.btn_reset_main.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Restart Current Puzzle & Compare All Algorithms buttons
        extra_action_row = tk.Frame(left_content, bg=self.BG_SIDEBAR)
        extra_action_row.pack(fill=tk.X, pady=(0, 10))

        self.btn_restart_puzzle = self._create_button(extra_action_row, "Restart Puzzle (|<)", self.restart_current_puzzle, width=16)
        self.btn_restart_puzzle.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_compare_all = self._create_button(extra_action_row, "Compare All Algos", self.compare_all_algorithms, width=16)
        self.btn_compare_all.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Performance metrics box
        metrics_card = tk.LabelFrame(
            left_content, text=" Search Performance Metrics ", font=("Helvetica", 11, "bold"),
            bg="#ffffff", fg=self.TEXT_MAIN, bd=1, relief=tk.SOLID, padx=10, pady=6
        )
        metrics_card.pack(fill=tk.X, pady=(0, 10))

        self.val_status = tk.StringVar(value="Ready")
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

        tk.Frame(main_frame, bg=self.BORDER_COLOR, width=1).pack(side=tk.LEFT, fill=tk.Y)

        # Right Panel: Tabs
        right_pane = tk.Frame(main_frame, bg=self.BG_CONTENT)
        right_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tab_bar = tk.Frame(right_pane, bg=self.BG_CONTENT, height=50, padx=16)
        tab_bar.pack(fill=tk.X)
        tab_bar.pack_propagate(False)

        self.tab_buttons = []
        tab_names = ["Search Tree", "Solution Path", "Search Process", "Algorithm Theory"]

        tabs_inner = tk.Frame(tab_bar, bg=self.BG_CONTENT)
        tabs_inner.pack(side=tk.LEFT, pady=8)

        for i in range(len(tab_names)):
            name = tab_names[i]
            def make_tab_cmd(tab_idx):
                def cmd():
                    self._switch_tab(tab_idx)
                return cmd

            btn = self._create_button(
                tabs_inner, name, make_tab_cmd(i),
                width=16, primary=(i == 0)
            )
            btn.pack(side=tk.LEFT, padx=(0, 6))
            self.tab_buttons.append(btn)

        tk.Frame(right_pane, bg=self.DIVIDER_COLOR, height=1).pack(fill=tk.X)

        self.tab_container = tk.Frame(right_pane, bg=self.BG_CONTENT)
        self.tab_container.pack(fill=tk.BOTH, expand=True)

        self.tab_tree_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT)
        self._build_tree_tab_content()

        self.tab_path_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT)
        self._build_path_tab_content()

        self.tab_process_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT, padx=20, pady=12)
        self._build_process_tab_content()

        self.tab_theory_frame = tk.Frame(self.tab_container, bg=self.BG_CONTENT, padx=20, pady=16)
        self._build_theory_tab_content()

        self._switch_tab(0)

    def _build_tree_tab_content(self):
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

        tree_toolbar = tk.Frame(self.tab_tree_frame, bg=self.BG_CONTENT, padx=16)
        tree_toolbar.pack(fill=tk.X, pady=(0, 6))

        tk.Label(tree_toolbar, text="Tree Depth:", font=("Helvetica", 11, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=(0, 4))
        self.tree_depth_spin = tk.Spinbox(
            tree_toolbar, from_=1, to=25, width=4,
            font=("Helvetica", 11, "bold"), bg="#ffffff", fg=self.TEXT_MAIN,
            buttonbackground="#e2e8f0", justify=tk.CENTER, command=self._on_tree_depth_changed
        )
        self.tree_depth_spin.delete(0, tk.END)
        self.tree_depth_spin.insert(0, "3")
        self.tree_depth_spin.pack(side=tk.LEFT, padx=(0, 12))
        self.tree_depth_spin.bind("<Return>", lambda event: self._on_tree_depth_changed())
        self.tree_depth_spin.bind("<FocusOut>", lambda event: self._on_tree_depth_changed())

        self.btn_focus_all = self._create_button(tree_toolbar, "All Branches", self._toggle_tree_view_all, width=14, primary=True)
        self.btn_focus_all.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_focus_sol = self._create_button(tree_toolbar, "Solution Path Only", self._toggle_tree_view_sol, width=16)
        self.btn_focus_sol.pack(side=tk.LEFT, padx=(0, 16))

        legend_frame = tk.Frame(tree_toolbar, bg=self.BG_CONTENT)
        legend_frame.pack(side=tk.RIGHT)
        tk.Label(legend_frame, text="Explored Node", font=("Helvetica", 10), fg="#15803d", bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=4)
        tk.Label(legend_frame, text="Solution Path", font=("Helvetica", 10, "bold"), fg="#b45309", bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=4)
        tk.Label(legend_frame, text="Current / Selected", font=("Helvetica", 10, "bold"), fg="#0284c7", bg=self.BG_CONTENT).pack(side=tk.LEFT, padx=4)

        tree_cv_box = tk.Frame(self.tab_tree_frame, bg=self.BG_CONTENT)
        tree_cv_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 6))

        self.tree_canvas = tk.Canvas(tree_cv_box, bg="#fafafa", highlightthickness=1, highlightbackground=self.DIVIDER_COLOR)
        tree_sb_y = ttk.Scrollbar(tree_cv_box, orient="vertical", command=self.tree_canvas.yview)
        tree_sb_x = ttk.Scrollbar(tree_cv_box, orient="horizontal", command=self.tree_canvas.xview)

        self.tree_canvas.configure(xscrollcommand=tree_sb_x.set, yscrollcommand=tree_sb_y.set)
        tree_sb_y.pack(side=tk.RIGHT, fill=tk.Y)
        tree_sb_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._bind_mousewheel(self.tree_canvas, self.tree_canvas)

        tree_info_bar = tk.Frame(self.tab_tree_frame, bg="#f1f5f9", padx=16, pady=6)
        tree_info_bar.pack(fill=tk.X)
        self.tree_node_info_var = tk.StringVar(value="Click any mini board in the tree to inspect state details and sync with left board.")
        tk.Label(
            tree_info_bar, textvariable=self.tree_node_info_var,
            font=("Helvetica", 11), fg=self.TEXT_MAIN, bg="#f1f5f9"
        ).pack(side=tk.LEFT)

    def _build_path_tab_content(self):
        path_box = tk.Frame(self.tab_path_frame, bg=self.BG_CONTENT)
        path_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        self.path_canvas = tk.Canvas(path_box, bg=self.BG_CONTENT, highlightthickness=0)
        path_sb = ttk.Scrollbar(path_box, orient="vertical", command=self.path_canvas.yview)
        self.path_scroll_content = tk.Frame(self.path_canvas, bg=self.BG_CONTENT)

        def update_path_scroll(event):
            self.path_canvas.configure(scrollregion=self.path_canvas.bbox("all"))

        self.path_scroll_content.bind("<Configure>", update_path_scroll)
        self.path_window_id = self.path_canvas.create_window((0, 0), window=self.path_scroll_content, anchor="nw")
        self.path_canvas.configure(yscrollcommand=path_sb.set)

        def resize_path_window(event):
            self.path_canvas.itemconfig(self.path_window_id, width=event.width)

        self.path_canvas.bind("<Configure>", resize_path_window)

        self.path_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        path_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._bind_mousewheel(path_box, self.path_canvas)

    def _build_process_tab_content(self):
        proc = self.tab_process_frame

        top_bar = tk.Frame(proc, bg=self.BG_CONTENT)
        top_bar.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            top_bar, text="Search Engine Exploration & Algorithm Comparison",
            font=("Helvetica", 15, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT
        ).pack(side=tk.LEFT)

        btn_cmp = self._create_button(
            top_bar, "Compare All Algorithms on Current Board",
            self.compare_all_algorithms, width=32, primary=True
        )
        btn_cmp.pack(side=tk.RIGHT)

        cards_box = tk.Frame(proc, bg=self.BG_CONTENT)
        cards_box.pack(fill=tk.X, pady=(0, 10))

        self.proc_expanded_var = tk.StringVar(value="0")
        self.proc_generated_var = tk.StringVar(value="0")
        self.proc_frontier_var = tk.StringVar(value="0")
        self.proc_branching_var = tk.StringVar(value="0.0")

        self._create_stat_badge(cards_box, "Nodes Expanded (Closed)", self.proc_expanded_var, "#0284c7")
        self._create_stat_badge(cards_box, "Nodes Generated (Successors)", self.proc_generated_var, "#16a34a")
        self._create_stat_badge(cards_box, "Peak Frontier (RAM Queue)", self.proc_frontier_var, "#f59e0b")
        self._create_stat_badge(cards_box, "Effective Branching (Gen/Exp)", self.proc_branching_var, "#7c3aed")

        # Algorithm comparison table container
        tk.Label(
            proc, text="Algorithm & Heuristic Dominance Comparison (Current Initial Board)",
            font=("Helvetica", 12, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT
        ).pack(anchor=tk.W, pady=(2, 4))

        self.compare_table_frame = tk.Frame(proc, bg="#f8fafc", bd=1, relief=tk.SOLID)
        self.compare_table_frame.pack(fill=tk.X, pady=(0, 10))

        # Step-by-step cost table container
        tk.Label(
            proc, text="Solution Path Cost Breakdown (Step-by-Step g, h, f)",
            font=("Helvetica", 12, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT
        ).pack(anchor=tk.W, pady=(2, 4))

        self.proc_table_frame = tk.Frame(proc, bg="#f8fafc", bd=1, relief=tk.SOLID)
        self.proc_table_frame.pack(fill=tk.BOTH, expand=True)

    def _create_stat_badge(self, parent, label, var, color):
        card = tk.Frame(parent, bg="#f8fafc", bd=1, relief=tk.SOLID, padx=12, pady=8)
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        tk.Label(card, text=label, font=("Helvetica", 10), fg=self.TEXT_MUTED, bg="#f8fafc").pack(anchor=tk.W)
        tk.Label(card, textvariable=var, font=("Helvetica", 15, "bold"), fg=color, bg="#f8fafc").pack(anchor=tk.W, pady=(2, 0))

    def _build_theory_tab_content(self):
        th = self.tab_theory_frame
        tk.Label(th, text="Classical AI Search Algorithms & Theoretical Foundations", font=("Helvetica", 16, "bold"), fg=self.TEXT_MAIN, bg=self.BG_CONTENT).pack(anchor=tk.W, pady=(0, 8))

        th_cv = tk.Canvas(th, bg=self.BG_CONTENT, highlightthickness=0)
        self.theory_canvas = th_cv
        th_sb = ttk.Scrollbar(th, orient="vertical", command=th_cv.yview)
        th_content = tk.Frame(th_cv, bg=self.BG_CONTENT)

        def update_th_scroll(event):
            th_cv.configure(scrollregion=th_cv.bbox("all"))

        th_content.bind("<Configure>", update_th_scroll)
        th_win = th_cv.create_window((0, 0), window=th_content, anchor="nw")
        th_cv.configure(yscrollcommand=th_sb.set)

        def resize_th_window(event):
            th_cv.itemconfig(th_win, width=event.width)

        th_cv.bind("<Configure>", resize_th_window)

        th_cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        th_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._bind_mousewheel(th, th_cv)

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
        for i in range(len(self.tab_buttons)):
            btn = self.tab_buttons[i]
            self._set_button_primary(btn, i == index)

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

    def render_board(self):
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
            is_hint = (val != 0 and val == self.hint_tile)

            if val == 0:
                self.board_canvas.create_rectangle(x1, y1, x2, y2, fill="#f1f5f9", outline="#cbd5e1", width=1.5)
                self.board_canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=".", fill="#94a3b8", font=("Helvetica", 24, "bold"))
            else:
                fill_color = "#ffffff"
                border_color = "#d1d5db"
                border_width = 1.0

                if is_hint:
                    fill_color = "#fef3c7"
                    border_color = "#d97706"
                    border_width = 2.5
                elif is_movable and i == self.hovered_pos:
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

                self.board_canvas.create_rectangle(x1 + 1, y1 + 2, x2 + 1, y2 + 2, fill="#e2e8f0", outline="")
                self.board_canvas.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline=border_color, width=border_width)

                self.board_canvas.create_text(
                    (x1 + x2) / 2, (y1 + y2) / 2,
                    text=str(val), fill=self.TEXT_MAIN, font=("Helvetica", 26, "bold")
                )

                if is_hint:
                    self.board_canvas.create_text((x1 + x2) / 2, y2 - 12, text="HINT", fill="#b45309", font=("Helvetica", 8, "bold"))
                elif is_goal:
                    self.board_canvas.create_oval(x2 - 14, y1 + 8, x2 - 8, y1 + 14, fill="#16a34a", outline="")

        total_steps = max(0, len(self.solution_path) - 1)
        self.step_display_var.set(f"Step {self.step_index} of {total_steps} moves")

        if 0 < self.step_index <= len(self.solution_actions):
            prev_s = self.solution_path[self.step_index - 1]
            curr_s = self.solution_path[self.step_index]
            act = self.solution_actions[self.step_index - 1]
            move_desc = f"Move: {describe_move(prev_s, curr_s, act)}"
        else:
            move_desc = self.last_action_desc

        self.action_display_var.set(f"Manual Moves: {self.manual_moves}  |  {move_desc}")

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
        zero_idx = self.current_state.index(0)
        zr = zero_idx // 3
        zc = zero_idx % 3
        pr = pos // 3
        pc = pos % 3

        if abs(zr - pr) + abs(zc - pc) == 1:
            prev_state = self.current_state
            st = list(self.current_state)
            moved_val = st[pos]
            st[zero_idx] = moved_val
            st[pos] = 0
            self.current_state = tuple(st)

            # Determine which blank action occurred
            d_row = pr - zr
            d_col = pc - zc
            action_taken = None
            for act, (dr, dc) in ACTION_DELTAS.items():
                if dr == d_row and dc == d_col:
                    action_taken = act
                    break

            self.last_action_desc = f"Move: {describe_move(prev_state, self.current_state, action_taken)}"
            self.last_moved_tile = moved_val
            self.hint_tile = None
            self.manual_moves += 1
            self.solution_path = []
            self.solution_actions = []
            self.step_index = 0
            self.selected_tree_node = None
            self._reset_metrics_display()

            # Check if the player manually solved the puzzle
            if self.current_state == GOAL_STATE:
                congrats_msg = f"Congratulations! Solved in {self.manual_moves} manual moves!"
                self.val_status.set(congrats_msg)
                self.last_action_desc = congrats_msg
                self.render_board()
                self._update_tree_view()
                messagebox.showinfo("Puzzle Solved!", congrats_msg)
            else:
                self.val_status.set("Manual Move Recorded")
                self.render_board()
                self._update_tree_view()

    def apply_custom_state(self):
        """Parse and validate the user's custom 9-number board input."""
        self.stop_animation()
        raw_text = self.custom_entry.get().strip()

        cleaned = raw_text.replace(",", " ").replace(";", " ")
        parts = cleaned.split()

        if len(parts) == 1 and len(parts[0]) == 9 and parts[0].isdigit():
            parts = list(parts[0])

        numbers = []
        for p in parts:
            try:
                numbers.append(int(p))
            except ValueError:
                messagebox.showerror(
                    "Invalid Input",
                    "Please enter 9 numbers from 0 to 8 separated by spaces or commas (e.g. 7,2,4,5,0,6,8,3,1)."
                )
                return

        state_tuple = tuple(numbers)
        if not is_valid_state(state_tuple):
            messagebox.showerror(
                "Invalid Board State",
                "The input must contain each number from 0 to 8 exactly once (0 represents the blank space)."
            )
            return

        self.current_state = state_tuple
        self.initial_state = state_tuple
        self.solution_path = []
        self.solution_actions = []
        self.comparison_results = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self.last_action_desc = "Custom Configuration Loaded"
        self._reset_metrics_display()

        if not is_solvable(state_tuple):
            inv = count_inversions(state_tuple)
            self.val_status.set(f"Custom State (Unsolvable: {inv} Inversions)")
            messagebox.showwarning(
                "Unsolvable State Warning",
                f"This custom board has {inv} inversions (odd parity) and cannot reach the standard goal state."
            )
        else:
            self.val_status.set("Custom State Loaded")

        self.render_board()
        self._update_tree_view()

    def show_hint(self):
        """Highlight the next best tile to move using agent.get_action()."""
        self.stop_animation()
        if self.current_state == GOAL_STATE:
            messagebox.showinfo("Hint", "The puzzle is already solved!")
            return

        if not is_solvable(self.current_state):
            messagebox.showerror("Hint", "This board is unsolvable (odd inversion parity).")
            return

        self._sync_agent_settings()
        action = self.agent.get_action(self.current_state)
        if action is None:
            return

        zero_idx = self.current_state.index(0)
        zr = zero_idx // 3
        zc = zero_idx % 3
        dr, dc = ACTION_DELTAS[action]
        target_idx = (zr + dr) * 3 + (zc + dc)
        tile_to_move = self.current_state[target_idx]
        tile_dir = OPPOSITE_DIRECTIONS[action]

        self.hint_tile = tile_to_move
        self.last_action_desc = f"Hint: Move Tile {tile_to_move} {tile_dir} (Blank {action})"
        self.val_status.set(f"Hint: Slide Tile {tile_to_move} {tile_dir}")
        self.render_board()

    def compare_all_algorithms(self):
        """Run BFS, Greedy, and A* (h1, h2, h3) on the current board and display a comparison table."""
        self.stop_animation()
        target_state = self.initial_state if self.solution_path else self.current_state

        if not is_solvable(target_state):
            messagebox.showerror(
                "Unsolvable Configuration",
                "Cannot compare algorithms because the current board is unsolvable (odd inversion parity)."
            )
            return

        configs = [
            ("A* Search", "Linear Conflict (h3)", astar_search, linear_conflict),
            ("A* Search", "Manhattan Dist (h2)", astar_search, manhattan_distance),
            ("A* Search", "Misplaced Tiles (h1)", astar_search, misplaced_tiles),
            ("Greedy Best-First", "Manhattan Dist (h2)", greedy_best_first_search, manhattan_distance),
            ("Breadth-First (BFS)", "Uninformed (None)", breadth_first_search, None),
        ]

        results = []
        for algo_label, heur_label, fn, heur in configs:
            if heur is not None:
                res = fn(target_state, heur)
            else:
                res = fn(target_state)
            results.append((algo_label, heur_label, res))

        self.comparison_results = results
        self.val_status.set("Algorithm Comparison Complete")

        # Switch to Search Process tab so the user immediately sees the comparison table
        self._switch_tab(2)

    def restart_current_puzzle(self):
        """Restore the board to initial_state (the start of the current puzzle) without resetting to GOAL_STATE."""
        self.stop_animation()
        self.current_state = self.initial_state
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self.last_action_desc = "Restarted Current Puzzle"
        self.val_status.set("Restarted to Initial State")
        self._sync_active_views()

    def _on_preset_selected(self, event=None):
        key = self.preset_combo_var.get()
        self.stop_animation()
        self.current_state = PRESET_TEST_CASES[key]
        self.initial_state = self.current_state
        self.custom_entry.delete(0, tk.END)
        self.custom_entry.insert(0, ", ".join(str(x) for x in self.current_state))
        self.solution_path = []
        self.solution_actions = []
        self.comparison_results = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self.last_action_desc = "Initial Configuration"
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
            all_next = get_successors(state)
            candidates = []
            for _, next_s, _ in all_next:
                if next_s != prev_state:
                    candidates.append(next_s)
            if len(candidates) == 0:
                for _, next_s, _ in all_next:
                    candidates.append(next_s)

            chosen = random.choice(candidates)
            prev_state = state
            state = chosen

        self.current_state = state
        self.initial_state = state
        self.custom_entry.delete(0, tk.END)
        self.custom_entry.insert(0, ", ".join(str(x) for x in self.current_state))
        self.solution_path = []
        self.solution_actions = []
        self.comparison_results = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self.last_action_desc = "Scrambled Configuration"
        self._reset_metrics_display()
        self.val_status.set(f"Scrambled via {steps} Random Moves")
        self.render_board()
        self._update_tree_view()

    def reset_to_goal(self):
        self.stop_animation()
        self.current_state = GOAL_STATE
        self.initial_state = GOAL_STATE
        self.custom_entry.delete(0, tk.END)
        self.custom_entry.insert(0, "1, 2, 3, 4, 5, 6, 7, 8, 0")
        self.solution_path = []
        self.solution_actions = []
        self.comparison_results = []
        self.step_index = 0
        self.manual_moves = 0
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self.last_action_desc = "Initial Configuration"
        self._reset_metrics_display()
        self.val_status.set("Reset to Canonical Goal State")
        self.render_board()
        self._update_tree_view()

    def _sync_agent_settings(self):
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
        return algo, heur_key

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

        algo, _ = self._sync_agent_settings()
        self.initial_state = self.current_state
        res = self.agent.solve(self.current_state)
        self.last_search_res = res

        if not res.success:
            messagebox.showerror("Search Execution", f"Search completed with status: {res.status}")
            return

        self.solution_path = res.path
        self.solution_actions = res.actions
        self.step_index = 0
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self.last_action_desc = "Initial Configuration"

        # If currently viewing "Solution Path Only" in the tree, auto-adjust depth so the full path is visible
        if self.tree_solution_only and len(self.solution_actions) > self.tree_max_depth:
            new_depth = min(25, max(3, len(self.solution_actions)))
            self.tree_max_depth = new_depth
            self.tree_depth_spin.delete(0, tk.END)
            self.tree_depth_spin.insert(0, str(new_depth))

        if algo in ("A*", "BFS"):
            is_opt = "Optimal Path"
        else:
            is_opt = "Non-Optimal Detour"

        self.val_status.set(f"SUCCESS ({is_opt})")
        self.val_moves.set(f"{len(res.actions)} moves")
        self.val_expanded.set(f"{res.expanded_nodes:,} nodes")
        self.val_generated.set(f"{res.generated_nodes:,} nodes")
        self.val_frontier.set(f"{res.peak_frontier:,} states")
        self.val_runtime.set(f"{res.runtime_seconds * 1000:.2f} ms")
        self.val_memory.set(f"{res.peak_memory_kb:.2f} KB")

        self._sync_active_views()

    def _on_tree_depth_changed(self):
        try:
            d = int(self.tree_depth_spin.get())
        except ValueError:
            d = 3

        # Allow deeper trees when only drawing the single solution branch
        max_limit = 25 if self.tree_solution_only else 5
        if d < 1:
            d = 1
        elif d > max_limit:
            d = max_limit

        self.tree_max_depth = d
        self.tree_depth_spin.delete(0, tk.END)
        self.tree_depth_spin.insert(0, str(d))
        self._update_tree_view()

    def _toggle_tree_view_all(self):
        self.tree_solution_only = False
        self._set_button_primary(self.btn_focus_all, True)
        self._set_button_primary(self.btn_focus_sol, False)
        if self.tree_max_depth > 4:
            self.tree_max_depth = 3
            self.tree_depth_spin.delete(0, tk.END)
            self.tree_depth_spin.insert(0, "3")
        self._update_tree_view()

    def _toggle_tree_view_sol(self):
        self.tree_solution_only = True
        self._set_button_primary(self.btn_focus_all, False)
        self._set_button_primary(self.btn_focus_sol, True)
        if self.solution_path:
            needed_depth = min(25, max(3, len(self.solution_path) - 1))
            self.tree_max_depth = needed_depth
            self.tree_depth_spin.delete(0, tk.END)
            self.tree_depth_spin.insert(0, str(needed_depth))
        self._update_tree_view()

    def _get_selected_heuristic_fn(self):
        heur_fn = manhattan_distance
        if "Misplaced" in self.heur_var.get():
            heur_fn = misplaced_tiles
        elif "Linear" in self.heur_var.get():
            heur_fn = linear_conflict
        return heur_fn

    def _update_tree_view(self):
        self.tree_canvas.delete("all")
        heur_fn = self._get_selected_heuristic_fn()

        root = build_search_tree(
            self.initial_state,
            max_depth=self.tree_max_depth,
            heuristic_fn=heur_fn,
            solution_path=self.solution_path,
            only_solution_branch=self.tree_solution_only
        )

        w, h = layout_tree(root, node_w=48, node_h=48, h_gap=20, v_gap=52)
        total_w = max(800, w + 60)
        total_h = max(500, h + 80)
        self.tree_canvas.configure(scrollregion=(0, 0, total_w, total_h))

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
                short_act = child.action[:2] if child.action else ""
                self.tree_canvas.create_text(mx, my, text=short_act, fill="#475569", font=("Helvetica", 7, "bold"))
                draw_edges(child)

        draw_edges(root)

        active_tree_node = [None]

        def draw_nodes(node):
            # Highlight node if it matches current_state (during playback/stepping) or selected_tree_node
            is_current_board = (node.state == self.current_state)
            is_clicked_node = (self.selected_tree_node is not None and node.state == self.selected_tree_node.state)
            is_highlighted = is_current_board or is_clicked_node

            if is_highlighted:
                active_tree_node[0] = node
                self.tree_canvas.create_rectangle(node.x - 4, node.y - 4, node.x + 52, node.y + 52, fill="#e0f2fe", outline="#007aff", width=3.0)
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
                    tile_bg = "#0284c7" if is_highlighted else "#16a34a"
                    self.tree_canvas.create_rectangle(cx1, cy1, cx2, cy2, fill=tile_bg, outline="#14532d", width=0.8)
                    self.tree_canvas.create_text((cx1 + cx2) / 2, (cy1 + cy2) / 2, text=str(val), fill="#ffffff", font=("Helvetica", 8, "bold"))
                else:
                    self.tree_canvas.create_rectangle(cx1, cy1, cx2, cy2, fill="#0f5132", outline="#14532d", width=0.8)

            cost_str = f"f={node.f} (g={node.g},h={node.h})"
            cost_fg = "#007aff" if is_highlighted else "#475569"
            cost_font = ("Helvetica", 7, "bold") if is_highlighted else ("Helvetica", 7)
            self.tree_canvas.create_text(node.x + 24, node.y + 58, text=cost_str, fill=cost_fg, font=cost_font)

            tag = f"node_{id(node)}"
            self.tree_canvas.create_rectangle(node.x - 2, node.y - 2, node.x + 50, node.y + 50, fill="", outline="", tags=tag)

            def make_node_click(target_node):
                def on_click(event):
                    self._on_tree_node_clicked(target_node)
                return on_click

            self.tree_canvas.tag_bind(tag, "<Button-1>", make_node_click(node))

            for child in node.children:
                draw_nodes(child)

        draw_nodes(root)

        # Update bottom info bar and auto-scroll to keep the active node visible during playback
        if active_tree_node[0] is not None:
            n = active_tree_node[0]
            sol_tag = " [Solution Path]" if n.is_solution else ""
            if n.action and n.parent_state:
                act_tag = f"via {describe_move(n.parent_state, n.state, n.action)}"
            else:
                act_tag = "Root State"
            self.tree_node_info_var.set(
                f"Active Tree Node: Depth g={n.g} | Heuristic h={n.h} | Priority f={n.f} | {act_tag}{sol_tag}"
            )
            if total_h > 0:
                target_y = max(0.0, min(1.0, (n.y - 120.0) / float(total_h)))
                self.tree_canvas.yview_moveto(target_y)
        elif self.solution_path and self.step_index > self.tree_max_depth:
            self.tree_node_info_var.set(
                f"Current step ({self.step_index}) is deeper than Tree Depth ({self.tree_max_depth}). "
                f"Increase Tree Depth or click 'Solution Path Only' to see deeper nodes."
            )

    def _on_tree_node_clicked(self, node):
        self.stop_animation()
        self.selected_tree_node = node
        self.current_state = node.state
        self.hint_tile = None
        if self.solution_path and node.state in self.solution_path:
            self.step_index = self.solution_path.index(node.state)
        self.render_board()
        self._update_tree_view()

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

        for i in range(len(self.solution_path)):
            state = self.solution_path[i]
            is_active = (i == self.step_index)
            card_bg = "#f0f7ff" if is_active else "#f8fafc"
            card = tk.Frame(
                self.path_scroll_content,
                bg=card_bg,
                bd=1, relief=tk.SOLID, padx=12, pady=8
            )
            card.pack(fill=tk.X, pady=3)

            badge_text = f"Step {i}" if i > 0 else "Start"
            badge_bg = self.COLOR_ACCENT if is_active else "#e2e8f0"
            badge_fg = "#ffffff" if is_active else self.TEXT_MAIN
            tk.Label(card, text=badge_text, font=("Helvetica", 11, "bold"), fg=badge_fg, bg=badge_bg, padx=8, pady=2).pack(side=tk.LEFT, padx=(0, 12))

            if i > 0:
                move_str = describe_move(self.solution_path[i - 1], state, self.solution_actions[i - 1])
            else:
                move_str = "Initial Configuration"

            desc_text = f"{move_str}  (Cost g = {i})"
            font_style = ("Helvetica", 11, "bold") if is_active else ("Helvetica", 11, "normal")
            tk.Label(card, text=desc_text, font=font_style, fg=self.TEXT_MAIN, bg=card_bg).pack(side=tk.LEFT)

            def make_jump_cmd(step_idx):
                def cmd():
                    self._jump_to_step(step_idx)
                return cmd

            btn_label = "Current" if is_active else "Jump Here"
            btn_jump = self._create_button(
                card, btn_label,
                make_jump_cmd(i),
                width=10, primary=is_active
            )
            btn_jump.pack(side=tk.RIGHT)

            mini_cv = tk.Canvas(card, width=36, height=36, bg=card_bg, highlightthickness=0)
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
        self.selected_tree_node = None
        self.last_moved_tile = None
        self.hint_tile = None
        self._sync_active_views()

    def _update_process_view(self):
        # 1. Populate Comparison Table
        for w in self.compare_table_frame.winfo_children():
            w.destroy()

        if not self.comparison_results:
            tk.Label(
                self.compare_table_frame,
                text="Click 'Compare All Algos' (left panel or top right) to benchmark BFS, Greedy, and A* (h1, h2, h3) side-by-side.",
                font=("Helvetica", 10), fg=self.TEXT_MUTED, bg="#f8fafc", pady=10
            ).pack()
        else:
            cmp_hdr = tk.Frame(self.compare_table_frame, bg="#e2e8f0")
            cmp_hdr.pack(fill=tk.X)
            cmp_cols = [
                ("Algorithm", 18),
                ("Heuristic", 20),
                ("Optimal?", 10),
                ("Moves", 8),
                ("Expanded", 12),
                ("Generated", 12),
                ("Time (ms)", 12),
            ]
            for c_name, w in cmp_cols:
                tk.Label(cmp_hdr, text=c_name, font=("Helvetica", 10, "bold"), fg=self.TEXT_MAIN, bg="#e2e8f0", width=w).pack(side=tk.LEFT, padx=2, pady=3)

            for r_idx in range(len(self.comparison_results)):
                algo_label, heur_label, r_obj = self.comparison_results[r_idx]
                row_bg = "#ffffff" if r_idx % 2 == 0 else "#f8fafc"
                row = tk.Frame(self.compare_table_frame, bg=row_bg)
                row.pack(fill=tk.X)

                opt_str = "Yes" if "A*" in algo_label or "BFS" in algo_label else "No"
                moves_s = str(len(r_obj.actions)) if r_obj.success else "-"
                exp_s = f"{r_obj.expanded_nodes:,}"
                gen_s = f"{r_obj.generated_nodes:,}"
                time_s = f"{r_obj.runtime_seconds * 1000:.2f}"

                tk.Label(row, text=algo_label, font=("Helvetica", 10, "bold"), fg=self.TEXT_MAIN, width=18, bg=row_bg).pack(side=tk.LEFT, padx=2, pady=2)
                tk.Label(row, text=heur_label, font=("Helvetica", 10), fg=self.TEXT_MAIN, width=20, bg=row_bg).pack(side=tk.LEFT, padx=2)
                tk.Label(row, text=opt_str, font=("Helvetica", 10), fg="#15803d" if opt_str == "Yes" else "#b45309", width=10, bg=row_bg).pack(side=tk.LEFT, padx=2)
                tk.Label(row, text=moves_s, font=("Helvetica", 10, "bold"), fg=self.COLOR_ACCENT, width=8, bg=row_bg).pack(side=tk.LEFT, padx=2)
                tk.Label(row, text=exp_s, font=("Helvetica", 10), fg=self.TEXT_MAIN, width=12, bg=row_bg).pack(side=tk.LEFT, padx=2)
                tk.Label(row, text=gen_s, font=("Helvetica", 10), fg=self.TEXT_MAIN, width=12, bg=row_bg).pack(side=tk.LEFT, padx=2)
                tk.Label(row, text=time_s, font=("Helvetica", 10), fg=self.TEXT_MAIN, width=12, bg=row_bg).pack(side=tk.LEFT, padx=2)

        # 2. Populate Step-by-Step Solution Cost Breakdown Table
        for w in self.proc_table_frame.winfo_children():
            w.destroy()

        if not self.last_search_res or not self.solution_path:
            tk.Label(
                self.proc_table_frame,
                text="No single search execution recorded yet. Click 'Solve Board' to inspect the step-by-step cost breakdown.",
                font=("Helvetica", 11), fg=self.TEXT_MUTED, bg="#f8fafc", pady=20
            ).pack()
            return

        res = self.last_search_res
        self.proc_expanded_var.set(f"{res.expanded_nodes:,}")
        self.proc_generated_var.set(f"{res.generated_nodes:,}")
        self.proc_frontier_var.set(f"{res.peak_frontier:,}")
        b_eff = res.generated_nodes / max(1, res.expanded_nodes)
        self.proc_branching_var.set(f"{b_eff:.2f}")

        hdr = tk.Frame(self.proc_table_frame, bg="#e2e8f0")
        hdr.pack(fill=tk.X)
        columns = [
            ("Step", 6),
            ("Action Details", 24),
            ("Cost g(n)", 10),
            ("Heuristic h(n)", 12),
            ("Total f(n)", 10),
            ("Board State", 26),
        ]
        for col_name, w in columns:
            tk.Label(hdr, text=col_name, font=("Helvetica", 10, "bold"), fg=self.TEXT_MAIN, bg="#e2e8f0", width=w).pack(side=tk.LEFT, padx=2, pady=4)

        heur_fn = self._get_selected_heuristic_fn()
        is_bfs = "BFS" in self.algo_var.get()
        is_greedy = "Greedy" in self.algo_var.get()

        # Scrollable list for all steps in the solution path
        table_cv = tk.Canvas(self.proc_table_frame, bg="#f8fafc", highlightthickness=0)
        self.proc_table_canvas = table_cv
        table_sb = ttk.Scrollbar(self.proc_table_frame, orient="vertical", command=table_cv.yview)
        rows_container = tk.Frame(table_cv, bg="#f8fafc")

        def update_table_scroll(event):
            table_cv.configure(scrollregion=table_cv.bbox("all"))

        rows_container.bind("<Configure>", update_table_scroll)
        win_id = table_cv.create_window((0, 0), window=rows_container, anchor="nw")
        table_cv.configure(yscrollcommand=table_sb.set)

        def resize_table_win(event):
            table_cv.itemconfig(win_id, width=event.width)

        table_cv.bind("<Configure>", resize_table_win)
        table_cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        table_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._bind_mousewheel(self.proc_table_frame, table_cv)

        for step_idx in range(len(self.solution_path)):
            st = self.solution_path[step_idx]
            row_bg = "#ffffff" if step_idx % 2 == 0 else "#f8fafc"
            row = tk.Frame(rows_container, bg=row_bg)
            row.pack(fill=tk.X)

            if step_idx == 0:
                act_str = "Start State"
            else:
                act_str = describe_move(self.solution_path[step_idx - 1], st, self.solution_actions[step_idx - 1])

            g_val = step_idx
            if is_bfs:
                h_str = "0 (Uninformed)"
                f_str = str(g_val)
            else:
                h_val = heur_fn(st)
                h_str = str(h_val)
                f_val = h_val if is_greedy else (g_val + h_val)
                f_str = str(f_val)

            tk.Label(row, text=f"#{step_idx}", font=("Helvetica", 10), fg=self.TEXT_MAIN, width=6, bg=row_bg).pack(side=tk.LEFT, padx=2, pady=3)
            tk.Label(row, text=act_str, font=("Helvetica", 10), fg=self.TEXT_MAIN, width=24, bg=row_bg).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(g_val), font=("Helvetica", 10), fg=self.TEXT_MAIN, width=10, bg=row_bg).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=h_str, font=("Helvetica", 10), fg=self.TEXT_MAIN, width=12, bg=row_bg).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=f_str, font=("Helvetica", 10, "bold"), fg=self.COLOR_ACCENT, width=10, bg=row_bg).pack(side=tk.LEFT, padx=2)
            tk.Label(row, text=str(st), font=("Helvetica", 9), fg=self.TEXT_MAIN, width=26, bg=row_bg).pack(side=tk.LEFT, padx=2)

    def _sync_active_views(self):
        """Render the board and keep whichever right-hand tab is open in sync."""
        self.render_board()
        if self.active_tab_index == 0:
            self._update_tree_view()
        elif self.active_tab_index == 1:
            self._update_path_view()
        elif self.active_tab_index == 2:
            self._update_process_view()

    def _get_current_delay_ms(self):
        mult = float(self.speed_scale.get())
        if mult <= 0:
            mult = 1.0
        return max(40, int(280.0 / mult))

    def _set_speed_preset(self, val):
        val = float(val)
        if val > 10.0:  # Provided in ms delay, e.g. 140, 280, 560
            delay = int(val)
            mult = max(0.2, min(8.0, round(280.0 / delay, 1)))
        else:  # Provided as multiplier, e.g. 0.5, 1.0, 2.0, 4.0
            mult = val
        self.speed_scale.set(mult)
        self._on_speed_scale_changed(mult)

    def _on_speed_scale_changed(self, val):
        mult = float(val)
        delay = self._get_current_delay_ms()
        self.speed_display_var.set(f"{mult:.1f}x ({delay}ms)")

        for btn, p_mult in self.speed_preset_buttons:
            is_close = abs(mult - p_mult) < 0.05
            self._set_button_primary(btn, is_close)

        if self.is_animating and self.animation_id is not None:
            if self.animation_step_time:
                elapsed = (time.perf_counter() - self.animation_step_time) * 1000.0
                self.root.after_cancel(self.animation_id)
                if delay <= elapsed:
                    self.animation_id = self.root.after(10, self._animate_step)
                else:
                    remaining = max(10, int(delay - elapsed))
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
            self.hint_tile = None
            self.selected_tree_node = None
            self._sync_active_views()

        self.is_animating = True
        self.btn_play.configure(text="Pause")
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
            self.hint_tile = None
            self.selected_tree_node = None

            self.current_state = curr_s
            self._sync_active_views()

            self.animation_step_time = time.perf_counter()
            delay = self._get_current_delay_ms()
            self.animation_id = self.root.after(delay, self._animate_step)
        else:
            self.stop_animation()

    def stop_animation(self):
        self.is_animating = False
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
            self.animation_id = None
        if hasattr(self, "btn_play"):
            self.btn_play.configure(text="Play")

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
            self.hint_tile = None
            self.selected_tree_node = None
            self.current_state = curr_s
            self._sync_active_views()

    def step_prev(self):
        self.stop_animation()
        if not self.solution_path or self.step_index <= 0:
            return

        self.step_index -= 1
        self.current_state = self.solution_path[self.step_index]
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self._sync_active_views()

    def step_first(self):
        """Jump to step 0 if a solution path exists, or restart the current puzzle if playing manually."""
        self.stop_animation()
        if self.solution_path:
            self.step_index = 0
            self.current_state = self.solution_path[0]
            self.last_moved_tile = None
            self.hint_tile = None
            self.selected_tree_node = None
            self._sync_active_views()
        else:
            self.restart_current_puzzle()

    def step_last(self):
        self.stop_animation()
        if not self.solution_path:
            return
        self.step_index = len(self.solution_path) - 1
        self.current_state = self.solution_path[-1]
        self.last_moved_tile = None
        self.hint_tile = None
        self.selected_tree_node = None
        self._sync_active_views()


# =============================================================================
# 9. Benchmark Demonstration Suite
# =============================================================================

BENCHMARK_TEST_CASES = [
    ("TC_00_SOLVED",  (1, 2, 3, 4, 5, 6, 7, 8, 0), "Already solved (0 moves)"),
    ("TC_01_MOVE",    (1, 2, 3, 4, 5, 0, 7, 8, 6), "1 move away"),
    ("TC_02_MOVES",   (1, 2, 3, 4, 0, 5, 7, 8, 6), "2 moves away"),
    ("TC_04_MOVES",   (1, 2, 3, 0, 4, 6, 7, 5, 8), "4 moves away"),
    ("TC_08_MOVES",   (1, 3, 6, 4, 0, 2, 7, 5, 8), "8 moves away"),
    ("TC_14_MOVES",   (3, 6, 0, 1, 4, 2, 7, 5, 8), "12-14 moves away"),
    ("TC_20_MOVES",   (7, 2, 4, 5, 0, 6, 8, 3, 1), "18-20 moves away (Hard)"),
    ("TC_UNSOLVABLE", (1, 2, 3, 4, 5, 6, 8, 7, 0), "Unsolvable (Odd Inversion Parity)"),
]


def run_demonstration():
    print("=" * 88)
    print(" COMP2321 AI Coursework: 8-Puzzle Agent Empirical Benchmark Demonstration")
    print("=" * 88)
    print(f"{'Test Case':<15} | {'Algorithm':<10} | {'Heuristic':<12} | {'Status':<10} | {'Moves':<5} | {'Exp':<7} | {'Gen':<7} | {'Time (ms)':<9}")
    print("-" * 88)

    configurations = [
        ("A*", "manhattan", astar_search, manhattan_distance),
        ("A*", "misplaced", astar_search, misplaced_tiles),
        ("Greedy", "manhattan", greedy_best_first_search, manhattan_distance),
        ("BFS", "uninformed", breadth_first_search, None),
    ]

    for name, state, desc in BENCHMARK_TEST_CASES:
        for algo_name, heur_name, search_fn, heur_fn in configurations:
            if heur_fn is not None:
                res = search_fn(state, heur_fn)
            else:
                res = search_fn(state)

            time_ms = f"{res.runtime_seconds * 1000:.2f}"
            moves_str = str(len(res.actions)) if res.success else "-"
            print(f"{name:<15} | {algo_name:<10} | {heur_name:<12} | {res.status:<10} | {moves_str:<5} | {res.expanded_nodes:<7} | {res.generated_nodes:<7} | {time_ms:<9}")
        print("-" * 88)

    print("Demonstration completed successfully.")


def launch_gui():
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