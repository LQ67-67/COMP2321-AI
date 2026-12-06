"""Interactive 8-Puzzle search visualizer. Run with ``python visualizer.py``."""

from __future__ import annotations

import queue
import random
import sys
import threading
import tkinter as tk
from tkinter import font as tkfont, messagebox, ttk
from typing import Optional, Sequence

from agent import (
    ComparisonRow,
    GOAL_STATE,
    PuzzleState,
    SearchEvent,
    SearchResult,
    compare_algorithms,
    get_successors,
    is_solvable,
    solve,
    validate_state,
)


COLORS = {
    "page": "#f1f4f8",
    "surface": "#ffffff",
    "frame": "#edf1f6",
    "canvas": "#f7f9fc",
    "ink": "#17212f",
    "muted": "#626f80",
    "line": "#dfe5ec",
    "blue": "#007aff",
    "blue_dark": "#0066d6",
    "blue_soft": "#eaf2fc",
    "teal": "#17879b",
    "teal_soft": "#e6f4f6",
    "gold": "#a96210",
    "gold_soft": "#fbf0df",
    "green": "#21864b",
    "green_soft": "#e8f4ec",
    "red": "#bd3e3a",
    "blank": "#e7ebf1",
}

PREFERRED_FONTS: tuple[str, ...] = ("SF Pro Text", "Segoe UI", "Helvetica Neue", "Arial")
FONT = "SF Pro Text"

PRESETS: dict[str, PuzzleState] = {
    "C1 · Solved (0 moves)": (1, 2, 3, 4, 5, 6, 7, 8, 0),
    "C2 · Easy (2 moves)": (1, 2, 3, 4, 0, 5, 7, 8, 6),
    "C3 · Easy (4 moves)": (1, 2, 3, 5, 0, 6, 4, 7, 8),
    "C4 · Medium (8 moves)": (0, 2, 3, 1, 7, 6, 5, 4, 8),
    "C5 · Medium (9 moves)": (1, 8, 2, 0, 4, 3, 7, 6, 5),
    "C6 · Medium (12 moves)": (0, 1, 5, 8, 3, 2, 4, 7, 6),
    "C7 · Hard (18 moves)": (3, 1, 6, 5, 2, 7, 0, 4, 8),
    "C8 · Hard (31 moves)": (8, 6, 7, 2, 5, 4, 3, 0, 1),
    "C9 · Unsolvable (odd parity)": (1, 2, 3, 4, 5, 6, 8, 7, 0),
}


def pick_ui_font(available: Optional[Sequence[str]] = None) -> str:
    """Return the first available UI font across macOS, Windows, and Linux."""
    families = set(available) if available is not None else set(tkfont.families())
    for candidate in PREFERRED_FONTS:
        if candidate in families:
            return candidate
    return "TkDefaultFont"


def parse_board_input(text: str) -> PuzzleState:
    """Parse nine space- or comma-separated integers into a validated board tuple."""
    tokens = text.replace(",", " ").replace("(", " ").replace(")", " ").split()
    if len(tokens) != 9:
        raise ValueError("Enter nine integers from 0 to 8 (use 0 for the blank)")
    try:
        values = [int(token) for token in tokens]
    except ValueError as exc:
        raise ValueError("Board entries must be integers from 0 to 8") from exc
    return validate_state(values)


def _rounded_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, radius: float, **options: object) -> int:
    radius = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = (
        x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
        x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
        x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1,
    )
    return canvas.create_polygon(*points, smooth=True, splinesteps=12, **options)


class PuzzleVisualizer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("8-Puzzle Search Studio")
        self.root.geometry("1480x920")
        self.root.minsize(1050, 680)
        self.root.configure(bg=COLORS["page"])
        global FONT
        FONT = pick_ui_font()
        self.state = PRESETS["C3 · Easy (4 moves)"]
        self.path: tuple[tuple[int, ...], ...] = ()
        self.actions: tuple[str, ...] = ()
        self.trace: tuple[SearchEvent, ...] = ()
        self.result: Optional[SearchResult] = None
        self.manual_count = 0
        self.step = 0
        self.playing = False
        self.busy = False
        self.cancel_event: Optional[threading.Event] = None
        self.result_queue: queue.Queue[SearchResult] = queue.Queue()
        self.compare_queue: queue.Queue[list[ComparisonRow]] = queue.Queue()
        self.compare_rows: list[ComparisonRow] = []
        self.play_job: Optional[str] = None
        self._wheel_remainder = 0
        self._tree_wheel_remainder = {"x": 0, "y": 0}
        self.speed_var = tk.IntVar(value=550)

        self._setup_styles()
        self._build_layout()
        self._render_board()
        self._render_goal()
        self._render_path()

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=COLORS["page"])
        style.configure("Card.TFrame", background=COLORS["surface"], relief="flat")
        style.configure("TLabel", background=COLORS["page"], foreground=COLORS["ink"], font=(FONT, 10))
        style.configure("Card.TLabel", background=COLORS["surface"], foreground=COLORS["ink"], font=(FONT, 10))
        style.configure("Muted.Card.TLabel", background=COLORS["surface"], foreground=COLORS["muted"], font=(FONT, 9))
        style.configure("Title.TLabel", background=COLORS["surface"], foreground=COLORS["ink"], font=(FONT, 18, "bold"))
        style.configure("SubTitle.TLabel", background=COLORS["surface"], foreground=COLORS["muted"], font=(FONT, 10))
        style.configure("Section.TLabel", background=COLORS["surface"], foreground=COLORS["ink"], font=(FONT, 12, "bold"))
        style.configure("TButton", font=(FONT, 10), padding=(11, 8), background="#f0f3f7", foreground=COLORS["ink"], bordercolor=COLORS["line"], focusthickness=2, focuscolor=COLORS["blue"])
        style.map("TButton", background=[("pressed", "#e1e8f1"), ("active", "#e9eef5"), ("disabled", "#f4f6f8")], foreground=[("disabled", "#8b96a5")])
        style.configure("Accent.TButton", font=(FONT, 10, "bold"), padding=(12, 9), background=COLORS["blue"], foreground="#ffffff", bordercolor=COLORS["blue"])
        style.map("Accent.TButton", background=[("pressed", COLORS["blue_dark"]), ("active", COLORS["blue_dark"]), ("disabled", "#b9c9dc")], foreground=[("disabled", "#ffffff")])
        style.configure("Soft.TButton", background=COLORS["blue_soft"], foreground=COLORS["blue_dark"], padding=(10, 8), bordercolor=COLORS["blue_soft"])
        style.map("Soft.TButton", background=[("pressed", "#dce9f8"), ("active", "#e2edfb")])
        style.configure("TCombobox", padding=5, fieldbackground="#ffffff", background="#f0f3f7", foreground=COLORS["ink"], bordercolor=COLORS["line"], arrowcolor=COLORS["muted"])
        style.map("TCombobox", fieldbackground=[("readonly", "#ffffff")], foreground=[("disabled", "#8b96a5")])
        style.configure("TSpinbox", padding=4, fieldbackground="#ffffff", background="#f0f3f7", foreground=COLORS["ink"], bordercolor=COLORS["line"])
        style.configure("TNotebook", background=COLORS["surface"], borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", padding=(15, 10), font=(FONT, 10), background=COLORS["surface"], foreground=COLORS["muted"], borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected", COLORS["surface"]), ("!selected", COLORS["surface"])], foreground=[("selected", COLORS["blue_dark"]), ("!selected", COLORS["muted"])], expand=[("selected", (0, 0, 0, 1))])
        style.configure("Treeview", rowheight=30, font=(FONT, 9), background="#ffffff", fieldbackground="#ffffff", foreground=COLORS["ink"], borderwidth=0)
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"), background=COLORS["canvas"], foreground=COLORS["muted"], relief="flat")
        style.map("Treeview", background=[("selected", COLORS["blue_soft"])], foreground=[("selected", COLORS["ink"])])

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = tk.Frame(self.root, bg=COLORS["surface"], height=72, highlightbackground=COLORS["line"], highlightthickness=0)
        header.grid(row=0, column=0, sticky="ew")
        header.pack_propagate(False)
        tk.Label(header, text="8", bg=COLORS["surface"], fg=COLORS["blue_dark"], font=(FONT, 25, "bold")).pack(side="left", padx=(24, 12), pady=10)
        title_box = tk.Frame(header, bg=COLORS["surface"])
        title_box.pack(side="left", pady=12)
        ttk.Label(title_box, text="Eightfold", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_box, text="8-Puzzle search studio · explore how each strategy solves a board", style="SubTitle.TLabel").pack(anchor="w", pady=(3, 0))
        self.status_var = tk.StringVar(value="Ready · choose a board or scramble it")
        tk.Label(header, textvariable=self.status_var, bg=COLORS["surface"], fg=COLORS["muted"], font=(FONT, 9), padx=14, pady=8).pack(side="right", padx=22)

        body = ttk.Frame(self.root, padding=(20, 16, 20, 12))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, minsize=340, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.left_shell = ttk.Frame(body)
        self.left_shell.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self.left_shell.columnconfigure(0, weight=1)
        self.left_shell.rowconfigure(0, weight=1)
        self.left_canvas = tk.Canvas(self.left_shell, width=340, bg=COLORS["page"], highlightthickness=0)
        self.left_scrollbar = ttk.Scrollbar(self.left_shell, orient="vertical", command=self.left_canvas.yview)
        self.left_canvas.configure(yscrollcommand=self.left_scrollbar.set)
        self.left_canvas.grid(row=0, column=0, sticky="nsew")
        self.left_scrollbar.grid(row=0, column=1, sticky="ns")
        self.left = ttk.Frame(self.left_canvas, width=325)
        self.left_window = self.left_canvas.create_window((0, 0), window=self.left, anchor="nw")
        self.left.bind("<Configure>", self._update_left_scrollregion)
        self.left_canvas.bind("<Configure>", self._fit_left_panel)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_mousewheel, add="+")
        self.right = tk.Frame(body, bg=COLORS["surface"], highlightbackground=COLORS["line"], highlightthickness=1, padx=17, pady=12)
        self.right.grid(row=0, column=1, sticky="nsew")
        self.right.rowconfigure(0, weight=1)
        self.right.columnconfigure(0, weight=1)

        self._build_left_panel()
        self._build_workspace()
        self._build_metrics()

    def _update_left_scrollregion(self, _event: tk.Event) -> None:
        self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))

    def _fit_left_panel(self, event: tk.Event) -> None:
        self.left_canvas.itemconfigure(self.left_window, width=event.width)

    def _on_mousewheel(self, event: tk.Event) -> Optional[str]:
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        while widget is not None:
            if widget in (self.left_canvas, self.left_scrollbar):
                if getattr(event, "num", None) == 4:
                    units = -3
                elif getattr(event, "num", None) == 5:
                    units = 3
                else:
                    delta = getattr(event, "delta", 0)
                    if sys.platform == "darwin" and abs(delta) < 120:
                        self._wheel_remainder += delta
                        steps = int(self._wheel_remainder / 3)
                        self._wheel_remainder -= steps * 3
                        units = -steps
                    else:
                        self._wheel_remainder = 0
                        units = -round(delta / 120 * 3) if delta else 0
                    units = max(-6, min(6, units))
                if units:
                    self.left_canvas.yview_scroll(units, "units")
                return "break"
            widget = getattr(widget, "master", None)
        return None

    def _bind_sidebar_wheel(self, widget: tk.Widget) -> None:
        # Handle scrolling before ttk class bindings can change the control value.
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            widget.bind(sequence, self._on_mousewheel)

    def _on_tree_mousewheel(self, event: tk.Event, axis: Optional[str] = None) -> str:
        axis = axis or ("x" if getattr(event, "state", 0) & 0x0001 else "y")
        if getattr(event, "num", None) in (4, 5):
            steps = -3 if event.num == 4 else 3
        else:
            delta = getattr(event, "delta", 0)
            if sys.platform == "darwin" and abs(delta) < 120:
                self._tree_wheel_remainder[axis] += delta
                steps = int(self._tree_wheel_remainder[axis] / 3)
                self._tree_wheel_remainder[axis] -= steps * 3
            else:
                steps = round(delta / 120 * 3) if delta else 0
        if steps:
            if axis == "x":
                self.tree_canvas.xview_scroll(-steps, "units")
            else:
                self.tree_canvas.yview_scroll(-steps, "units")
        return "break"

    def _card(self, parent: tk.Widget, title: str, note: Optional[str] = None) -> ttk.Frame:
        frame = tk.Frame(parent, bg=COLORS["surface"], highlightbackground=COLORS["line"], highlightthickness=1, padx=14, pady=14)
        frame.pack(fill="x", pady=(0, 10))
        ttk.Label(frame, text=title, style="Section.TLabel").pack(anchor="w")
        if note:
            ttk.Label(frame, text=note, style="Muted.Card.TLabel", wraplength=290).pack(anchor="w", pady=(3, 8))
        return frame

    def _build_left_panel(self) -> None:
        board_card = self._card(self.left, "Current board", "Select a neighbouring tile to move it into the empty space.")
        self.board_canvas = tk.Canvas(board_card, width=278, height=278, bg=COLORS["surface"], highlightthickness=0, cursor="hand2")
        self.board_canvas.pack(pady=(8, 7))
        self.board_canvas.bind("<Button-1>", self._board_click)
        self.move_var = tk.StringVar(value="Manual moves · 0")
        ttk.Label(board_card, textvariable=self.move_var, style="Muted.Card.TLabel").pack(anchor="w", pady=(1, 0))

        target_row = tk.Frame(board_card, bg=COLORS["surface"])
        target_row.pack(fill="x", pady=(12, 0))
        ttk.Label(target_row, text="Goal state", style="Card.TLabel").pack(side="left", anchor="n", pady=(6, 0))
        self.goal_frame = tk.Frame(target_row, bg=COLORS["surface"], padx=1, pady=1)
        self.goal_frame.pack(side="right")
        self.goal_labels: list[tk.Label] = []
        for index in range(9):
            tile = GOAL_STATE[index]
            label = tk.Label(self.goal_frame, text="" if tile == 0 else str(tile), font=(FONT, 8, "bold"), width=2, height=1, bg=COLORS["blank"] if tile == 0 else COLORS["green_soft"], fg=COLORS["green"] if tile != 0 else COLORS["muted"])
            label.grid(row=index // 3, column=index % 3, padx=1, pady=1)
            self.goal_labels.append(label)

        search_actions = ttk.Frame(board_card, style="Card.TFrame")
        search_actions.pack(fill="x", pady=(12, 0))
        self.solve_button = ttk.Button(search_actions, text="Find shortest path", style="Accent.TButton", command=self._start_search)
        self.solve_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.compare_button = ttk.Button(search_actions, text="Compare all", style="Soft.TButton", command=self._start_compare)
        self.compare_button.pack(side="left", padx=(0, 5))
        self.stop_button = ttk.Button(search_actions, text="Stop", command=self._stop_search, state="disabled")
        self.stop_button.pack(side="left")

        setup = self._card(self.left, "Board setup", "Choose a benchmark preset, type custom tiles, or shuffle.")
        self.preset_var = tk.StringVar(value="C3 · Easy (4 moves)")
        preset_row = ttk.Frame(setup, style="Card.TFrame")
        preset_row.pack(fill="x", pady=(3, 7))
        ttk.Label(preset_row, text="Sample board", style="Card.TLabel").pack(side="left")
        self.preset_box = ttk.Combobox(preset_row, textvariable=self.preset_var, values=tuple(PRESETS), state="readonly", width=21)
        self.preset_box.pack(side="right", fill="x", expand=True, padx=(10, 0))
        self._bind_sidebar_wheel(self.preset_box)
        self.preset_box.bind("<<ComboboxSelected>>", self._load_preset)
        scramble_row = ttk.Frame(setup, style="Card.TFrame")
        scramble_row.pack(fill="x", pady=(3, 9))
        ttk.Label(scramble_row, text="Shuffle length", style="Card.TLabel").pack(side="left")
        self.scramble_var = tk.IntVar(value=18)
        self.scramble_box = ttk.Spinbox(scramble_row, from_=1, to=120, textvariable=self.scramble_var, width=6)
        self.scramble_box.pack(side="right")
        self._bind_sidebar_wheel(self.scramble_box)
        action_row = ttk.Frame(setup, style="Card.TFrame")
        action_row.pack(fill="x")
        self.shuffle_button = ttk.Button(action_row, text="Shuffle board", style="Soft.TButton", command=self._shuffle)
        self.shuffle_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.reset_button = ttk.Button(action_row, text="Reset", command=self._reset_board)
        self.reset_button.pack(side="left", fill="x", expand=True, padx=(5, 0))
        custom_row = ttk.Frame(setup, style="Card.TFrame")
        custom_row.pack(fill="x", pady=(9, 0))
        self.custom_var = tk.StringVar(value=" ".join(str(t) for t in self.state))
        self.custom_entry = ttk.Entry(custom_row, textvariable=self.custom_var, width=19)
        self.custom_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.custom_entry.bind("<Return>", self._apply_custom_board)
        self.apply_button = ttk.Button(custom_row, text="Load", command=self._apply_custom_board)
        self.apply_button.pack(side="right")

        search_card = self._card(self.left, "Search strategy", "A* with an admissible heuristic finds a shortest path.")
        self.algorithm_var = tk.StringVar(value="A*")
        self.heuristic_var = tk.StringVar(value="Manhattan distance")
        for label_text, variable, values in (
            ("Algorithm", self.algorithm_var, ("A*", "Breadth-first search", "Greedy best-first")),
            ("Heuristic", self.heuristic_var, ("Manhattan distance", "Misplaced tiles")),
        ):
            row = ttk.Frame(search_card, style="Card.TFrame")
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=label_text, style="Card.TLabel").pack(side="left")
            combo = ttk.Combobox(row, textvariable=variable, values=values, state="readonly", width=20)
            combo.pack(side="right", fill="x", expand=True, padx=(10, 0))
            if label_text == "Algorithm":
                self.algorithm_box = combo
                self._bind_sidebar_wheel(combo)
                combo.bind("<<ComboboxSelected>>", self._algorithm_changed)
            else:
                self.heuristic_box = combo
                self._bind_sidebar_wheel(combo)

        ttk.Button(search_card, text="How solvability works", command=self._explain_solvability).pack(anchor="w", pady=(8, 0))

    def _build_workspace(self) -> None:
        self.notebook = ttk.Notebook(self.right)
        self.notebook.grid(row=0, column=0, sticky="nsew")
        self.path_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=14)
        self.process_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=14)
        self.tree_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=14)
        self.compare_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=14)
        self.guide_tab = ttk.Frame(self.notebook, style="Card.TFrame", padding=14)
        self.notebook.add(self.path_tab, text="Solution path")
        self.notebook.add(self.process_tab, text="Search & frontier")
        self.notebook.add(self.tree_tab, text="Search tree")
        self.notebook.add(self.compare_tab, text="Comparison")
        self.notebook.add(self.guide_tab, text="AI guide")
        self._build_path_tab()
        self._build_process_tab()
        self._build_tree_tab()
        self._build_compare_tab()
        self._build_guide_tab()

    def _build_path_tab(self) -> None:
        self.path_tab.columnconfigure(0, weight=1)
        ttk.Label(self.path_tab, text="Follow the solution one move at a time", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.path_hint = ttk.Label(self.path_tab, text="Run a search to create a solution path.", style="Muted.Card.TLabel")
        self.path_hint.grid(row=1, column=0, sticky="w", pady=(3, 12))
        controls = ttk.Frame(self.path_tab, style="Card.TFrame")
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 13))
        self.start_step_button = ttk.Button(controls, text="|◀ Start", command=lambda: self._set_step(0), state="disabled")
        self.prev_button = ttk.Button(controls, text="‹ Previous", command=lambda: self._set_step(self.step - 1), state="disabled")
        self.play_button = ttk.Button(controls, text="▶ Play", command=self._toggle_play, state="disabled")
        self.next_button = ttk.Button(controls, text="Next ›", command=lambda: self._set_step(self.step + 1), state="disabled")
        self.end_button = ttk.Button(controls, text="End ▶|", command=lambda: self._set_step(max(0, len(self.path) - 1)), state="disabled")
        for button in (self.start_step_button, self.prev_button, self.play_button, self.next_button, self.end_button):
            button.pack(side="left", padx=(0, 7))
        ttk.Label(controls, text="Slow", style="Muted.Card.TLabel").pack(side="left", padx=(12, 5))
        ttk.Scale(controls, from_=0, to=1100, variable=self.speed_var, length=150).pack(side="left")
        ttk.Label(controls, text="Fast", style="Muted.Card.TLabel").pack(side="left", padx=(5, 0))
        self.step_label = ttk.Label(self.path_tab, text="Step 0 of 0", style="Section.TLabel")
        self.step_label.grid(row=3, column=0, sticky="w", pady=(0, 8))
        path_wrap = ttk.Frame(self.path_tab, style="Card.TFrame")
        path_wrap.grid(row=4, column=0, sticky="nsew")
        self.path_tab.rowconfigure(4, weight=1)
        self.path_canvas = tk.Canvas(path_wrap, bg=COLORS["canvas"], highlightthickness=0, height=360)
        path_x = ttk.Scrollbar(path_wrap, orient="horizontal", command=self.path_canvas.xview)
        self.path_canvas.configure(xscrollcommand=path_x.set)
        self.path_canvas.pack(fill="both", expand=True)
        path_x.pack(fill="x")

    def _build_process_tab(self) -> None:
        self.process_tab.columnconfigure(0, weight=1)
        self.process_tab.rowconfigure(2, weight=1)
        ttk.Label(self.process_tab, text="What the search explored", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.process_summary = ttk.Label(self.process_tab, text="Search events and frontier sizes appear here after a run.", style="Muted.Card.TLabel")
        self.process_summary.grid(row=1, column=0, sticky="w", pady=(3, 10))
        self.frontier_canvas = tk.Canvas(self.process_tab, height=130, bg=COLORS["canvas"], highlightthickness=0)
        self.frontier_canvas.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        table_wrap = ttk.Frame(self.process_tab, style="Card.TFrame")
        table_wrap.grid(row=3, column=0, sticky="nsew")
        self.process_tab.rowconfigure(3, weight=1)
        columns = ("n", "event", "state", "move", "g", "h", "f", "frontier")
        self.event_table = ttk.Treeview(table_wrap, columns=columns, show="headings", height=17)
        headings = {"n": "#", "event": "Event", "state": "Board state", "move": "Action", "g": "g", "h": "h", "f": "f", "frontier": "Frontier"}
        widths = {"n": 50, "event": 95, "state": 260, "move": 85, "g": 45, "h": 45, "f": 45, "frontier": 75}
        for column in columns:
            self.event_table.heading(column, text=headings[column])
            self.event_table.column(column, width=widths[column], anchor="center" if column not in ("event", "state") else "w", stretch=column == "state")
        yscroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.event_table.yview)
        self.event_table.configure(yscrollcommand=yscroll.set)
        self.event_table.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")
        self.event_table.tag_configure("expanded", background=COLORS["blue_soft"])
        self.event_table.tag_configure("generated", background=COLORS["surface"])
        self.event_table.tag_configure("goal", background="#e7f6ed", foreground=COLORS["green"])
        self.event_table.tag_configure("unsolvable", background="#fae9e8", foreground=COLORS["red"])

    def _build_tree_tab(self) -> None:
        self.tree_tab.columnconfigure(0, weight=1)
        self.tree_tab.rowconfigure(2, weight=1)
        top = ttk.Frame(self.tree_tab, style="Card.TFrame")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        ttk.Label(top, text="State-space tree", style="Section.TLabel").pack(side="left")
        ttk.Label(top, text="Each node is a board state; links show legal search transitions.", style="Muted.Card.TLabel").pack(side="right")
        steps = ttk.Frame(self.tree_tab, style="Card.TFrame")
        steps.grid(row=1, column=0, sticky="ew", pady=(0, 9))
        step_text = (
            "Start at the root board",
            "Expand legal blank moves",
            "Rank states by the chosen method",
            "Stop when the goal is reached",
        )
        for column, text in enumerate(step_text):
            chip = tk.Label(steps, text=text, bg=COLORS["canvas"], fg=COLORS["ink"], font=(FONT, 9), padx=9, pady=7)
            chip.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 5, 0))
            steps.columnconfigure(column, weight=1)
        self.tree_canvas = tk.Canvas(self.tree_tab, bg=COLORS["canvas"], highlightthickness=0)
        self.tree_canvas.bind("<MouseWheel>", self._on_tree_mousewheel)
        self.tree_canvas.bind("<Shift-MouseWheel>", lambda event: self._on_tree_mousewheel(event, "x"))
        self.tree_canvas.bind("<Button-4>", lambda event: self._on_tree_mousewheel(event, "y"))
        self.tree_canvas.bind("<Button-5>", lambda event: self._on_tree_mousewheel(event, "y"))
        xbar = ttk.Scrollbar(self.tree_tab, orient="horizontal", command=self.tree_canvas.xview)
        ybar = ttk.Scrollbar(self.tree_tab, orient="vertical", command=self.tree_canvas.yview)
        self.tree_canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.tree_canvas.grid(row=2, column=0, sticky="nsew")
        ybar.grid(row=2, column=1, sticky="ns")
        xbar.grid(row=3, column=0, sticky="ew")

    def _build_compare_tab(self) -> None:
        self.compare_tab.columnconfigure(0, weight=1)
        self.compare_tab.rowconfigure(3, weight=1)
        ttk.Label(self.compare_tab, text="Compare all algorithms on this board", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.compare_summary = ttk.Label(
            self.compare_tab,
            text="Click 'Compare all' to benchmark BFS, Greedy, and A* (E_max = 50,000, T_max = 10.0 s, averaged over 3 runs).",
            style="Muted.Card.TLabel",
        )
        self.compare_summary.grid(row=1, column=0, sticky="w", pady=(3, 10))
        self.compare_canvas = tk.Canvas(self.compare_tab, height=195, bg=COLORS["canvas"], highlightthickness=0)
        self.compare_canvas.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        table_wrap = ttk.Frame(self.compare_tab, style="Card.TFrame")
        table_wrap.grid(row=3, column=0, sticky="nsew")
        columns = ("algorithm", "status", "moves", "expanded", "generated", "runtime_ms", "optimality")
        self.compare_table = ttk.Treeview(table_wrap, columns=columns, show="headings", height=8)
        headings = {
            "algorithm": "Algorithm",
            "status": "Status",
            "moves": "Moves (L)",
            "expanded": "Expanded",
            "generated": "Generated",
            "runtime_ms": "Mean time (ms)",
            "optimality": "Optimal?",
        }
        widths = {"algorithm": 175, "status": 100, "moves": 85, "expanded": 100, "generated": 100, "runtime_ms": 115, "optimality": 115}
        for column in columns:
            self.compare_table.heading(column, text=headings[column])
            self.compare_table.column(
                column,
                width=widths[column],
                anchor="w" if column in ("algorithm", "status") else "center",
                stretch=column == "algorithm",
            )
        self.compare_table.pack(fill="both", expand=True)
        self.compare_table.tag_configure("best", background="#e7f6ed", foreground=COLORS["green"])
        self.compare_table.tag_configure("limit", background="#fae9e8", foreground=COLORS["red"])
        self.compare_table.tag_configure("normal", background=COLORS["surface"])

    def _build_guide_tab(self) -> None:
        self.guide_tab.columnconfigure(0, weight=1)
        ttk.Label(self.guide_tab, text="How the agent reasons", style="Section.TLabel").pack(anchor="w")
        ttk.Label(self.guide_tab, text="The 8-Puzzle is a deterministic state-space search problem. One move swaps the blank with a neighboring tile.", style="Muted.Card.TLabel", wraplength=900).pack(anchor="w", pady=(4, 14))
        cards = ttk.Frame(self.guide_tab, style="Card.TFrame")
        cards.pack(fill="x", pady=(0, 12))
        entries = (
            ("Breadth-first search", "Expands states by depth using a FIFO queue. With unit move costs, its first solution is shortest. It can use substantial memory."),
            ("Greedy best-first", "Prioritizes the smallest heuristic h(n). It often reaches a goal quickly, but may return a longer path."),
            ("A* search", "Prioritizes f(n) = g(n) + h(n), where g is moves already made and h estimates moves remaining. Admissible heuristics preserve shortest paths."),
            ("Manhattan distance", "Adds each numbered tile's row and column distance from its goal. It never overestimates the remaining number of moves."),
            ("Misplaced tiles", "Counts numbered tiles outside their goal cells. It is admissible, but usually gives less guidance than Manhattan distance."),
            ("Solvability parity", "On a 3 × 3 board, legal moves preserve inversion parity. A board with parity different from the goal cannot reach it."),
        )
        for index, (title, body) in enumerate(entries):
            card = ttk.Frame(cards, style="Card.TFrame", padding=(12, 10))
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=5, pady=5)
            ttk.Label(card, text=title, style="Section.TLabel").pack(anchor="w")
            ttk.Label(card, text=body, style="Muted.Card.TLabel", wraplength=390, justify="left").pack(anchor="w", pady=(5, 0))
        cards.columnconfigure(0, weight=1)
        cards.columnconfigure(1, weight=1)
        ttk.Label(self.guide_tab, text="Reasoning flow", style="Section.TLabel").pack(anchor="w", pady=(8, 4))
        flow = tk.Canvas(self.guide_tab, height=105, bg=COLORS["canvas"], highlightthickness=0)
        flow.pack(fill="x")
        flow_nodes = [("Board state", "initial board"), ("Legal moves", "swap blank"), ("Priority", "g, h, or g + h"), ("Goal check", "stop at target")]
        for index, (title, subtitle) in enumerate(flow_nodes):
            x = 112 + index * 225
            _rounded_rect(flow, x - 82, 21, x + 82, 78, 10, fill=COLORS["surface"], outline=COLORS["line"], width=1)
            flow.create_text(x, 42, text=title, fill=COLORS["ink"], font=(FONT, 10, "bold"))
            flow.create_text(x, 61, text=subtitle, fill=COLORS["muted"], font=(FONT, 8))
            if index < len(flow_nodes) - 1:
                flow.create_line(x + 86, 49, x + 135, 49, fill=COLORS["blue"], width=2, arrow="last")

    def _build_metrics(self) -> None:
        frame = ttk.Frame(self.root, padding=(20, 0, 20, 12))
        frame.grid(row=2, column=0, sticky="ew")
        shell = tk.Frame(frame, bg=COLORS["surface"], highlightbackground=COLORS["line"], highlightthickness=1)
        shell.pack(fill="x")
        self.metric_vars = {key: tk.StringVar(value="—") for key in ("status", "moves", "expanded", "generated", "runtime", "optimality")}
        labels = (("STATUS", "status"), ("MOVES", "moves"), ("EXPANDED STATES", "expanded"), ("GENERATED STATES", "generated"), ("RUNTIME", "runtime"), ("PATH QUALITY", "optimality"))
        shell.grid_rowconfigure(0, weight=1)
        for index, (label, key) in enumerate(labels):
            column = index * 2
            shell.grid_columnconfigure(column, weight=1, uniform="metric")
            item = tk.Frame(shell, bg=COLORS["surface"], padx=14, pady=7)
            item.grid(row=0, column=column, sticky="nsew")
            tk.Label(item, text=label.title(), bg=COLORS["surface"], fg=COLORS["muted"], font=(FONT, 9)).pack(anchor="w")
            value_color = COLORS["blue_dark"] if key == "moves" else COLORS["ink"]
            tk.Label(item, textvariable=self.metric_vars[key], bg=COLORS["surface"], fg=value_color, font=(FONT, 11, "bold")).pack(anchor="w", pady=(4, 0))
            if index < len(labels) - 1:
                separator = index * 2 + 1
                tk.Frame(shell, bg=COLORS["line"], width=1).grid(row=0, column=separator, sticky="ns", pady=9)

    def _algorithm_changed(self, _event: object = None) -> None:
        algo = self.algorithm_var.get()
        if algo == "Breadth-first search":
            self.heuristic_box.configure(state="disabled")
            self.solve_button.configure(text="Find shortest path")
        elif algo == "Greedy best-first":
            self.heuristic_box.configure(state="readonly")
            self.solve_button.configure(text="Solve board")
        else:
            self.heuristic_box.configure(state="readonly")
            self.solve_button.configure(text="Find shortest path")

    def _render_board(self) -> None:
        canvas = self.board_canvas
        canvas.delete("all")
        blank = self.state.index(0)
        pad, cell, gap = 8, 82, 8
        for index, tile in enumerate(self.state):
            row, col = divmod(index, 3)
            x1, y1 = pad + col * (cell + gap), pad + row * (cell + gap)
            x2, y2 = x1 + cell, y1 + cell
            adjacent = abs(row - blank // 3) + abs(col - blank % 3) == 1
            on_goal = GOAL_STATE[index] == tile and tile != 0
            if tile == 0:
                _rounded_rect(canvas, x1, y1, x2, y2, 13, fill=COLORS["blank"], outline=COLORS["line"], width=1)
            else:
                fill = COLORS["green_soft"] if on_goal else COLORS["surface"]
                outline = COLORS["green"] if on_goal else COLORS["blue"] if adjacent else COLORS["line"]
                _rounded_rect(canvas, x1, y1, x2, y2, 13, fill=fill, outline=outline, width=2 if adjacent and not self.busy and not self.playing else 1)
                canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=str(tile), fill=COLORS["ink"], font=(FONT, 25, "bold"))
                if on_goal:
                    canvas.create_oval(x2 - 14, y1 + 10, x2 - 8, y1 + 16, fill=COLORS["green"], outline="")
        canvas.configure(cursor="arrow" if self.busy or self.playing else "hand2")

    def _board_click(self, event: tk.Event) -> None:
        if self.busy or self.playing:
            return
        pad, cell, gap = 8, 82, 8
        col = (event.x - pad) // (cell + gap)
        row = (event.y - pad) // (cell + gap)
        if not (0 <= row < 3 and 0 <= col < 3):
            return
        local_x = (event.x - pad) % (cell + gap)
        local_y = (event.y - pad) % (cell + gap)
        if local_x >= cell or local_y >= cell:
            return
        self._manual_move(int(row * 3 + col))

    def _render_goal(self) -> None:
        for index, label in enumerate(self.goal_labels):
            tile = GOAL_STATE[index]
            label.configure(text="" if tile == 0 else str(tile), bg=COLORS["blank"] if tile == 0 else COLORS["green_soft"])

    def _set_state(self, state: tuple[int, ...], manual: bool = False) -> None:
        self.state = state
        if manual:
            self.manual_count += 1
        else:
            self.manual_count = 0
        self.move_var.set(f"Manual moves  ·  {self.manual_count}")
        if hasattr(self, "custom_var"):
            self.custom_var.set(" ".join(str(t) for t in state))
        self.path = ()
        self.actions = ()
        self.step = 0
        self.result = None
        self.trace = ()
        self._clear_results()
        self._render_board()
        self._render_path()
        self._render_tree()

    def _manual_move(self, index: int) -> None:
        if self.busy or self.playing:
            return
        blank = self.state.index(0)
        if abs(index // 3 - blank // 3) + abs(index % 3 - blank % 3) != 1:
            return
        next_state = list(self.state)
        next_state[index], next_state[blank] = next_state[blank], next_state[index]
        self._set_state(tuple(next_state), manual=True)
        self.status_var.set("Board updated · ready to search")

    def _load_preset(self, _event: object = None) -> None:
        self._stop_playback()
        self._set_state(PRESETS[self.preset_var.get()])
        self.status_var.set("Example loaded · ready to search")

    def _shuffle(self) -> None:
        self._stop_playback()
        try:
            steps = max(1, min(120, int(self.scramble_var.get())))
        except (ValueError, tk.TclError):
            steps = 18
        current = GOAL_STATE
        previous: Optional[tuple[int, ...]] = None
        for _ in range(steps):
            options = [(action, state) for action, state in get_successors(current) if state != previous]
            if not options:
                options = get_successors(current)
            _, next_state = random.choice(options)
            previous, current = current, next_state
        self._set_state(current)
        self.preset_var.set("Custom shuffled board")
        self.status_var.set(f"Shuffled with {steps} legal moves · solvable by construction")

    def _reset_board(self) -> None:
        self._stop_playback()
        self.preset_var.set("C1 · Solved (0 moves)")
        self._set_state(GOAL_STATE)
        self.status_var.set("Goal state loaded")

    def _apply_custom_board(self, _event: object = None) -> None:
        if self.busy:
            return
        self._stop_playback()
        try:
            board = parse_board_input(self.custom_var.get())
        except ValueError as exc:
            messagebox.showerror("Invalid board", str(exc), parent=self.root)
            return
        self._set_state(board)
        self.preset_var.set("Custom board")
        self.status_var.set("Custom board loaded · ready to search")

    def _explain_solvability(self) -> None:
        from agent import count_inversions

        inversions = count_inversions(self.state)
        parity = "even" if inversions % 2 == 0 else "odd"
        message = f"This board has {inversions} inversions ({parity}).\n\nThe goal has even inversion parity. Legal moves preserve inversion parity on a 3 × 3 board.\n\nThis board is {'solvable' if is_solvable(self.state) else 'not solvable'} from the goal."
        messagebox.showinfo("Why solvable?", message, parent=self.root)

    def _start_search(self) -> None:
        if self.busy:
            return
        self._stop_playback()
        if not is_solvable(self.state):
            self._clear_results()
            self.metric_vars["status"].set("Unsolvable")
            self.status_var.set("No solution · inversion parity differs from goal")
            self.process_summary.configure(text="Search stopped before expansion: initial state is unsolvable.")
            return
        algorithm = {"A*": "astar", "Breadth-first search": "bfs", "Greedy best-first": "greedy"}[self.algorithm_var.get()]
        heuristic = {"Manhattan distance": "manhattan", "Misplaced tiles": "misplaced"}[self.heuristic_var.get()]
        self._clear_results()
        self._set_busy(True)
        self.status_var.set("Searching · UI remains responsive")
        self.cancel_event = threading.Event()

        initial_state = self.state
        cancel_event = self.cancel_event

        def work() -> None:
            result = solve(
                initial_state,
                algorithm=algorithm,
                heuristic=heuristic,
                max_expansions=100_000,
                timeout_sec=20.0,
                record_trace=True,
                cancel_check=cancel_event.is_set,
            )
            self.result_queue.put(result)

        threading.Thread(target=work, daemon=True, name="8-puzzle-search").start()
        self.root.after(80, self._poll_result)

    def _poll_result(self) -> None:
        try:
            result = self.result_queue.get_nowait()
        except queue.Empty:
            if self.busy:
                self.root.after(80, self._poll_result)
            return
        self._set_busy(False)
        self.result = result
        self.path = result.path
        self.actions = result.actions
        self.trace = result.trace
        self.step = 0
        self._show_result(result)
        self._render_board()
        self._render_path()
        self._render_process()
        self._render_tree()
        self.notebook.select(self.path_tab)

    def _stop_search(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status_var.set("Stopping search…")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.solve_button.configure(state="disabled" if busy else "normal")
        self.compare_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.preset_box.configure(state="disabled" if busy else "readonly")
        self.scramble_box.configure(state="disabled" if busy else "normal")
        self.shuffle_button.configure(state="disabled" if busy else "normal")
        self.reset_button.configure(state="disabled" if busy else "normal")
        self.custom_entry.configure(state="disabled" if busy else "normal")
        self.apply_button.configure(state="disabled" if busy else "normal")
        self.algorithm_box.configure(state="disabled" if busy else "readonly")
        self.heuristic_box.configure(state="disabled" if busy or self.algorithm_var.get() == "Breadth-first search" else "readonly")
        self._render_board()

    def _start_compare(self) -> None:
        if self.busy:
            return
        self._stop_playback()
        self._clear_compare()
        self._set_busy(True)
        self.status_var.set("Benchmarking all 5 algorithm setups…")
        self.compare_summary.configure(text="Running BFS, Greedy (Misplaced/Manhattan), and A* (Misplaced/Manhattan) across 3 runs each…")
        self.notebook.select(self.compare_tab)
        self.cancel_event = threading.Event()
        initial_state = self.state
        cancel_event = self.cancel_event

        def work() -> None:
            rows = compare_algorithms(
                initial_state,
                max_expansions=50_000,
                timeout_sec=10.0,
                runs=3,
                cancel_check=cancel_event.is_set,
            )
            self.compare_queue.put(rows)

        threading.Thread(target=work, daemon=True, name="8-puzzle-compare").start()
        self.root.after(80, self._poll_compare)

    def _poll_compare(self) -> None:
        try:
            rows = self.compare_queue.get_nowait()
        except queue.Empty:
            if self.busy:
                self.root.after(80, self._poll_compare)
            return
        self._set_busy(False)
        self.compare_rows = rows
        self._render_compare()

    def _clear_compare(self) -> None:
        self.compare_rows = []
        if hasattr(self, "compare_table"):
            for item in self.compare_table.get_children():
                self.compare_table.delete(item)
        if hasattr(self, "compare_canvas"):
            self.compare_canvas.delete("all")

    def _render_compare(self) -> None:
        for item in self.compare_table.get_children():
            self.compare_table.delete(item)
        canvas = self.compare_canvas
        canvas.delete("all")
        if not self.compare_rows:
            return

        optimal_lengths = [
            row.result.solution_length
            for row in self.compare_rows
            if row.result.success and row.result.algorithm in ("bfs", "astar") and row.result.solution_length is not None
        ]
        best_len = min(optimal_lengths) if optimal_lengths else None
        max_ms = max((row.mean_time_sec * 1000 for row in self.compare_rows), default=1.0) or 1.0

        for index, row in enumerate(self.compare_rows):
            res = row.result
            ms = row.mean_time_sec * 1000
            moves_str = str(res.solution_length) if res.success else "—"
            if not res.success:
                opt_str = "—"
            elif res.algorithm in ("bfs", "astar"):
                opt_str = "Optimal"
            elif best_len is not None and res.solution_length == best_len:
                opt_str = "Matched optimal"
            else:
                opt_str = "Suboptimal"
            status_text = {
                "success": "Solved",
                "unsolvable": "Unsolvable",
                "timeout": "Time limit",
                "limit_reached": "Limit reached",
                "cancelled": "Stopped",
            }.get(res.status, res.status)
            tag = "limit" if res.status in ("limit_reached", "timeout") else "best" if row.label == "A* (Manhattan)" and res.success else "normal"
            self.compare_table.insert(
                "",
                "end",
                values=(
                    row.label,
                    status_text,
                    moves_str,
                    f"{res.expanded_nodes:,}",
                    f"{res.generated_nodes:,}",
                    f"{ms:.3f}",
                    opt_str,
                ),
                tags=(tag,),
            )

            # Draw runtime bar chart
            y = 20 + index * 34
            canvas.create_text(14, y + 11, text=row.label, anchor="w", fill=COLORS["ink"], font=(FONT, 9, "bold"))
            bar_x1 = 165
            canvas.update_idletasks()
            bar_max_w = max(220, canvas.winfo_width() - 320)
            bar_w = max(3, (ms / max_ms) * bar_max_w)
            fill = COLORS["green"] if tag == "best" else COLORS["red"] if tag == "limit" else COLORS["blue"]
            _rounded_rect(canvas, bar_x1, y + 2, bar_x1 + bar_w, y + 20, 5, fill=fill, outline="")
            canvas.create_text(
                bar_x1 + bar_w + 10,
                y + 11,
                text=f"{ms:.3f} ms · {res.expanded_nodes:,} exp",
                anchor="w",
                fill=COLORS["muted"],
                font=(FONT, 9),
            )

        if not is_solvable(self.state):
            self.compare_summary.configure(text="Unsolvable board: all 5 configurations halted at parity pre-check with 0 expansions.")
            self.status_var.set("Comparison complete · unsolvable board")
        else:
            self.compare_summary.configure(text="Completed 3-run timing benchmark across all 5 configurations (E_max = 50,000, T_max = 10.0 s).")
            self.status_var.set("Comparison complete across all 5 setups")

    def _show_result(self, result: SearchResult) -> None:
        optimal = "Optimal" if result.algorithm in ("astar", "bfs") else "Not guaranteed"
        status_text = {"success": "Solved", "unsolvable": "Unsolvable", "timeout": "Time limit", "limit_reached": "Limit reached", "cancelled": "Stopped", "failure": "No solution"}.get(result.status, result.status)
        self.metric_vars["status"].set(status_text)
        self.metric_vars["moves"].set(str(result.solution_length) if result.success else "—")
        self.metric_vars["expanded"].set(f"{result.expanded_nodes:,}")
        self.metric_vars["generated"].set(f"{result.generated_nodes:,}")
        self.metric_vars["runtime"].set(f"{result.execution_time_sec * 1000:.1f} ms")
        self.metric_vars["optimality"].set(optimal if result.success else "—")
        if result.success:
            self.status_var.set(f"Solution found · {result.solution_length} moves · {result.algorithm.upper()}")
            self.path_hint.configure(text=f"{result.algorithm.upper()} found a {result.solution_length}-move path. Use playback to inspect each transition.")
        else:
            self.status_var.set(result.failure_reason or status_text)
            self.path_hint.configure(text=result.failure_reason or status_text)

    def _clear_results(self) -> None:
        self.metric_vars["status"].set("—")
        self.metric_vars["moves"].set("—")
        self.metric_vars["expanded"].set("—")
        self.metric_vars["generated"].set("—")
        self.metric_vars["runtime"].set("—")
        self.metric_vars["optimality"].set("—")
        self.path_hint.configure(text="Run a search to create a solution path.")
        self.process_summary.configure(text="Search events and frontier sizes appear here after a run.")
        for item in self.event_table.get_children():
            self.event_table.delete(item)
        self.frontier_canvas.delete("all")

    def _render_path(self) -> None:
        if not hasattr(self, "path_canvas"):
            return
        canvas = self.path_canvas
        canvas.delete("all")
        if not self.path:
            self.step_label.configure(text="Step 0 of 0")
            for button in (self.start_step_button, self.prev_button, self.play_button, self.next_button, self.end_button):
                button.configure(state="disabled")
            canvas.configure(scrollregion=(0, 0, 800, 360))
            canvas.create_text(400, 180, text="A solution path will appear here after search.", fill=COLORS["muted"], font=(FONT, 11))
            return
        total = len(self.path) - 1
        self.step_label.configure(text=f"Step {self.step} of {total}  ·  {self.actions[self.step - 1] if self.step else 'Initial state'}")
        canvas.update_idletasks()
        node_w, node_h, gap = 148, 170, 42
        viewport_width = max(1, canvas.winfo_width())
        side_padding = max(0, (viewport_width - node_w) / 2)
        stride = node_w + gap
        for index, state in enumerate(self.path):
            x = side_padding + index * stride
            center_x = x + node_w / 2
            is_current = index == self.step
            fill = COLORS["blue_soft"] if is_current else "#ffffff"
            border = COLORS["blue"] if is_current else COLORS["line"]
            _rounded_rect(canvas, x, 20, x + node_w, 145, 12, fill=fill, outline=border, width=2 if is_current else 1)
            canvas.create_text(center_x, 38, text="START" if index == 0 else "GOAL" if index == total else f"STEP {index}", fill=COLORS["blue"] if is_current else COLORS["muted"], font=(FONT, 8, "bold"))
            self._draw_mini_board(canvas, state, center_x, 91, cell=26, current=is_current)
            canvas.create_text(center_x, 157, text="Initial" if index == 0 else self.actions[index - 1], fill=COLORS["ink"], font=(FONT, 9, "bold"))
            if index < total:
                canvas.create_line(x + node_w + 5, 83, x + node_w + gap - 5, 83, fill=COLORS["blue"], width=2, arrow="last")
        content_width = max(viewport_width, side_padding * 2 + len(self.path) * node_w + (len(self.path) - 1) * gap)
        canvas.configure(scrollregion=(0, 0, content_width, 360))
        current_center = side_padding + self.step * stride + node_w / 2
        max_scroll = max(0, content_width - viewport_width)
        left_edge = min(max(0, current_center - viewport_width / 2), max_scroll)
        canvas.xview_moveto(left_edge / content_width if content_width else 0)
        self.start_step_button.configure(state="normal")
        self.prev_button.configure(state="normal" if self.step > 0 else "disabled")
        self.next_button.configure(state="normal" if self.step < total else "disabled")
        self.end_button.configure(state="normal")
        self.play_button.configure(state="normal" if total else "disabled", text="Ⅱ Pause" if self.playing else "▶ Play")

    def _draw_mini_board(self, canvas: tk.Canvas, state: tuple[int, ...], center_x: float, center_y: float, cell: int = 23, current: bool = False) -> None:
        origin_x = center_x - cell * 1.5
        origin_y = center_y - cell * 1.5
        for index, tile in enumerate(state):
            row, col = divmod(index, 3)
            x1, y1 = origin_x + col * cell, origin_y + row * cell
            x2, y2 = x1 + cell, y1 + cell
            fill = COLORS["blank"] if tile == 0 else COLORS["green_soft"] if GOAL_STATE[index] == tile else COLORS["surface"]
            _rounded_rect(canvas, x1, y1, x2, y2, max(2, cell // 8), fill=fill, outline=COLORS["line"], width=1)
            if tile:
                canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=str(tile), fill=COLORS["ink"], font=(FONT, max(7, cell // 2), "bold"))

    def _set_step(self, step: int) -> None:
        if not self.path:
            return
        self._stop_playback()
        self.step = max(0, min(step, len(self.path) - 1))
        self.state = self.path[self.step]
        self._render_board()
        self._render_path()

    def _toggle_play(self) -> None:
        if self.playing:
            self._stop_playback()
            self._render_path()
            return
        if not self.path or self.step >= len(self.path) - 1:
            return
        self.playing = True
        self._render_path()
        self._play_next()

    def _play_next(self) -> None:
        if not self.playing or self.step >= len(self.path) - 1:
            self._stop_playback()
            self._render_path()
            return
        self.step += 1
        self.state = self.path[self.step]
        self._render_board()
        self._render_path()
        delay = max(100, 1200 - int(self.speed_var.get()))
        self.play_job = self.root.after(delay, self._play_next)

    def _stop_playback(self) -> None:
        self.playing = False
        if self.play_job is not None:
            try:
                self.root.after_cancel(self.play_job)
            except tk.TclError:
                pass
            self.play_job = None

    def _render_process(self) -> None:
        self.event_table.delete(*self.event_table.get_children())
        if not self.trace:
            self.process_summary.configure(text="No search trace recorded for this result.")
            return
        shown = self.trace[-1200:]
        self.process_summary.configure(text=f"Showing {len(shown):,} of {len(self.trace):,} recorded events · chart tracks frontier size over search order.")
        for event in shown:
            board_text = " ".join("_" if tile == 0 else str(tile) for tile in event.state)
            self.event_table.insert("", "end", values=(event.sequence, event.event, board_text, event.action or "—", event.g_cost, event.h_cost, event.f_cost, event.frontier_size), tags=(event.event,))
        self._draw_frontier_chart()

    def _draw_frontier_chart(self) -> None:
        canvas = self.frontier_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 500)
        height = 130
        points = self.trace[::max(1, len(self.trace) // 500)]
        if not points:
            return
        max_frontier = max(1, max(event.frontier_size for event in points))
        left, right, top, bottom = 40, width - 18, 18, height - 27
        canvas.create_line(left, top, left, bottom, fill=COLORS["line"])
        canvas.create_line(left, bottom, right, bottom, fill=COLORS["line"])
        coords = []
        for index, event in enumerate(points):
            x = left + (right - left) * index / max(1, len(points) - 1)
            y = bottom - (bottom - top) * event.frontier_size / max_frontier
            coords.extend((x, y))
        if len(coords) >= 4:
            canvas.create_line(*coords, fill=COLORS["blue"], width=2, smooth=True)
        elif coords:
            canvas.create_oval(coords[0] - 3, coords[1] - 3, coords[0] + 3, coords[1] + 3, fill=COLORS["blue"], outline="")
        canvas.create_text(12, 14, text=str(max_frontier), anchor="w", fill=COLORS["muted"], font=(FONT, 8))
        canvas.create_text(12, bottom, text="0", anchor="w", fill=COLORS["muted"], font=(FONT, 8))
        canvas.create_text(right, height - 8, text="Search order", anchor="e", fill=COLORS["muted"], font=(FONT, 8))

    def _render_tree(self) -> None:
        if not hasattr(self, "tree_canvas"):
            return
        canvas = self.tree_canvas
        canvas.delete("all")
        if not self.trace:
            canvas.configure(scrollregion=(0, 0, 900, 600))
            canvas.create_text(450, 270, text="Run a search to see how board states branch from the initial state.", fill=COLORS["muted"], font=(FONT, 11))
            return

        root_state = self.trace[0].state
        event_by_state: dict[tuple[int, ...], SearchEvent] = {root_state: self.trace[0]}
        events = []
        for event in self.trace:
            if event.event == "generated" and event.state not in event_by_state:
                event_by_state[event.state] = event
                events.append(event)

        levels: dict[tuple[int, ...], int] = {root_state: 0}
        parents: dict[tuple[int, ...], Optional[tuple[int, ...]]] = {root_state: None}
        # Keep a compact first-three-level view so each board stays readable.
        for event in events:
            if event.parent not in levels or event.state in levels:
                continue
            depth = levels[event.parent] + 1
            if depth > 3 or len(levels) >= 55:
                continue
            levels[event.state] = depth
            parents[event.state] = event.parent

        nodes_by_level = [[state for state, depth in levels.items() if depth == level] for level in range(4)]
        max_count = max((len(nodes) for nodes in nodes_by_level), default=1)
        node_w, node_h = 84, 105
        horizontal_gap = 22
        width = max(900, max_count * (node_w + horizontal_gap) + 80)
        level_gap = 174
        height = 80 + 3 * level_gap + node_h
        centers: dict[tuple[int, ...], tuple[float, float]] = {}
        for level, nodes in enumerate(nodes_by_level):
            span = max(1, len(nodes)) * node_w + max(0, len(nodes) - 1) * horizontal_gap
            start_x = max(25, (width - span) / 2)
            for index, state in enumerate(nodes):
                centers[state] = (start_x + index * (node_w + horizontal_gap) + node_w / 2, 54 + level * level_gap + node_h / 2)

        solution_states = set(self.path)
        for child, parent in parents.items():
            if parent is None or parent not in centers or child not in centers:
                continue
            x1, y1 = centers[parent]
            x2, y2 = centers[child]
            canvas.create_line(x1, y1 + node_h / 2 - 4, x2, y2 - node_h / 2 + 4, fill=COLORS["line"], width=1.5, arrow="last")

        for state, (center_x, center_y) in centers.items():
            depth = levels[state]
            event = event_by_state.get(state)
            is_root = depth == 0
            is_solution = state in solution_states
            fill = COLORS["teal_soft"] if is_root else COLORS["gold_soft"] if is_solution else COLORS["surface"]
            outline = COLORS["teal"] if is_root else COLORS["gold"] if is_solution else COLORS["line"]
            x, y = center_x - node_w / 2, center_y - node_h / 2
            _rounded_rect(canvas, x, y, x + node_w, y + node_h, 11, fill=fill, outline=outline, width=2 if is_root or is_solution else 1)
            self._draw_mini_board(canvas, state, center_x, y + 48, cell=17)
            name = "START" if is_root else "GOAL" if state == GOAL_STATE else f"depth {depth}"
            canvas.create_text(center_x, y + 91, text=name, fill=COLORS["teal"] if is_root else COLORS["gold"] if is_solution else COLORS["muted"], font=(FONT, 8, "bold"))
        omitted = max(0, len(event_by_state) - len(levels))
        canvas.create_text(18, height - 18, anchor="w", text=f"Showing first 3 levels · {len(levels)} states shown · {omitted} further states omitted", fill=COLORS["muted"], font=(FONT, 9))
        canvas.configure(scrollregion=(0, 0, width, height))


def main() -> None:
    root = tk.Tk()
    PuzzleVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
