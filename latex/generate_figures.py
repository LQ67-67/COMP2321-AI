"""Generate publication-grade academic figures for Tasks 3, 4, and 5 using Matplotlib."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np
from pathlib import Path

# ── Mandatory editable vector text & Nature-style rcParams ────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.9,
    "legend.frameon": False,
})

# Restrained Nature-aligned palette (neutral + blue signal + red/teal accents)
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_mid": "#3775BA",
    "blue_soft": "#EBF2FA",
    "teal": "#2B8A8E",
    "teal_soft": "#E7F4F4",
    "amber": "#C97A16",
    "amber_soft": "#FDF4E7",
    "green": "#217A4B",
    "green_soft": "#E9F5EE",
    "red": "#B64342",
    "red_soft": "#FAECEC",
    "ink": "#1F2937",
    "muted": "#5C6672",
    "line": "#CBD5E1",
    "panel_bg": "#F8FAFC",
}

ROOT = Path(__file__).resolve().parent


def export_figure(fig: plt.Figure, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_panel_tag(ax: plt.Axes, tag: str, x: float = -0.10, y: float = 1.05) -> None:
    ax.text(
        x, y, tag,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. Task 5: eval_charts (Quantitative 2-panel comparison)
# ══════════════════════════════════════════════════════════════════════════════
def make_eval_charts() -> None:
    depths = np.array([2, 4, 8, 9, 12, 18, 31])
    bfs_exp = np.array([5, 19, 94, 254, 977, 13164, 181347])
    astar_h1_exp = np.array([2, 4, 13, 17, 49, 840, 121528])
    astar_h2_exp = np.array([2, 4, 8, 9, 12, 252, 6744])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.34)

    # Panel a: Log-scale node expansions across depth
    ax1.set_yscale("log")
    ax1.plot(
        depths[:-1], bfs_exp[:-1],
        color=PALETTE["red"], lw=1.8, ls="--", marker="s", ms=4.8, label="BFS (uninformed)"
    )
    ax1.plot(
        depths[-2:], bfs_exp[-2:],
        color=PALETTE["red"], lw=1.3, ls=":", alpha=0.8
    )
    ax1.plot(
        depths[-1], bfs_exp[-1],
        marker="s", ms=5.5, mfc="white", mec=PALETTE["red"], mew=1.5, ls="none"
    )

    ax1.plot(
        depths[:-1], astar_h1_exp[:-1],
        color=PALETTE["amber"], lw=1.8, ls="-.", marker="^", ms=5.0, label="A* (Misplaced, h1)"
    )
    ax1.plot(
        depths[-2:], astar_h1_exp[-2:],
        color=PALETTE["amber"], lw=1.3, ls=":", alpha=0.8
    )
    ax1.plot(
        depths[-1], astar_h1_exp[-1],
        marker="^", ms=5.8, mfc="white", mec=PALETTE["amber"], mew=1.5, ls="none"
    )

    ax1.plot(
        depths, astar_h2_exp,
        color=PALETTE["blue_main"], lw=2.3, ls="-", marker="o", ms=5.2, label="A* (Manhattan, h2)"
    )

    ax1.axhline(50000, color=PALETTE["muted"], ls=":", lw=1.1)
    ax1.text(10.5, 29000, "Cap E_max = 50,000", fontsize=6.6, color=PALETTE["muted"], ha="center")

    # Direct clean end labels (clear of lines)
    ax1.text(30.2, 310000, "BFS: 181,347*", fontsize=6.8, color=PALETTE["red"], ha="right", fontweight="bold")
    ax1.text(28.5, 62000, "A*(h1): 121,528*", fontsize=6.8, color=PALETTE["amber"], ha="right", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85))
    ax1.text(31.5, 420, "A*(h2): 6,744", fontsize=7.0, color=PALETTE["blue_main"], ha="right", fontweight="bold")

    ax1.set_xticks([2, 4, 8, 12, 18, 31])
    ax1.set_xlim(0.5, 33.5)
    ax1.set_ylim(1, 900000)
    ax1.set_xlabel("Optimal solution depth d*", fontsize=8, labelpad=4)
    ax1.set_ylabel("Expanded nodes (log scale)", fontsize=8)
    ax1.grid(axis="y", color="#E5E7EB", lw=0.6, alpha=0.7)
    ax1.legend(loc="upper left", fontsize=6.7, handlelength=2.2)
    add_panel_tag(ax1, "a", x=-0.16, y=1.04)

    # Panel b: Solution path length on hard cases
    categories = ["C7 (d* = 18)", "C8 (d* = 31)"]
    x = np.arange(len(categories))
    w = 0.24
    series = [
        ("A* (h2, optimal)", [18, 31], PALETTE["blue_main"]),
        ("Greedy (h2)", [46, 47], PALETTE["teal"]),
        ("Greedy (h1)", [58, 63], PALETTE["amber"]),
    ]

    for i, (label, vals, color) in enumerate(series):
        offset = (i - 1) * w
        bars = ax2.bar(
            x + offset, vals, width=w * 0.92,
            color=color, edgecolor=PALETTE["ink"], linewidth=0.7, label=label
        )
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.4,
                str(v),
                ha="center", va="bottom", fontsize=7, fontweight="bold", color=PALETTE["ink"]
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8)
    ax2.set_ylim(0, 88)
    ax2.set_xlabel("Hard benchmark cases", fontsize=8, labelpad=4)
    ax2.set_ylabel("Solution length (moves)", fontsize=8)
    ax2.grid(axis="y", color="#E5E7EB", lw=0.6, alpha=0.7)
    ax2.legend(loc="upper left", fontsize=6.7, handlelength=1.4)
    add_panel_tag(ax2, "b", x=-0.16, y=1.04)

    ax1.text(
        0.01, -0.23,
        "*Open markers at d* = 31 show unbounded counts (50,000-node limit hit under benchmark cap).",
        transform=ax1.transAxes, fontsize=6.3, color=PALETTE["muted"]
    )

    export_figure(fig, ROOT / "task5" / "eval_charts", dpi=600)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Task 3: visual_output (Easy trajectory + SearchEvent trace table)
# ══════════════════════════════════════════════════════════════════════════════
def _draw_board(ax: plt.Axes, board: tuple[int, ...], cx: float, cy: float,
                cell: float = 0.44, highlight_goal: bool = False, moved_tile: int | None = None) -> None:
    w = cell * 3
    x0, y0 = cx - w / 2, cy - w / 2
    outer_edge = PALETTE["green"] if highlight_goal else PALETTE["ink"]
    outer = FancyBboxPatch(
        (x0 - 0.04, y0 - 0.04), w + 0.08, w + 0.08,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="white", edgecolor=outer_edge, linewidth=1.6 if highlight_goal else 1.2
    )
    ax.add_patch(outer)
    for idx, val in enumerate(board):
        r, c = divmod(idx, 3)
        bx = x0 + c * cell
        by = y0 + (2 - r) * cell
        if val == 0:
            bg = "#E2E8F0"
        elif highlight_goal:
            bg = PALETTE["green_soft"]
        elif val == moved_tile:
            bg = PALETTE["amber_soft"]
        else:
            bg = "white"
        ec = PALETTE["amber"] if (val == moved_tile and not highlight_goal) else PALETTE["line"]
        rect = FancyBboxPatch(
            (bx + 0.02, by + 0.02), cell - 0.04, cell - 0.04,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=bg, edgecolor=ec, linewidth=1.1 if val == moved_tile else 0.7
        )
        ax.add_patch(rect)
        if val != 0:
            ax.text(
                bx + cell / 2, by + cell / 2, str(val),
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["ink"]
            )


def make_visual_output() -> None:
    fig = plt.figure(figsize=(8.6, 3.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.08)

    # Panel a: Board trajectory
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(0, 6.2)
    ax1.set_ylim(0, 3.6)
    ax1.axis("off")
    add_panel_tag(ax1, "a", x=0.0, y=0.96)
    ax1.text(0.32, 3.45, "Optimal path on Easy benchmark (d* = 2)", fontsize=9, fontweight="bold", color=PALETTE["ink"], va="bottom")

    boards = [
        ((1, 2, 3, 4, 0, 5, 7, 8, 6), 0.95, "Initial state s0", "g = 0, h2 = 2, f = 2", False, None),
        ((1, 2, 3, 4, 5, 0, 7, 8, 6), 3.10, "Step 1: s1", "g = 1, h2 = 1, f = 2", False, 5),
        ((1, 2, 3, 4, 5, 6, 7, 8, 0), 5.25, "Step 2: Goal s*", "g = 2, h2 = 0, f = 2", True, 6),
    ]
    for b, cx, title, sub, is_goal, moved in boards:
        ax1.text(cx, 2.75, title, ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                 color=PALETTE["green"] if is_goal else PALETTE["ink"])
        _draw_board(ax1, b, cx, 1.85, cell=0.45, highlight_goal=is_goal, moved_tile=moved)
        ax1.text(cx, 0.92, sub, ha="center", va="top", fontsize=7.2,
                 color=PALETTE["green"] if is_goal else PALETTE["muted"], fontweight="bold" if is_goal else "normal")

    for x_start, x_end, label in [(1.70, 2.35, "RIGHT"), (3.85, 4.50, "DOWN")]:
        arr = FancyArrowPatch(
            (x_start, 1.85), (x_end, 1.85),
            arrowstyle="-|>,head_length=5,head_width=3.5",
            color=PALETTE["blue_main"], lw=1.6
        )
        ax1.add_patch(arr)
        ax1.text((x_start + x_end) / 2, 2.02, label, ha="center", va="bottom",
                 fontsize=7, fontweight="bold", color=PALETTE["blue_main"])

    ax1.text(3.10, 0.35, "Highlighted tiles (5, 6) slide into the gray blank space.",
             ha="center", va="center", fontsize=7, color=PALETTE["muted"])

    # Panel b: Execution trace table
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    add_panel_tag(ax2, "b", x=0.0, y=0.96)
    ax2.text(0.05, 0.96, "SearchEvent trace recorded by agent.py", transform=ax2.transAxes,
             fontsize=9, fontweight="bold", color=PALETTE["ink"], va="bottom")

    cols = ["Seq", "Event", "Blank", "g", "h2", "f", "|Q|", "Decision"]
    rows = [
        ["1", "INIT", "(1,1)", "0", "2", "2", "1", "Push s0 (seq=0)"],
        ["2", "EXPAND", "(1,1)", "0", "2", "2", "0", "Pop s0 (exp=1)"],
        ["3", "GEN", "(0,1)", "1", "3", "4", "1", "Action UP"],
        ["4", "GEN", "(2,1)", "1", "3", "4", "2", "Action DOWN"],
        ["5", "GEN", "(1,0)", "1", "3", "4", "3", "Action LEFT"],
        ["6", "GEN", "(1,2)", "1", "1", "2", "4", "Action RIGHT [min f]"],
        ["7", "EXPAND", "(1,2)", "1", "1", "2", "3", "Pop s1,4 (exp=2)"],
        ["8", "PRUNE", "(1,1)", "2", "2", "4", "3", "Skip cycle back to s0"],
        ["9", "GEN", "(0,2)", "2", "2", "4", "4", "Action UP"],
        ["10", "GEN", "(2,2)", "2", "0", "2", "5", "Action DOWN [s*]"],
        ["11", "GOAL", "(2,2)", "2", "0", "2", "4", "Goal popped (L = 2)"],
    ]

    table = ax2.table(
        cellText=rows, colLabels=cols, loc="center",
        bbox=[0.0, 0.04, 1.0, 0.87],
        colWidths=[0.08, 0.14, 0.11, 0.06, 0.07, 0.06, 0.07, 0.41],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.8)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#E2E8F0")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", fontweight="bold", ha="center")
        else:
            ev = rows[r - 1][1]
            if ev == "GOAL":
                cell.set_facecolor(PALETTE["green_soft"])
                cell.set_text_props(color=PALETTE["green"], fontweight="bold")
            elif ev == "PRUNE":
                cell.set_facecolor(PALETTE["red_soft"])
                cell.set_text_props(color=PALETTE["red"], fontweight="bold")
            elif r in (6, 10):
                cell.set_facecolor(PALETTE["blue_soft"])
                cell.set_text_props(color=PALETTE["blue_main"], fontweight="bold")
            else:
                cell.set_facecolor("white" if r % 2 == 1 else "#F8FAFC")
                cell.set_text_props(color=PALETTE["ink"])
            cell.set_text_props(ha="left" if c == 7 else "center")

    export_figure(fig, ROOT / "task3" / "visual_output", dpi=300)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers matching Task 2's classic vertical flowchart style
# ══════════════════════════════════════════════════════════════════════════════
FC_STYLE = {
    "start":   ("#EAF2FB", "#2563EB", "#1E3A8A"),
    "decide":  ("#FEF5E7", "#D97706", "#1F2937"),
    "process": ("#F3F4F6", "#4B5563", "#1F2937"),
    "error":   ("#FDECEC", "#DC2626", "#991B1B"),
    "success": ("#E8F7EE", "#16A34A", "#14532D"),
}


def _fc_oval(ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str) -> None:
    fc, ec, tc = FC_STYLE["start"]
    el = Ellipse((cx, cy), w, h, facecolor=fc, edgecolor=ec, linewidth=1.35)
    ax.add_patch(el)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.6, color=tc, linespacing=1.25)


def _fc_diamond(ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str) -> None:
    fc, ec, tc = FC_STYLE["decide"]
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.35)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.4, color=tc, linespacing=1.25)


def _fc_rect(ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str, kind: str = "process") -> None:
    fc, ec, tc = FC_STYLE[kind]
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=1.35
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.4, color=tc, linespacing=1.25)


def _fc_edge(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float],
             label: str = "", lx: float = 0.0, ly: float = 0.0,
             dashed: bool = False, rad: float = 0.0) -> None:
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5,head_width=3.0",
        connectionstyle=f"arc3,rad={rad}",
        color="#374151", linewidth=1.05, linestyle="--" if dashed else "-"
    )
    ax.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) / 2 + lx
        my = (p1[1] + p2[1]) / 2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.0, color="#374151",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none"))


# ══════════════════════════════════════════════════════════════════════════════
# 3. Task 3: system_architecture (Classic vertical flowchart matching Task 2)
# ══════════════════════════════════════════════════════════════════════════════
def make_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 10.6))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 15.2)
    ax.axis("off")

    # Stage 1: Input & Parity
    _fc_oval(ax, 3.8, 14.35, 4.2, 0.88, "Start: Input state s0, goal s*,\nalgorithm, heuristic")
    _fc_diamond(ax, 3.8, 12.85, 5.2, 1.18, "validate_state(s0):\n9 unique integers in {0..8}?")
    _fc_rect(ax, 1.55, 11.30, 2.5, 0.74, "Raise ValueError:\nInvalid board format", kind="error")
    _fc_diamond(ax, 5.6, 11.30, 4.8, 1.18, "is_solvable(s0, s*):\ninv(s0) == inv(s*) (mod 2)?")
    _fc_rect(ax, 3.1, 9.75, 2.7, 0.76, "Return 'unsolvable'\n(0 expansions)", kind="error")

    # Stage 2: Heuristic & Frontier Setup
    _fc_rect(ax, 7.6, 9.75, 3.9, 0.88, "Initialize Search Structures:\nEval h1/h2, BestCost={s0: 0},\nClosed={}, Push (f0, h0, seq=0, s0)", kind="start")

    # Stage 3: Graph Search Loop
    _fc_diamond(ax, 7.6, 8.15, 4.7, 1.16, "Frontier active & within\nE_max=50k, T_max=10s?")
    _fc_rect(ax, 2.9, 6.75, 2.8, 0.76, "Return 'limit_reached'\nor 'timeout'", kind="error")
    _fc_rect(ax, 6.7, 6.75, 3.4, 0.74, "Pop u = (f, h, seq, state)\nfrom heapq / deque")
    _fc_diamond(ax, 6.7, 5.40, 4.3, 1.10, "ClosedCost[u] <= g(u)\n(stale duplicate)?")
    _fc_diamond(ax, 5.7, 3.95, 3.4, 1.04, "Goal Test:\nu == s*?")

    # Stage 4: Path Output vs Successor Relaxation
    _fc_rect(ax, 2.4, 2.45, 3.4, 0.90, "_reconstruct() & SearchResult:\nReturn moves, N_exp, N_gen, ms\n(CLI --compare / GUI tab)", kind="success")
    _fc_rect(ax, 6.4, 2.45, 3.7, 0.86, "Close u & get_successors(u):\nClosedCost[u]=g(u), exp += 1\nGenerate U, D, L, R children v")
    _fc_diamond(ax, 6.4, 0.95, 4.0, 1.10, "g(u) + 1 < BestCost[v]\n(better path)?")
    _fc_rect(ax, 2.4, 0.95, 2.8, 0.74, "Prune worse path\n(skip child v)", kind="error")
    _fc_rect(ax, 9.9, 0.95, 2.7, 0.84, "Update BestCost[v]\nParent[v] = (u, act)\nPush (f', h', seq++, v)", kind="start")

    # Edges
    _fc_edge(ax, (3.8, 13.90), (3.8, 13.45))
    _fc_edge(ax, (2.5, 12.28), (1.7, 11.69), label="No", lx=-0.22)
    _fc_edge(ax, (4.7, 12.28), (5.3, 11.89), label="Yes", lx=0.22)
    _fc_edge(ax, (4.4, 10.72), (3.4, 10.15), label="No", lx=-0.22)
    _fc_edge(ax, (6.6, 10.72), (7.3, 10.21), label="Yes", lx=0.24)
    _fc_edge(ax, (7.6, 9.29), (7.6, 8.75))
    _fc_edge(ax, (5.7, 7.82), (3.6, 7.15), label="No", lx=-0.20, ly=0.10)
    _fc_edge(ax, (7.1, 7.58), (6.8, 7.14), label="Yes", lx=0.24)
    _fc_edge(ax, (6.7, 6.36), (6.7, 5.97))
    _fc_edge(ax, (6.1, 4.86), (5.8, 4.49), label="No", lx=-0.24)
    _fc_edge(ax, (4.7, 3.46), (3.1, 2.92), label="Yes", lx=-0.28)
    _fc_edge(ax, (6.1, 3.46), (6.3, 2.90), label="No", lx=0.24)
    _fc_edge(ax, (6.4, 2.00), (6.4, 1.52))
    _fc_edge(ax, (4.38, 0.95), (3.82, 0.95), label="No", ly=0.20)
    _fc_edge(ax, (8.42, 0.95), (8.53, 0.95), label="Yes", lx=-0.06, ly=0.22)

    # Dashed loop-back curves cleanly outside boxes on far right
    _fc_edge(ax, (8.87, 5.40), (9.97, 8.15), label="Yes (Prune)", lx=0.48, ly=-0.15, dashed=True, rad=0.25)
    _fc_edge(ax, (11.27, 0.95), (10.15, 8.15), label="Next step", lx=0.60, ly=0.0, dashed=True, rad=0.22)

    export_figure(fig, ROOT / "task3" / "system_architecture", dpi=300)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Task 4: reasoning_flowchart (Classic vertical flowchart matching Task 2)
# ══════════════════════════════════════════════════════════════════════════════
def make_reasoning_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 10.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 15.2)
    ax.axis("off")

    # Stage I: Pre-search rules R1-R2
    _fc_oval(ax, 3.8, 14.35, 4.2, 0.88, "Input State Fact s0 & Goal s*\n(9-element 0-based tuple)")
    _fc_diamond(ax, 3.8, 12.85, 5.2, 1.18, "Rule R1: WellFormed(s0)?\nUnique integers {0..8}")
    _fc_rect(ax, 1.55, 11.30, 2.5, 0.74, "Reject Input:\nReturn 'error'", kind="error")
    _fc_diamond(ax, 5.6, 11.30, 4.8, 1.18, "Rule R2: Solvable(s0, s*)?\ninv(s0) == inv(s*) (mod 2)")
    _fc_rect(ax, 3.1, 9.75, 2.7, 0.76, "Prune Odd-Parity Half\nReturn 'unsolvable'", kind="error")
    _fc_rect(ax, 7.6, 9.75, 3.8, 0.88, "Initialize Priority Queue Q:\nBestCost={s0: 0}, Closed={}\nPush (f0, h0, seq=0, s0)", kind="start")

    # Stage II: Search-loop inference R3-R8
    _fc_rect(ax, 7.6, 8.20, 3.7, 0.78, "Rule R7: Pop Best State u\nu = argmin (f, h, seq) from Q")
    _fc_diamond(ax, 7.6, 6.75, 4.6, 1.12, "Rule R5b: Stale Entry?\nClosedCost[u] <= g(u)")
    _fc_rect(ax, 3.0, 6.75, 2.5, 0.72, "Discard Duplicate\n(skip expansion)", kind="error")
    _fc_diamond(ax, 6.5, 5.30, 3.8, 1.06, "Rule R8: Goal(u)?\nDoes u equal s*?")
    _fc_rect(ax, 2.5, 3.90, 3.3, 0.84, "Goal Entailed:\nReconstruct optimal plan\nand halt", kind="success")
    _fc_rect(ax, 6.8, 3.90, 3.8, 0.86, "Rules R3-R4: Applicable Moves\nBlankAt(u) -> valid children v\nClose u, exp += 1")
    _fc_diamond(ax, 6.8, 2.35, 4.4, 1.12, "Rule R5a: Better Path?\ng(u) + 1 < BestCost[v]")
    _fc_rect(ax, 3.0, 0.90, 2.7, 0.74, "Rule R5a: Prune Cycle\n(discard worse path)", kind="error")
    _fc_rect(ax, 7.4, 0.90, 3.9, 0.84, "Rule R6: Relax & Rank\nUpdate BestCost[v], Parent[v]\nPush (g'+h(v), h(v), seq++, v)", kind="start")

    # Edges
    _fc_edge(ax, (3.8, 13.90), (3.8, 13.45))
    _fc_edge(ax, (2.5, 12.28), (1.7, 11.69), label="No", lx=-0.22)
    _fc_edge(ax, (4.7, 12.28), (5.3, 11.89), label="Yes", lx=0.22)
    _fc_edge(ax, (4.4, 10.72), (3.4, 10.15), label="No", lx=-0.22)
    _fc_edge(ax, (6.6, 10.72), (7.3, 10.21), label="Yes", lx=0.24)
    _fc_edge(ax, (7.6, 9.29), (7.6, 8.61))
    _fc_edge(ax, (7.6, 7.79), (7.6, 7.33))
    _fc_edge(ax, (5.28, 6.75), (4.27, 6.75), label="Yes", ly=0.20)
    _fc_edge(ax, (7.0, 6.18), (6.6, 5.85), label="No", lx=-0.24)
    _fc_edge(ax, (5.1, 4.82), (3.3, 4.34), label="Yes", lx=-0.26)
    _fc_edge(ax, (6.6, 4.75), (6.7, 4.35), label="No", lx=0.24)
    _fc_edge(ax, (6.8, 3.45), (6.8, 2.93))
    _fc_edge(ax, (5.4, 1.82), (3.9, 1.29), label="No", lx=-0.24)
    _fc_edge(ax, (7.1, 1.78), (7.3, 1.34), label="Yes", lx=0.24)

    # Dashed loop-back curves cleanly outside boxes
    _fc_edge(ax, (9.37, 0.90), (9.47, 8.20), label="Next iteration", lx=0.55, ly=0.20, dashed=True, rad=0.28)
    _fc_edge(ax, (3.0, 7.13), (5.73, 8.20), label="Next", lx=-0.25, ly=0.22, dashed=True, rad=-0.24)

    export_figure(fig, ROOT / "task4" / "reasoning_flowchart", dpi=300)


if __name__ == "__main__":
    make_eval_charts()
    make_visual_output()
    make_system_architecture()
    make_reasoning_flowchart()
    print("All four figures exported cleanly.")
