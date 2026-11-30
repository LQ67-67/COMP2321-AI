"""Generate publication-grade academic figures for Tasks 3, 4, and 5 using Matplotlib."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np
import sys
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


def _fc_diamond(ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str, kind: str = "decide") -> None:
    fc, ec, tc = FC_STYLE[kind]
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
    _fc_oval(ax, 3.8, 14.35, 4.1, 0.86, "Start: Input $s_0$, $s^*$, alg, $h$")
    _fc_diamond(ax, 3.8, 12.85, 5.1, 1.18, "validate_state($s_0$):\nUnique {0..8} grid?")
    _fc_rect(ax, 1.55, 11.30, 2.5, 0.74, "ValueError:\nInvalid format", kind="error")
    _fc_diamond(ax, 5.6, 11.30, 4.9, 1.18, "is_solvable($s_0$, $s^*$):\ninv($s_0$) == inv($s^*$) mod 2?")
    _fc_rect(ax, 3.1, 9.75, 2.7, 0.76, "Return 'unsolvable'\n(0 exp.)", kind="error")

    # Stage 2: Heuristic & Frontier Setup
    _fc_rect(ax, 7.6, 9.75, 3.9, 0.88, "Init Search Structures:\nEval $h$, BestCost={$s_0$:0}\nClosed={}, Push $(f_0,h_0,0,s_0)$", kind="start")

    # Stage 3: Graph Search Loop
    _fc_diamond(ax, 7.6, 8.15, 4.8, 1.16, "Queue Active & In Bounds?\n($E_{\\max}$=50k, $T_{\\max}$=10s)")
    _fc_rect(ax, 2.9, 6.75, 2.8, 0.76, "Return 'limit_reached'\nor 'timeout'", kind="error")
    _fc_rect(ax, 6.7, 6.75, 3.4, 0.74, "Pop $u=(f, h, \\mathrm{seq}, s)$\nfrom heapq / deque")
    _fc_diamond(ax, 6.7, 5.40, 4.3, 1.10, "ClosedCost[$u$] $\\leq g(u)$?\n(Stale duplicate)")
    _fc_diamond(ax, 5.7, 3.95, 3.4, 1.04, "Goal Test:\n$u = s^*$?")

    # Stage 4: Path Output vs Successor Relaxation
    _fc_rect(ax, 2.4, 2.45, 3.4, 0.86, "_reconstruct() & Result:\nReturn moves, $N_{\\mathrm{exp}}, N_{\\mathrm{gen}}$, ms", kind="success")
    _fc_rect(ax, 6.4, 2.45, 3.7, 0.86, "Close $u$ & get_successors:\nClosedCost[$u$]=$g(u)$, exp+=1\nGen. U, D, L, R children $v$")
    _fc_diamond(ax, 6.4, 0.95, 4.1, 1.10, "$g(u)+1 <$ BestCost[$v$]?\n(Better path)")
    _fc_rect(ax, 2.4, 0.95, 2.8, 0.74, "Prune Worse Path\n(Skip child $v$)", kind="error")
    _fc_rect(ax, 10.05, 0.95, 2.75, 0.86, "Update & Push $v$:\nSet BestCost, Parent\nPush $(f', h', \\mathrm{seq}\\!+\\!+, v)$", kind="start")

    # Edges (matched cleanly to node borders)
    _fc_edge(ax, (3.8, 13.91), (3.8, 13.45))
    _fc_edge(ax, (2.55, 12.56), (1.65, 11.68), label="No", lx=-0.24)
    _fc_edge(ax, (4.85, 12.51), (5.40, 11.88), label="Yes", lx=0.24)
    _fc_edge(ax, (4.45, 10.97), (3.35, 10.14), label="No", lx=-0.24)
    _fc_edge(ax, (6.75, 10.97), (7.35, 10.20), label="Yes", lx=0.26)
    _fc_edge(ax, (7.6, 9.30), (7.6, 8.74))
    _fc_edge(ax, (5.85, 7.90), (3.65, 7.14), label="No", lx=-0.22, ly=0.10)
    _fc_edge(ax, (7.15, 7.68), (6.80, 7.13), label="Yes", lx=0.24)
    _fc_edge(ax, (6.7, 6.37), (6.7, 5.96))
    _fc_edge(ax, (6.15, 4.98), (5.80, 4.48), label="No", lx=-0.24)
    _fc_edge(ax, (4.75, 3.62), (3.05, 2.89), label="Yes", lx=-0.28)
    _fc_edge(ax, (6.05, 3.55), (6.30, 2.89), label="No", lx=0.24)
    _fc_edge(ax, (6.4, 2.01), (6.4, 1.51))
    _fc_edge(ax, (4.34, 0.95), (3.81, 0.95), label="No", ly=0.20)
    _fc_edge(ax, (8.44, 0.95), (8.67, 0.95), label="Yes", lx=-0.02, ly=0.22)

    # Dashed loop-back curves cleanly outside boxes on far right
    _fc_edge(ax, (8.86, 5.40), (9.98, 8.15), label="Yes (Prune)", lx=0.48, ly=-0.15, dashed=True, rad=0.25)
    _fc_edge(ax, (11.43, 0.95), (10.02, 8.15), label="Next step", lx=0.58, ly=0.0, dashed=True, rad=0.22)

    export_figure(fig, ROOT / "task3" / "system_architecture", dpi=600)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Task 4: reasoning_flowchart (Classic vertical flowchart matching Task 2)
# ══════════════════════════════════════════════════════════════════════════════
def make_reasoning_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 10.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 15.2)
    ax.axis("off")

    # Stage I: Pre-search rules R1-R2
    _fc_oval(ax, 3.8, 14.35, 4.1, 0.86, "Input $s_0$ & Goal $s^*$\n(9-element tuple)")
    _fc_diamond(ax, 3.8, 12.85, 5.1, 1.18, "Rule R1: WellFormed($s_0$)?\nUnique integers {0..8}")
    _fc_rect(ax, 1.55, 11.30, 2.5, 0.74, "Reject Input:\nReturn 'error'", kind="error")
    _fc_diamond(ax, 5.6, 11.30, 4.9, 1.18, "Rule R2: Solvable($s_0, s^*$)?\ninv($s_0$) == inv($s^*$) mod 2")
    _fc_rect(ax, 3.1, 9.75, 2.7, 0.76, "Prune Odd Parity\nReturn 'unsolvable'", kind="error")
    _fc_rect(ax, 7.6, 9.75, 3.8, 0.88, "Init Queue $Q$:\nBestCost={$s_0$:0}, Closed={}\nPush $(f_0, h_0, 0, s_0)$", kind="start")

    # Stage II: Search-loop inference R3-R8
    _fc_rect(ax, 7.6, 8.20, 3.7, 0.78, "Rule R7: Pop Best $u$\n$u = \\arg\\min(f, h, \\mathrm{seq})$")
    _fc_diamond(ax, 7.6, 6.75, 4.6, 1.12, "Rule R5b: Stale Entry?\nClosedCost[$u$] $\\leq g(u)$")
    _fc_rect(ax, 3.0, 6.75, 2.5, 0.72, "Discard Duplicate\n(Skip expansion)", kind="error")
    _fc_diamond(ax, 6.5, 5.30, 3.8, 1.06, "Rule R8: Goal($u$)?\n$u = s^*$?")
    _fc_rect(ax, 2.5, 3.90, 3.3, 0.82, "Goal Entailed:\nReconstruct optimal plan", kind="success")
    _fc_rect(ax, 6.8, 3.90, 3.8, 0.86, "Rules R3–R4: Moves\nBlankAt($u$) $\\to$ children $v$\nClose $u$, exp += 1")
    _fc_diamond(ax, 6.8, 2.35, 4.4, 1.12, "Rule R5a: Better Path?\n$g(u) + 1 <$ BestCost[$v$]")
    _fc_rect(ax, 3.0, 0.90, 2.7, 0.74, "Rule R5a: Prune Cycle\n(Discard worse path)", kind="error")
    _fc_rect(ax, 7.4, 0.90, 3.9, 0.84, "Rule R6: Relax & Rank\nSet BestCost, Parent\nPush $(g'+h(v), h(v), \\mathrm{seq}\\!+\\!+, v)$", kind="start")

    # Edges
    _fc_edge(ax, (3.8, 13.91), (3.8, 13.45))
    _fc_edge(ax, (2.55, 12.56), (1.65, 11.68), label="No", lx=-0.24)
    _fc_edge(ax, (4.85, 12.51), (5.40, 11.88), label="Yes", lx=0.24)
    _fc_edge(ax, (4.45, 10.97), (3.35, 10.14), label="No", lx=-0.24)
    _fc_edge(ax, (6.75, 10.97), (7.35, 10.20), label="Yes", lx=0.26)
    _fc_edge(ax, (7.6, 9.30), (7.6, 8.60))
    _fc_edge(ax, (7.6, 7.80), (7.6, 7.32))
    _fc_edge(ax, (5.29, 6.75), (4.26, 6.75), label="Yes", ly=0.20)
    _fc_edge(ax, (7.00, 6.32), (6.60, 5.84), label="No", lx=-0.24)
    _fc_edge(ax, (5.15, 4.91), (3.30, 4.32), label="Yes", lx=-0.26)
    _fc_edge(ax, (6.60, 4.78), (6.72, 4.34), label="No", lx=0.24)
    _fc_edge(ax, (6.8, 3.46), (6.8, 2.92))
    _fc_edge(ax, (5.40, 1.98), (3.90, 1.28), label="No", lx=-0.24)
    _fc_edge(ax, (7.10, 1.85), (7.32, 1.33), label="Yes", lx=0.24)

    # Dashed loop-back curves cleanly outside boxes
    _fc_edge(ax, (9.36, 0.90), (9.46, 8.20), label="Next iteration", lx=0.55, ly=0.20, dashed=True, rad=0.28)
    _fc_edge(ax, (3.0, 7.12), (5.74, 8.20), label="Next", lx=-0.25, ly=0.22, dashed=True, rad=-0.24)

    export_figure(fig, ROOT / "task4" / "reasoning_flowchart", dpi=600)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Task 2: astar_flowchart (Original classic vertical style, shortened text)
# ══════════════════════════════════════════════════════════════════════════════
def make_astar_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 12.2))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 19.3)
    ax.axis("off")

    # Pre-validation & initialization
    _fc_oval(ax, 3.4, 18.45, 3.6, 0.84, "Start: Input $s_0$, $s^*$, $h$")
    _fc_diamond(ax, 3.4, 16.85, 4.5, 1.18, "Valid 3×3 Grid?\nPermutation of {0..8}")
    _fc_rect(ax, 1.45, 15.30, 2.5, 0.74, "Error:\nInvalid Format", kind="error")
    _fc_diamond(ax, 5.3, 15.30, 4.8, 1.20, "Parity Matches?\ninv($s_0$) == inv($s^*$) (mod 2)")
    _fc_rect(ax, 3.1, 13.75, 2.8, 0.74, "Unsolvable\n(Parity Mismatch)", kind="error")
    _fc_rect(ax, 7.3, 13.75, 4.0, 0.92, "Init Queue & Tables:\nPush $(f_0, h_0, 0, s_0)$ to PQ\nBestCost[$s_0$]=0, Closed={}", kind="start")

    # Search loop
    _fc_diamond(ax, 7.3, 12.05, 3.8, 1.04, "Frontier Empty?")
    _fc_rect(ax, 2.1, 10.75, 2.8, 0.74, "Failure:\nNo Path (Empty)", kind="error")
    _fc_diamond(ax, 5.7, 10.65, 4.1, 1.12, "Limits Exceeded?\nTimeout / Max Exp.")
    _fc_rect(ax, 2.6, 9.20, 2.9, 0.74, "Timeout / Failure:\nLimit Reached", kind="error")
    _fc_rect(ax, 6.6, 9.20, 3.6, 0.80, "Pop Min-$f$ Node $u$\n$(f, h, \\mathrm{seq}, s)$ from PQ")
    _fc_diamond(ax, 6.6, 7.75, 4.1, 1.12, "Closed[$s$] $\\leq g(s)$?\n(Stale duplicate)")
    _fc_diamond(ax, 5.9, 6.30, 3.4, 1.06, "Goal Test:\n$s = s^*$?", kind="success")
    _fc_rect(ax, 2.8, 4.90, 3.1, 0.78, "Optimal Path Found\nBacktrace Parents", kind="success")
    _fc_rect(ax, 6.7, 4.90, 3.5, 0.78, "Close $s$: Closed[$s$] = $g(s)$\nexp += 1")
    _fc_rect(ax, 6.7, 3.68, 3.5, 0.78, "Expand Successors $(a, v)$\n$g(v) = g(s) + 1$")
    _fc_diamond(ax, 6.7, 2.28, 4.2, 1.12, "$g(v) <$ BestCost[$v$]?\n(Better path)")
    _fc_rect(ax, 8.5, 0.70, 3.8, 0.92, "Update & Push Child $v$:\nSave BestCost, Parent\nPush $(f, h, \\mathrm{seq}\\!+\\!+, v)$ to PQ", kind="start")

    # Spine & branch edges (exact diamond/box border contacts)
    _fc_edge(ax, (3.4, 18.02), (3.4, 17.46))
    _fc_edge(ax, (2.25, 16.55), (1.55, 15.69), label="No", lx=-0.28, ly=0.05)
    _fc_edge(ax, (4.55, 16.55), (5.05, 15.86), label="Yes", lx=0.28, ly=0.05)
    _fc_edge(ax, (4.10, 15.00), (3.30, 14.14), label="No", lx=-0.28, ly=0.05)
    _fc_edge(ax, (6.45, 14.99), (7.10, 14.23), label="Yes", lx=0.28, ly=0.05)
    _fc_edge(ax, (7.3, 13.28), (7.3, 12.59))
    _fc_edge(ax, (5.85, 11.92), (3.45, 11.14), label="Yes", lx=-0.20, ly=0.14)
    _fc_edge(ax, (6.65, 11.71), (6.05, 11.12), label="No", lx=0.30, ly=-0.04)
    _fc_edge(ax, (4.55, 10.37), (3.20, 9.59), label="Yes", lx=-0.28, ly=0.08)
    _fc_edge(ax, (6.20, 10.22), (6.50, 9.62), label="No", lx=0.28, ly=0.02)
    _fc_edge(ax, (6.6, 8.79), (6.6, 8.33))
    _fc_edge(ax, (6.15, 7.31), (5.95, 6.84), label="No", lx=-0.28, ly=0.02)
    _fc_edge(ax, (4.95, 5.99), (3.40, 5.31), label="Yes", lx=-0.28, ly=0.08)
    _fc_edge(ax, (6.35, 5.97), (6.60, 5.31), label="No", lx=0.28, ly=0.04)
    _fc_edge(ax, (6.7, 4.50), (6.7, 4.09))
    _fc_edge(ax, (6.7, 3.28), (6.7, 2.86))
    _fc_edge(ax, (7.45, 1.92), (8.25, 1.18), label="Yes", lx=0.28, ly=0.06)

    # Dashed loop-back curves cleanly outside boxes on right
    _fc_edge(ax, (8.66, 7.75), (8.98, 11.92), label="Yes (Prune)", lx=0.52, ly=-0.10, dashed=True, rad=0.22)
    _fc_edge(ax, (8.81, 2.28), (9.22, 12.05), label="No (Prune)", lx=0.96, ly=0.10, dashed=True, rad=0.24)
    _fc_edge(ax, (10.42, 0.70), (8.94, 12.18), label="Next", lx=1.24, ly=0.0, dashed=True, rad=0.23)

    export_figure(fig, ROOT / "task2" / "astar_flowchart", dpi=600)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only == "task2":
        make_astar_flowchart()
        print("Task 2 flowchart exported cleanly.")
    elif only == "flowcharts":
        make_astar_flowchart()
        make_system_architecture()
        make_reasoning_flowchart()
        print("Task 2, 3, and 4 flowcharts exported cleanly.")
    else:
        make_eval_charts()
        make_visual_output()
        make_system_architecture()
        make_reasoning_flowchart()
        make_astar_flowchart()
        print("All five figures exported cleanly.")
