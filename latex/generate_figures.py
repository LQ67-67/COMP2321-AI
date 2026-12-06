"""Build and export all coursework figures across Tasks 1 to 5.

- Tasks 1, 2, 3, and 4 compile authoritative TikZ standalone sources (.tex -> .pdf + .png).
- Task 5 renders quantitative Matplotlib evaluation charts (.svg + .pdf + .png).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#2B8A8E",
    "amber": "#C97A16",
    "red": "#B64342",
    "ink": "#1F2937",
    "muted": "#5C6672",
}

ROOT = Path(__file__).resolve().parent


def _compile_tikz(subdir: str, stem: str, dpi: int = 300) -> None:
    """Compile a standalone TikZ .tex file to .pdf and high-DPI .png."""
    work_dir = ROOT / subdir
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"],
        cwd=work_dir,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", f"{stem}.pdf", stem],
        cwd=work_dir,
        check=True,
    )


def make_state_space_diagram() -> None:
    _compile_tikz("task1", "state_space_diagram")


def make_astar_flowchart() -> None:
    _compile_tikz("task2", "astar_flowchart")


def make_system_architecture() -> None:
    _compile_tikz("task3", "system_architecture")


def make_visual_output() -> None:
    _compile_tikz("task3", "visual_output")


def make_reasoning_flowchart() -> None:
    _compile_tikz("task4", "reasoning_flowchart")


def make_eval_charts() -> None:
    """Generate Task 5 quantitative comparison figure (eval_charts.pdf/.png/.svg)."""
    depths = np.array([2, 4, 8, 9, 12, 18, 31])
    bfs_exp = np.array([5, 19, 94, 254, 977, 13164, 181347])
    astar_h1_exp = np.array([2, 4, 13, 17, 49, 840, 121528])
    astar_h2_exp = np.array([2, 4, 8, 9, 12, 252, 6744])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.32)

    # Panel a: Log-scale node expansions across depth
    ax1.set_yscale("log")
    ax1.plot(
        depths[:-1], bfs_exp[:-1],
        color=PALETTE["red"], lw=1.8, ls="--", marker="s", ms=4.6, label="BFS (uninformed)"
    )
    ax1.plot(depths[-2:], bfs_exp[-2:], color=PALETTE["red"], lw=1.3, ls=":", alpha=0.8)
    ax1.plot(
        depths[-1], bfs_exp[-1],
        marker="s", ms=5.4, mfc="white", mec=PALETTE["red"], mew=1.5, ls="none"
    )

    ax1.plot(
        depths[:-1], astar_h1_exp[:-1],
        color=PALETTE["amber"], lw=1.8, ls="-.", marker="^", ms=4.8, label="A* (Misplaced, $h_1$)"
    )
    ax1.plot(depths[-2:], astar_h1_exp[-2:], color=PALETTE["amber"], lw=1.3, ls=":", alpha=0.8)
    ax1.plot(
        depths[-1], astar_h1_exp[-1],
        marker="^", ms=5.6, mfc="white", mec=PALETTE["amber"], mew=1.5, ls="none"
    )

    ax1.plot(
        depths, astar_h2_exp,
        color=PALETTE["blue_main"], lw=2.2, ls="-", marker="o", ms=5.0, label="A* (Manhattan, $h_2$)"
    )

    ax1.axhline(50000, color=PALETTE["muted"], ls=":", lw=1.1)
    ax1.text(8.5, 22000, "Cap $E_{\\max} = 50{,}000$", fontsize=6.6, color=PALETTE["muted"], ha="center")

    ax1.text(30.2, 330000, "BFS: 181,347*", fontsize=6.8, color=PALETTE["red"], ha="right", fontweight="bold")
    ax1.text(
        28.5, 64000, "A*($h_1$): 121,528*", fontsize=6.8, color=PALETTE["amber"], ha="right", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85)
    )
    ax1.text(31.5, 420, "A*($h_2$): 6,744", fontsize=7.0, color=PALETTE["blue_main"], ha="right", fontweight="bold")

    ax1.set_xticks([2, 4, 8, 12, 18, 31])
    ax1.set_xlim(0.5, 33.5)
    ax1.set_ylim(1, 3500000)
    ax1.set_xlabel("Optimal solution depth $d^*$", fontsize=8, labelpad=3)
    ax1.set_ylabel("Expanded nodes (log scale)", fontsize=8)
    ax1.grid(axis="y", color="#E5E7EB", lw=0.6, alpha=0.7)
    ax1.legend(loc="upper left", fontsize=6.7, handlelength=2.2)
    ax1.text(-0.16, 1.04, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", color=PALETTE["ink"])

    # Panel b: Solution path length on hard cases
    categories = ["C7 ($d^* = 18$)", "C8 ($d^* = 31$)"]
    x = np.arange(len(categories))
    w = 0.24
    series = [
        ("A* ($h_2$, optimal)", [18, 31], PALETTE["blue_main"]),
        ("Greedy ($h_2$)", [46, 47], PALETTE["teal"]),
        ("Greedy ($h_1$)", [58, 63], PALETTE["amber"]),
    ]

    for i, (label, vals, color) in enumerate(series):
        offset = (i - 1) * w
        bars = ax2.bar(
            x + offset, vals, width=w * 0.92,
            color=color, edgecolor=PALETTE["ink"], linewidth=0.7, label=label
        )
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, v + 1.4, str(v),
                ha="center", va="bottom", fontsize=7, fontweight="bold", color=PALETTE["ink"]
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8)
    ax2.set_ylim(0, 88)
    ax2.set_xlabel("Hard benchmark cases", fontsize=8, labelpad=3)
    ax2.set_ylabel("Solution length (moves)", fontsize=8)
    ax2.grid(axis="y", color="#E5E7EB", lw=0.6, alpha=0.7)
    ax2.legend(loc="upper left", fontsize=6.7, handlelength=1.4)
    ax2.text(-0.16, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", color=PALETTE["ink"])

    ax1.text(
        0.01, -0.24,
        "*Open markers at $d^* = 31$ show unbounded counts (50,000-node limit hit under benchmark cap).",
        transform=ax1.transAxes, fontsize=6.3, color=PALETTE["muted"]
    )

    stem = ROOT / "task5" / "eval_charts"
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only == "task1":
        make_state_space_diagram()
    elif only == "task2":
        make_astar_flowchart()
    elif only == "task3":
        make_system_architecture()
        make_visual_output()
    elif only == "task4":
        make_reasoning_flowchart()
    elif only == "task5":
        make_eval_charts()
    else:
        make_state_space_diagram()
        make_astar_flowchart()
        make_system_architecture()
        make_visual_output()
        make_reasoning_flowchart()
        make_eval_charts()
    print(f"Exported figures ({only}) cleanly.")
