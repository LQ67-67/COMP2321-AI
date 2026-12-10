# Eightfold 8-Puzzle Search Studio

**COMP2321 Artificial Intelligence Coursework** · University of Southampton · Author: **Qi Liu**

[https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square]
[https://img.shields.io/badge/Dependencies-Zero%20(Stdlib%20Only]-brightgreen?style=flat-square)
[https://img.shields.io/badge/GUI-Tkinter%20Desktop%20Studio-orange?style=flat-square]
[https://img.shields.io/badge/Reports-5%20LaTeX%20PDFs-lightgrey?style=flat-square]

An 8-Puzzle state-space search solver, interactive Tkinter desktop visualizer, and five-part academic evaluation suite built entirely with the Python standard library. The project formalizes the 8-Puzzle, implements **BFS**, **Greedy Best-First Search**, and **$A^*$** with admissible heuristics (**Misplaced Tiles $h_1$** and **Manhattan Distance $h_2$**), and benchmarks them across preset and random boards.

<p align="center">
  <img src="latex/task3/gui_screenshot.png" alt="Eightfold 8-Puzzle Search Studio GUI" width="82%">
</p>

---

## Coursework Navigation (For Assessors)

Use the map below to jump directly to each coursework deliverable, compiled PDF report, LaTeX source, and supporting code.

| Deliverable                          | Report PDF                                                                       | LaTeX Source                                                                     | Key Artifacts & Focus                                                                                                                     |
| :----------------------------------- | :------------------------------------------------------------------------------- | :------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| **Task 1: Problem Definition**       | [task1_problem_definition.pdf](latex/task1/task1_problem_definition.pdf)         | [task1_problem_definition.tex](latex/task1/task1_problem_definition.tex)         | 6-tuple formulation, parity invariant, environment traits, [state-space diagram](latex/task1/state_space_diagram.pdf)                     |
| **Task 2: Algorithm Design**         | [task2_algorithm_design.pdf](latex/task2/task2_algorithm_design.pdf)             | [task2_algorithm_design.tex](latex/task2/task2_algorithm_design.tex)             | BFS / Greedy / $A^*$ pseudocode, [A\* control flowchart](latex/task2/astar_flowchart.pdf), admissibility & dominance                      |
| **Task 3: Implementation & Results** | [task3_implementation_results.pdf](latex/task3/task3_implementation_results.pdf) | [task3_implementation_results.tex](latex/task3/task3_implementation_results.tex) | [agent.py](agent.py), [visualizer.py](visualizer.py), [architecture](latex/task3/system_architecture.pdf), `C1`–`C9` benchmarks, GUI tabs |
| **Task 4: Knowledge & Reasoning**    | [task4_knowledge_reasoning.pdf](latex/task4/task4_knowledge_reasoning.pdf)       | [task4_knowledge_reasoning.tex](latex/task4/task4_knowledge_reasoning.tex)       | First-order logic rules, production rules `R1`–`R10`, `C3` inference trace, `solve()` code                                                |
| **Task 5: Evaluation & Ethics**      | [task5_evaluation_ethics.pdf](latex/task5/task5_evaluation_ethics.pdf)           | [task5_evaluation_ethics.tex](latex/task5/task5_evaluation_ethics.tex)           | 1,000-board random evaluation (`seed=2321`), [eval charts](latex/task5/eval_charts.pdf), API transparency & ethics                        |
| **Source Code & Tests**              | —                                                                                | —                                                                                | [main.py](main.py), [agent.py](agent.py), [visualizer.py](visualizer.py), [tests/test_coursework.py](tests/test_coursework.py)            |

---

## How the Solver Works

1. **Board Representation & Parity Guard (`agent.py`)**  
   Each $3 \times 3$ board is stored as an immutable 9-element tuple `(s0, ..., s8)` (`0` = blank) for $\mathcal{O}(1)$ dictionary hashing. Before allocating search structures, `is_solvable()` checks inversion parity ($\mathrm{inv}(s) \bmod 2$). Any odd-parity board is rejected immediately in **0 expansions**.

2. **Search Strategies & Tie-Breaking**
   - **BFS (`bfs`)**: Explores boards level by level in a `deque`; guarantees shortest paths under unit step cost ($c = 1$), at high memory cost on deep boards.
   - **Greedy Best-First (`greedy`)**: Orders a min-heap by $h(n)$ alone; fast on hard boards, but sacrifices optimality.
   - **$A^*$ Graph Search (`astar`)**: Orders a min-heap by $f(n) = g(n) + h(n)$ with deterministic tie-breaking `(priority, h, seq, board)` and lazy duplicate skipping via `closed_cost`.

3. **Heuristics**
   - **Misplaced Tiles ($h_1$)**: Counts numbered tiles (`1`–`8`) not in their goal cell. Admissible, but ignores distance.
   - **Manhattan Distance ($h_2$)**: Sums row and column steps from each tile to its goal cell. Admissible, consistent, and strictly dominates $h_1$ ($h_2(s) \ge h_1(s)$).

---

## Key Benchmark Results

Evaluated under the coursework cap $E_{\max} = 50{,}000$ expansions and $T_{\max} = 10.0\,\text{s}$:

| Configuration      | `C7` ($d^*=18$) Exp / Moves | `C8` ($d^*=31$) Exp / Moves | 1,000 Random Boards (`seed=2321`) Solved / Optimal / Median Exp |
| :----------------- | :-------------------------: | :-------------------------: | :-------------------------------------------------------------: |
| **BFS**            |         13,164 / 18         |          Cap\* / —          |                      35.7% / 100% / 70,631                      |
| **Greedy ($h_1$)** |          492 / 58           |          353 / 63           |                        100% / 2.4% / 716                        |
| **Greedy ($h_2$)** |          274 / 46           |          104 / 47           |                        100% / 5.2% / 335                        |
| **$A^*$ ($h_1$)**  |          840 / 18           |          Cap\* / —          |                      97.2% / 100% / 6,746                       |
| **$A^*$ ($h_2$)**  |        **252 / 18**         |       **6,744 / 31**        |                      **100% / 100% / 484**                      |

_\*Uncapped `C8` requires `181,347` expansions for BFS (`64.44 MiB` traced memory) and `121,528` for $A^_(h_1)$, versus `6,744` expansions (`2.86 MiB`) for $A^*(h_2)$.\*

---

## Quick Start

**Requirements:** Python **3.11+** with standard-library `tkinter` (no `pip install` needed).

```bash
# 1. Launch the interactive desktop studio (presets C1-C9, search tree, frontier charts, playback)
python3 main.py

# 2. Solve a single board via CLI (with memory tracking)
python3 agent.py "1 2 3 5 0 6 4 7 8" --algorithm astar --heuristic manhattan --track-memory

# 3. Compare all 5 configurations on the 31-move Hard board (C8)
python3 agent.py "8 6 7 2 5 4 3 0 1" --compare --runs 5

# 4. Run the full C1-C9 benchmark suite (Task 3)
python3 agent.py --suite --runs 5

# 5. Reproduce the 1,000-board random evaluation (Task 5)
python3 agent.py --random-benchmark 1000 --seed 2321 --unbounded-median

# 6. Run automated unit, optimality, and dominance tests
python3 -m unittest discover -s tests -v
```

## Project Structure

```
COMP2321-AI/
├── main.py                      # Desktop GUI entry point
├── agent.py                     # Core 8-Puzzle solver, heuristics, parity check & CLI benchmarks
├── visualizer.py                # Tkinter desktop studio (board editor, tree, playback, charts)
├── pyproject.toml               # Project metadata (zero external runtime dependencies)
├── tests/
│   └── test_coursework.py       # Unit, optimality, dominance, and reproducibility tests
└── latex/
    ├── generate_figures.py      # Rebuilds TikZ diagrams and Task 5 Matplotlib charts
    ├── task1/                   # Task 1 report (.tex/.pdf) + state_space_diagram
    ├── task2/                   # Task 2 report (.tex/.pdf) + astar_flowchart
    ├── task3/                   # Task 3 report (.tex/.pdf) + architecture, trace & GUI screenshots
    ├── task4/                   # Task 4 report (.tex/.pdf)
    └── task5/                   # Task 5 report (.tex/.pdf) + eval_charts
```

## Key Files

| File / Directory              | Description                                                                                                                                                                        |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `agent.py`                    | State validation, inversion-parity check, move generation, **BFS / Greedy / A\*** search, and CLI benchmark tools.                                                                 |
| `visualizer.py`               | Desktop GUI with interactive tile sliding, `C1`–`C9` presets, custom board loader, step-by-step playback, `SearchEvent` trace viewer, state-space tree, and live comparison chart. |
| `main.py`                     | Desktop application launcher.                                                                                                                                                      |
| `tests/test_coursework.py`    | Unit, optimality, dominance, and reproducibility tests.                                                                                                                            |
| `latex/task1` – `latex/task5` | LaTeX source files, standalone vector/raster diagrams (`.pdf`/`.png`), and compiled PDF reports for Tasks 1–5.                                                                     |
