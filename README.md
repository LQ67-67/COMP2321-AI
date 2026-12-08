# Eightfold 8-Puzzle Search Studio

Classical AI search solver and interactive Tkinter visualizer for the **COMP2321 Artificial Intelligence** coursework (`8-Puzzle`).

## Requirements

- Python 3.11+ with standard-library `tkinter` (zero third-party runtime dependencies).

## Quick Start

Launch the interactive desktop interface:

```bash
python3 main.py
```

Run single-board search, multi-algorithm comparison, or the full 9-board benchmark suite from the command line:

```bash
# Solve one board with A* and Manhattan distance
python3 agent.py "1 2, 3, 5, 0, 6, 4, 7, 8" --algorithm astar --heuristic manhattan --track-memory

# Compare all 5 setups (BFS, Greedy h1/h2, A* h1/h2) on one board
python3 agent.py "8 6 7 2 5 4 3 0 1" --compare --runs 5

# Run the full C1-C9 benchmark suite (Task 3 Table 2)
python3 agent.py --suite --runs 5

# Reproduce the 1,000-board random evaluation (Task 5 Table 2, seed=2321)
python3 agent.py --random-benchmark 1000 --seed 2321 --unbounded-median
```

Run the automated test suite:

```bash
python3 -m unittest discover -s tests -v
```

## Project Structure

- `agent.py` — State validation, inversion-parity check, move generation, BFS / Greedy / $A^*$ search, and CLI benchmark tools.
- `visualizer.py` — Desktop GUI with interactive tile sliding, `C1`–`C9` presets, custom board loader, step-by-step playback, `SearchEvent` trace viewer, state-space tree, and live comparison chart.
- `main.py` — Desktop application launcher.
- `tests/test_coursework.py` — Unit, optimality, dominance, and reproducibility tests.
- `latex/task1`–`latex/task5` — LaTeX source files, standalone vector/raster diagrams (`.pdf`/`.png`), and compiled PDF reports for Tasks 1–5.
