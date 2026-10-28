# Eightfold 8-Puzzle Search Studio

Interactive 8-Puzzle solver and search visualizer for COMP2321 coursework.

## Run

Use Python 3.13 or later with Tkinter available:

```bash
python visualizer.py
```

The solver can also run from the command line:

```bash
python agent.py "1 2 3 5 0 6 4 7 8" --algorithm astar --heuristic manhattan
```

No third-party Python packages are required.

## Interface

- Use a restrained Apple-inspired desktop style: system typography, soft gray canvas, white cards, rounded tiles, and macOS system blue accents.
- Keep the solve controls visible beside board setup; scroll the left panel to reach additional settings on shorter screens.
- Edit the board by sliding adjacent tiles into the blank.
- Load preset, solvable, and unsolvable boards; create a random solvable board by legal moves.
- Select BFS, Greedy Best-First Search, or A*.
- Select Manhattan distance or misplaced tiles for heuristic search.
- Inspect solution playback, search events, frontier size, and the first levels of the state-space tree.
- Read short explanations of the state model, heuristics, and inversion-parity check.

The solver records solution length, expanded and generated states, runtime, and whether the method guarantees an optimal path. Search trace is capped to keep the interface responsive on large searches.
