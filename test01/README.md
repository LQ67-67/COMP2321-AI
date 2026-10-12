# 8-Puzzle Search Studio

A polished, native-desktop educational AI search studio and problem-solving agent designed for exploring state-space search algorithms, heuristic evaluation, and reproducible empirical benchmarking on the 8-Puzzle problem.

Built for **COMP2321 Artificial Intelligence Coursework** with a native desktop interface inspired by macOS Human Interface Guidelines.

---

## 1. Project Overview

The 8-Puzzle is a classical AI state-space search benchmark consisting of eight numbered tiles and one empty space (`0`) on a $3 \times 3$ grid. The objective is to transition from an arbitrary starting state to the canonical goal state:

```text
1  2  3
4  5  6
7  8  _
Internal: (1, 2, 3, 4, 5, 6, 7, 8, 0)
```

The application combines four core capabilities:
1. **Native Desktop Studio**: Clean macOS-inspired layout with a sidebar preset navigator, signature 3x3 interactive puzzle board, compact media playback bar, and row-by-row inspector specification table.
2. **AI Search Engine**: Implements Breadth-First Search (BFS), Greedy Best-First Search, and A* Search with full metrics tracking.
3. **Multi-Faceted Visualizer**:
   - **Board View**: High-contrast, interactive $3 \times 3$ board with goal placement indicators and last-move tracking.
   - **Solution Playback**: Animated forward/backward step-by-step playback with speed slider.
   - **Inspector Table**: Native row-by-row performance and heuristic metric display (runtime in ms, memory in KB, node counts, solvability parity).
4. **Self-Contained Agent & Coursework Report**: Complete agent logic inside `agent.py` adhering to all strict submission constraints (pure Python built-ins, zero 3rd-party dependencies).

---

## 2. Technology Stack & Architectural Decisions

- **Primary Language**: Python 3.13
- **GUI Framework**: Native Python Tkinter (`ttk` + custom Canvas visualizers)
  - *Zero External GUI Binaries*: Seamless local execution across macOS, Windows, and Linux.
  - *High-Performance Canvas*: Coordinate-based hierarchical tree layout with zoom/pan and windowed node limits ($N \le 120$) to prevent UI freezing.
  - *Decoupled Design*: Core search algorithms, heuristics, and domain logic are 100% decoupled from Tkinter, allowing completely headless testing and benchmarking.
- **Plotting & Analytics**: Matplotlib 3.11 (headless `Agg` backend for chart generation)
- **Automated Verification**: `pytest 9.1` (53 tests with 100% pass rate)

Detailed design rationale is documented in [`docs/architecture.md`](docs/architecture.md).

---

## 3. Repository Structure

```text
test01/
├── AGENTS.md                  # Comprehensive project specification & rubric
├── README.md                  # Main documentation and user guide
├── pyproject.toml             # Project dependencies and pytest configuration
├── requirements.txt           # Standard pip package requirements
├── main.py                    # Root entrypoint launcher
├── data/
│   └── test_cases.json        # Standardized graded test cases (Trivial -> Hard)
├── docs/
│   ├── architecture.md        # Architecture Decision Record (ADR)
│   ├── algorithms.md          # Classical AI search theory & heuristic proofs
│   ├── experiments.md         # Empirical benchmark results and in-depth analysis
│   └── implementation_plan.md # Development phases 0 through 8 roadmap
├── results/
│   ├── benchmark_results.csv  # Empirical measurements across all test cases
│   └── benchmark_summary.png  # Comparative Matplotlib bar charts
├── src/
│   └── eight_puzzle/
│       ├── __init__.py
│       ├── models.py          # State, SearchEvent, and SearchResult models
│       ├── puzzle.py          # Move mechanics, inversion logic, solvability
│       ├── heuristics.py      # Manhattan Distance, Misplaced Tiles
│       ├── algorithms.py      # BFS, Greedy Best-First, A* implementations
│       ├── search_events.py   # Event dispatcher and snapshot timeline
│       ├── search_controller.py # Threaded execution and cancellation
│       ├── benchmark.py       # Benchmark suite, CSV & chart generator
│       ├── main.py            # Tkinter application UI
│       └── visualization/     # UI presentation widgets
│           ├── __init__.py
│           ├── board_view.py  # 3x3 interactive puzzle board
│           ├── search_view.py # Node inspector and frontier queue viewer
│           ├── tree_view.py   # Interactive search tree graph
│           └── statistics_view.py # Real-time metrics dashboard
└── tests/                     # Comprehensive test suite (53 unit tests)
    ├── test_puzzle.py         # State validation, transitions, solvability
    ├── test_heuristics.py     # Admissibility, consistency, edge cases
    ├── test_bfs.py            # BFS optimality, cancellation, limits
    ├── test_greedy.py         # Greedy behavior, valid paths
    ├── test_astar.py          # A* optimality, state reopening, vs BFS
    ├── test_search_events.py  # Event sequence and bidirectional history
    ├── test_controller.py     # Threaded execution, queue polling
    └── test_benchmark.py      # Benchmark runner and chart validation
```

---

## 4. Installation and Execution

### 4.1 Prerequisites
- Python 3.13 or newer
- Virtual environment tool (`venv` or `uv`)

### 4.2 Setup
```bash
# Clone and enter directory
cd test01

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4.3 Running the Interactive Application
```bash
# Launch the native desktop studio
python3 agent.py
# or via the root entrypoint
python3 main.py
```

### 4.4 Running Benchmarks & Tests (Pure Standard Library, 0 Dependencies)
```bash
# Run headless empirical benchmark table
python3 agent.py --benchmark

# Run complete 10-point unit test suite
python3 test_agent.py
```

---

## 5. Core AI Search Algorithms

| Algorithm | Evaluation Function | Frontier | Guaranteed Optimal? | Key Characteristic |
| :--- | :---: | :---: | :---: | :--- |
| **Breadth-First Search (BFS)** | $f(n) = \text{depth}(n)$ | FIFO Queue | **Yes** (unit cost) | Blind exploration; high memory $O(b^d)$; optimal baseline |
| **Greedy Best-First Search** | $f(n) = h(n)$ | Min-Priority Heap | **No** | Aggressively pursues goal; fast but prone to long suboptimal detours |
| **A* Search** | $f(n) = g(n) + h(n)$ | Min-Priority Heap | **Yes** (admissible $h$) | Balances past cost $g$ and remaining estimate $h$; minimal expansions |

### Heuristic Functions
- **Misplaced Tiles ($h_1$)**: Number of numbered tiles not in their goal position.
  - *Admissible*: Each misplaced tile must move at least once ($h_1(n) \le h^*(n)$).
- **Manhattan Distance ($h_2$)**: Sum of vertical and horizontal grid distances of each tile from its goal slot.
  - *Admissible & Consistent*: A single move displaces one tile by 1 grid step ($\|h(n) - h(n')\| \le 1$).
  - *Dominance*: $h_2(n) \ge h_1(n)$ for all states, guaranteeing that A* with Manhattan explores fewer or equal states than with Misplaced tiles.

Complete mathematical explanations and proofs are in [`docs/algorithms.md`](docs/algorithms.md).

---

## 6. Empirical Benchmark Results

Evaluated on macOS with Python 3.13.5 across identical initial states:

| Test Case | Optimal Depth | Algorithm (Heuristic) | Status | Moves | Nodes Expanded | Peak Frontier | Runtime |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **TC_04_MOVES** | 4 | BFS (Uninformed) | SUCCESS | 4 | 33 | 45 | 0.8 ms |
| | | A* (Manhattan) | SUCCESS | 4 | 5 | 9 | 0.5 ms |
| | | Greedy (Manhattan) | SUCCESS | 4 | 5 | 9 | 0.2 ms |
| **TC_14_MOVES** | 12 | BFS (Uninformed) | SUCCESS | 12 | 1,612 | 2,351 | 84.5 ms |
| | | A* (Manhattan) | SUCCESS | 12 | 13 | 22 | 1.4 ms |
| | | A* (Misplaced) | SUCCESS | 12 | 50 | 77 | 4.8 ms |
| **TC_20_MOVES** | 18 | BFS (Uninformed) | SUCCESS | **18** | **19,857** | **29,296** | **1,122.0 ms** |
| | | A* (Manhattan) | SUCCESS | **18** | **253** | **379** | **25.9 ms** |
| | | A* (Misplaced) | SUCCESS | **18** | **841** | **1,272** | **96.9 ms** |
| | | Greedy (Manhattan) | SUCCESS | **46** | 252 | 370 | 12.1 ms |
| **TC_UNSOLVABLE** | N/A | All Algorithms | **UNSOLVABLE** | 0 | 0 | 0 | **0.0 ms** |

### Key Takeaways:
1. **A* vs. BFS Efficiency**: On `TC_20_MOVES`, A* (Manhattan) found the exact same optimal 18-move path as BFS while expanding **253 nodes vs. 19,857 nodes**—a **98.7% reduction** in search expansions.
2. **Greedy Detours**: Greedy Best-First found a 46-move path on `TC_20_MOVES`—more than **2.5x longer** than optimal.
3. **Solvability Check**: Unsolvable states are identified instantly in **0.0 ms** via tile inversion parity check, eliminating endless combinatorial looping.

Detailed empirical analysis is in [`docs/experiments.md`](docs/experiments.md).

---

## 7. Verification & Testing

The project maintains 100% test coverage across 53 automated unit tests:
```bash
============================== 53 passed in 18.37s ==============================
```
- Puzzle invariants, inversion counting, and random scrambling.
- Admissibility, consistency, and dominance of heuristics.
- Search optimality comparison (BFS == A* Manhattan == A* Misplaced).
- State reopening, stale heap entry pruning, cooperative cancellation.
- Thread-safe UI queue and bidirectional event history navigation.
- Headless benchmark execution and chart creation.

---

## 8. Limitations and Future Work

- **Higher Puzzle Dimensions**: Extending from 3x3 (8-Puzzle) to 4x4 (15-Puzzle) would require IDA* (Iterative Deepening A*) and Pattern Database heuristics due to state space scale ($10^{13}$ states).
- **Alternative Algorithms**: Adding Iterative Deepening Search (IDS) and Weighted A* ($w > 1.0$) for sub-optimal bounded search exploration.
