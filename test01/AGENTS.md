# 8-Puzzle AI Search Visualizer

## Project Specification, Architecture, Development Plan, and Acceptance Criteria

**Project type:** Interactive Classical AI Search Application
**Primary language:** Python
**Platform:** To be selected by Antigravity after evaluating the requirements
**Target users:** Computer science students, AI learners, and technical interviewers
**Primary goals:** University coursework, AI algorithm education, and professional portfolio development
**Development approach:** Incremental implementation, test-driven verification where practical, and evidence-based completion

---

# 1. Project Mission

Build a complete, interactive 8-Puzzle AI Search Visualizer that demonstrates how classical artificial intelligence algorithms explore a state space and find solutions.

The application must be more than a playable puzzle. It must allow users to understand what an algorithm is doing internally, why it chooses particular states, how it finds a solution, and how its performance differs from other algorithms.

The application should combine four major capabilities:

1. An interactive 8-Puzzle game.
2. An AI search engine implementing multiple classical search algorithms.
3. A real-time or replayable visualization of the search process, search tree, frontier, explored states, and final solution path.
4. A reproducible experimental environment for comparing algorithm performance.

The final project must be suitable for a university demonstration and a GitHub portfolio targeting AI Engineer or Machine Learning Engineer opportunities.

Prioritize algorithmic correctness, educational value, usability, maintainability, and reproducibility over unnecessary complexity.

# 2. Instructions for Antigravity

Before writing code, inspect the existing workspace and follow this specification.

Do not assume that the workspace is empty. Preserve useful existing code and configuration unless there is a clear reason to change them.

## 2.1 Initial planning

Before implementation:

1. Inspect the repository structure and existing files.
2. Check the available Python version and development environment.
3. Identify the operating system and relevant runtime constraints.
4. Evaluate the best application platform for the required interactive visualizations.
5. Propose a modular architecture.
6. Identify significant technical risks.
7. Present a concise implementation plan with phases and verification criteria.

If an important requirement is ambiguous and materially affects the architecture or project outcome, ask the user a direct question before committing to a costly design decision.

Do not ask questions that can reasonably be resolved through repository inspection, standard engineering practices, or the explicit requirements in this document.

Do not wait for approval for every minor implementation decision. Make sensible, documented decisions when requirements are sufficiently clear.

## 2.2 Implementation discipline

Implement the project incrementally.

After each development phase:

* Run the relevant tests.
* Inspect the implementation for correctness.
* Fix defects before proceeding.
* Summarize completed work and outstanding limitations.
* Report test results based on actual execution.
* Update the project documentation when behavior or architecture changes.

Do not claim that a feature is complete merely because code has been written.

Do not claim that tests pass unless they have actually been executed.

Do not replace working code unnecessarily or introduce unrelated changes.

---

# 3. Platform and Technology Selection

The user has not prescribed a GUI platform. Select the most appropriate platform based on the complete project requirements.

The application must use Python for the search engine and core puzzle logic.

Evaluate the following options:

### Option A: Python Desktop Application

Possible technologies:

* Tkinter
* PySide6 or PyQt

Advantages:

* Direct integration with Python algorithms.
* Simple local execution.
* Suitable for coursework demonstrations.
* Straightforward separation between search logic and interface.

Potential limitations:

* A complex interactive search-tree visualization may require additional UI work.

### Option B: Python-Powered Web Application

Possible technologies:

* Streamlit for a simpler educational interface.
* Flask or FastAPI with a separate JavaScript frontend.
* Another justified web architecture if it materially improves the result.

Advantages:

* Potentially richer interactive visualizations.
* Convenient presentation and sharing.
* Suitable for portfolio demonstrations.
* More flexible layouts for algorithm controls, search trees, and performance dashboards.

Potential limitations:

* A separate frontend may increase implementation complexity.
* Long-running searches must not block the interface.
* Browser-based rendering must remain responsive.

## 3.1 Platform decision criteria

Compare candidate platforms using:

* Visualization flexibility.
* Python integration.
* Ease of installation and execution.
* Development complexity.
* Maintainability.
* Suitability for university demonstrations.
* Suitability for GitHub portfolio presentation.
* Ability to display search-tree and algorithm-state information.
* Ease of automated testing.

Choose one primary platform. Avoid building multiple frontends unless there is a strong, demonstrated benefit.

Document the final choice and its trade-offs in `README.md`.

Keep the core search engine independent of the selected UI framework.

---

# 4. Puzzle Definition and Rules

The application implements the standard 8-Puzzle.

The board contains eight numbered tiles and one empty cell in a 3 × 3 grid.

Default goal state:

```text
1 2 3
4 5 6
7 8 _
```

Represent the empty cell internally as `0`.

Example state:

```python
(1, 2, 3, 4, 0, 6, 7, 5, 8)
```

Use an immutable tuple of nine integers as the standard state representation.

## 4.1 Legal actions

The empty cell may exchange positions with an adjacent tile.

Allowed directions:

* Up
* Down
* Left
* Right

Diagonal movement is forbidden.

The puzzle must never generate a state containing duplicated or missing tiles.

## 4.2 Solvability

For a standard 3 × 3 8-Puzzle, a state is solvable relative to the default goal when the inversion count of its nonzero tiles is even.

Implement a dedicated solvability check.

Do not assume that an arbitrary permutation can reach the goal.

If the user supplies an unsolvable state, the application must explain why a solution cannot be found under the standard movement rules.

## 4.3 Puzzle generation

Support:

* A predefined collection of test states.
* Randomly generated solvable states.
* Configurable scramble difficulty where practical.
* Manual tile movement.

Prefer generating random states through a sequence of legal moves from the goal state.

Avoid immediately reversing the previous move during random scrambling when practical.

A scramble length is not necessarily the same as the optimal solution length. Label these values accurately.

Support an option to load the same initial state repeatedly for fair algorithm comparisons.

---

# 5. Core AI Search Algorithms

Implement the following algorithms as the core comparison set.

## 5.1 Breadth-First Search (BFS)

Purpose: Provide an uninformed-search baseline.

Requirements:

* Use a FIFO queue.
* Track discovered states.
* Store parent information for path reconstruction.
* Count generated and expanded states.
* Return an optimal solution for unit-cost moves.
* Support cancellation and clear completion statuses.

BFS should establish a baseline against which heuristic search can be evaluated.

## 5.2 Greedy Best-First Search

Evaluation function:

```text
f(n) = h(n)
```

Requirements:

* Use a priority queue.
* Prioritize states with smaller heuristic values.
* Track visited states and parent information.
* Explain the selected heuristic.
* Return a valid solution when one is found.
* Do not claim that the solution is always optimal.

Greedy Best-First Search is useful for demonstrating how heuristic guidance can change exploration behavior.

## 5.3 A* Search

Evaluation function:

```text
f(n) = g(n) + h(n)
```

Definitions:

* `g(n)`: Actual cost from the initial state to the current state.
* `h(n)`: Estimated remaining cost to the goal.
* `f(n)`: Estimated total solution cost through the current state.

Requirements:

* Use a priority queue.
* Track the best known `g` value for each state.
* Update parent information when a better path is discovered.
* Handle stale priority-queue entries correctly.
* Support reopening states when the implementation and heuristic require it.
* Return an optimal solution with the specified admissible heuristic under the implemented search conditions.

A* must be tested against BFS on manageable test cases.

## 5.4 Optional algorithms

Only add optional algorithms after the core algorithms pass their correctness tests.

Potential extensions:

* Uniform Cost Search.
* Depth-First Search.
* Iterative Deepening Search.
* IDA*.
* A* with alternative heuristic functions.

Avoid presenting DFS as an optimal algorithm for this task.

Do not implement every possible algorithm merely to increase the feature count. Prefer a smaller, verified implementation.

---

# 6. Heuristic Functions

Implement at least two heuristic functions.

## 6.1 Misplaced Tiles

Count the numbered tiles that are not in their goal positions.

Exclude the empty cell.

For the standard puzzle, this heuristic is admissible.

## 6.2 Manhattan Distance

For each numbered tile, calculate the horizontal and vertical distance between its current position and its goal position.

```text
h(n) = sum of Manhattan distances of numbered tiles
```

Exclude the empty cell.

Manhattan Distance is admissible and consistent for the standard 8-Puzzle with unit-cost moves.

## 6.3 Heuristic selection

Allow the user to choose the heuristic for A*.

Display:

* The current heuristic value.
* The current path cost `g(n)`.
* The estimated remaining cost `h(n)`.
* The combined priority `f(n)`.

For Greedy Best-First Search, show the heuristic priority and explain that path cost is not part of its primary priority function.

When the selected heuristic is incompatible with an algorithm, disable the control or explain why it does not apply.

## 6.4 Educational explanations

Include concise explanations of:

* Admissibility.
* Consistency.
* Why A* can return an optimal path.
* Why Greedy Best-First Search can return a longer path.
* Why a more informative heuristic may reduce search effort.

Do not claim that Manhattan Distance always makes A* faster for every implementation or every test case.

---

# 7. Application Interface

Design a clear, modern, professional educational interface.

The layout should accommodate:

* The puzzle board.
* Algorithm controls.
* Search progress.
* Search-tree visualization.
* Current-node information.
* Final solution playback.
* Performance statistics.
* Educational explanations.

Use a responsive layout where supported by the selected platform.

Avoid excessive decoration. The primary objective is to make algorithm behavior understandable.

## 7.1 Puzzle board

The board must:

* Display all nine cells.
* Support legal manual tile movement.
* Highlight the empty cell.
* Display the goal state or a goal-state reference.
* Indicate whether the puzzle is solved.
* Update the move count after manual moves.
* Prevent conflicting interactions during automated playback.
* Support reset and new puzzle actions.

## 7.2 Controls

Provide:

* New Puzzle
* Reset
* Solve
* Play
* Pause
* Next Step
* Previous Step
* Stop Search
* Algorithm Selection
* Heuristic Selection
* Animation Speed
* Search Visualization Mode
* Benchmark Mode

Disable controls when an operation is unavailable.

For example, Previous Step should be disabled when no earlier recorded state exists.

## 7.3 Interface status

Display:

* Current application mode.
* Selected algorithm.
* Selected heuristic.
* Search status.
* Current step.
* Total solution moves when known.
* Whether the result is optimal, non-optimal, interrupted, or unavailable.

Use clear labels and tooltips for algorithm-specific metrics.

---

# 8. Search Process Visualization

This is a major project requirement.

The application must distinguish the search process from the final solution path.

## 8.1 Search events

The search engine should produce structured events or an equivalent inspectable representation.

Useful event types include:

* Search started.
* Node discovered.
* Node added to the frontier.
* Node selected for expansion.
* Node expanded.
* Better path found.
* Node reopened.
* Node rejected by a rule or condition.
* Goal found.
* Search completed.
* Search cancelled.
* Search failed.

Each event should contain the relevant information needed by the visualizer, such as:

* State identifier.
* Parent state identifier.
* Algorithm.
* Path cost.
* Heuristic value.
* Priority value.
* Search depth.
* Frontier size when recorded.
* Expanded-node count when recorded.
* Event sequence number.

Not every event needs every field. Define a consistent event schema and document optional fields.

Do not make the GUI reconstruct algorithm internals from loosely formatted log strings.

## 8.2 Frontier visualization

Show the states waiting to be explored.

For BFS, make the queue order understandable.

For Greedy Best-First Search and A*, show priority-queue ordering or a clearly labeled summary of the highest-priority states.

Where appropriate, display:

* State representation.
* Priority.
* `g(n)`.
* `h(n)`.
* `f(n)`.

Clearly explain that frontier contents and ordering depend on the selected algorithm.

## 8.3 Explored states

Distinguish:

* Discovered states.
* Frontier states.
* Expanded states.
* Reopened states, when applicable.
* States on the final solution path.

Use consistent visual styling and a legend.

Do not treat a generated state as necessarily expanded.

Define expanded-node counting consistently throughout the application.

## 8.4 Current node

When a node is selected for expansion, display:

* Its board configuration.
* Its parent.
* Its path cost.
* Its heuristic value.
* Its priority value.
* Why it was selected, based on the algorithm's selection rule.

This information must come from the actual search event or recorded algorithm state.

## 8.5 Search process playback

Allow users to:

* Play search events.
* Pause playback.
* Advance one event at a time.
* Move backward through recorded events.
* Adjust playback speed.
* Jump to the beginning or end.
* Stop the search or playback.

Distinguish between replaying an existing search trace and executing a new search.

When moving backward, reconstruct the visualization from recorded events or snapshots. Do not silently rerun the search and present it as historical playback.

---

# 9. Search Tree Visualization

Provide a dedicated search-tree or state-graph view.

The visualization should help users understand how states are generated from parent states.

## 9.1 Node information

Where practical, each displayed node should include:

* A compact representation of the puzzle state.
* Search depth.
* Parent relationship.
* `g(n)`.
* `h(n)`.
* `f(n)` when applicable.
* Current node status.

Allow users to select a node and inspect its details.

Selecting a node should identify the corresponding state on the puzzle board and in the event history.

## 9.2 Graph correctness

The 8-Puzzle state space is a graph, not necessarily a tree of unique states.

The same state may be reached through multiple action sequences.

Therefore:

* Distinguish unique states from repeated state encounters.
* Avoid creating unlimited duplicate visual nodes for the same state.
* Represent alternative parent relationships or repeated encounters where useful.
* Explain how duplicate-state detection affects the visualization.
* Preserve the distinction between a state and a particular search event.

For A*, a state may be encountered again when a better path is found. The visualizer must not hide such events if they materially affect the algorithm's behavior.

## 9.3 Performance safeguards

The full search graph may be too large to render as individual nodes.

Implement sensible visualization limits.

Possible strategies:

* Display the selected node's local neighborhood.
* Display the first configurable number of search events.
* Collapse subtrees or groups of states.
* Render only a selected depth.
* Provide filters by node status.
* Display aggregate counts for hidden nodes.

Always label truncated or aggregated visualizations.

Do not imply that a partial visualization represents the entire search graph.

The search engine must remain correct even when the visualization is limited.

---

# 10. Final Solution Path Visualization

After finding a solution, display the path from the initial state to the goal state.

Requirements:

* Display every state along the solution path.
* Highlight the current playback step.
* Show the previous and next states.
* Display the total number of moves.
* Support Play, Pause, Next, Previous, and Reset.
* Allow animation speed adjustment.
* Confirm that each consecutive pair of states is connected by one legal move.

The solution animation must use the actual path returned by the selected algorithm.

Do not substitute a separately generated path for the search result.

For A* and BFS, indicate that the path is optimal when the corresponding correctness conditions have been met.

For Greedy Best-First Search, do not label the path optimal without independent verification.

---

# 11. Performance Metrics

Collect and display the following metrics.

| Metric                   | Definition                                                                                                    |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Solution length          | Number of moves in the returned solution path                                                                 |
| Expanded nodes           | Number of nodes selected and processed according to the documented expansion rule                             |
| Generated nodes          | Number of successor-generation attempts or unique generated states, using an explicitly documented definition |
| Unique discovered states | Number of distinct states discovered during the search                                                        |
| Reopened states          | Number of states re-expanded after a better path is found, when applicable                                    |
| Maximum frontier size    | Maximum number of entries in the search frontier                                                              |
| Execution time           | Wall-clock time spent in the search engine                                                                    |
| Peak Python memory       | Peak memory tracked by `tracemalloc`, where available                                                         |
| Search status            | Success, unsolvable, cancelled, timed out, or resource-limited                                                |

Define every metric before using it for comparisons.

Different algorithms may have different internal behavior. Explain how counting rules affect interpretation.

Measure search-engine execution separately from:

* UI rendering.
* Animation delays.
* Benchmark chart generation.
* File export.

Use `time.perf_counter()` for elapsed time.

Use `tracemalloc` only when available and explain that it measures traced Python allocations, not total operating-system process memory.

Do not compare memory numbers as if they were total application memory.

For cancelled or resource-limited searches, preserve the actual status and partial statistics.

---

# 12. Benchmark and Experiment Module

Provide a dedicated benchmark mode.

The benchmark must use the same predefined initial states for each algorithm being compared.

## 12.1 Test cases

Include:

* An already-solved puzzle.
* Easy cases.
* Medium cases.
* Difficult cases.
* Cases where different algorithms exhibit different exploration behavior.

Store test states and their descriptions in a central test-case definition.

When practical, include known optimal solution lengths obtained from a trusted method or independently verified reference.

Do not invent expected performance results.

## 12.2 Reproducibility

For each benchmark run, record:

* Test-case identifier.
* Initial state.
* Algorithm.
* Heuristic.
* Search configuration.
* Result status.
* Solution length.
* Expanded nodes.
* Generated nodes.
* Unique discovered states.
* Maximum frontier size.
* Execution time.
* Peak traced Python memory.
* Python version.
* Relevant environment information when available.

Use fixed initial states rather than newly randomized puzzles for comparisons.

Where execution-time comparisons are important, support repeated runs and report a suitable summary such as the median and range.

Do not mix warm-up runs, cancelled runs, and successful runs without labeling them.

## 12.3 Charts

Generate charts for:

* Execution time.
* Expanded nodes.
* Solution length.
* Maximum frontier size.
* Peak traced Python memory.

Use appropriate axes and units.

If results vary greatly, consider logarithmic scales where justified and label them clearly.

Explain that execution time depends on hardware, Python version, implementation details, and system load.

Do not claim universal algorithm superiority from a single benchmark.

## 12.4 Data export

Support CSV export for benchmark results.

If experiment metadata is useful, include a separate metadata file or document the CSV schema.

Do not export fabricated data.

Ensure exported data matches the values shown in the application.

---

# 13. Architecture and Code Organization

Use a modular architecture.

A suggested structure is:

```text
8-puzzle-ai/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/
│   └── eight_puzzle/
│       ├── __init__.py
│       ├── models.py
│       ├── puzzle.py
│       ├── heuristics.py
│       ├── algorithms.py
│       ├── search_events.py
│       ├── search_controller.py
│       ├── benchmark.py
│       ├── visualization/
│       │   ├── __init__.py
│       │   ├── board_view.py
│       │   ├── search_view.py
│       │   ├── tree_view.py
│       │   └── statistics_view.py
│       └── main.py
├── tests/
│   ├── test_puzzle.py
│   ├── test_heuristics.py
│   ├── test_bfs.py
│   ├── test_greedy.py
│   ├── test_astar.py
│   ├── test_search_events.py
│   └── test_benchmark.py
├── data/
│   └── test_cases.json
├── results/
└── docs/
    ├── algorithms.md
    ├── architecture.md
    └── experiments.md
```

This is a proposed structure, not a requirement to create empty files. Adapt it to the selected platform while preserving separation of concerns.

## 13.1 Module responsibilities

**`models.py`**

* Shared data structures.
* Search results.
* Search configuration.
* Metric definitions.

**`puzzle.py`**

* State validation.
* Legal actions.
* Successor generation.
* Goal-state checking.
* Solvability checking.
* Random puzzle generation.

**`heuristics.py`**

* Misplaced Tiles.
* Manhattan Distance.

**`algorithms.py`**

* BFS.
* Greedy Best-First Search.
* A*.
* Frontier management.
* Parent tracking.
* Search result construction.

**`search_events.py`**

* Search event definitions.
* Event metadata.
* Event sequence consistency.

**`search_controller.py`**

* Search lifecycle.
* Cancellation.
* Search execution coordination.
* Communication between the UI and search engine.

**`benchmark.py`**

* Fixed benchmark cases.
* Repeated runs.
* Metric collection.
* CSV export.
* Experiment summaries.

**`visualization/`**

* Puzzle board.
* Search frontier and explored states.
* Search tree or state graph.
* Event playback.
* Solution playback.
* Statistics and charts.

**`tests/`**

* Automated correctness tests.
* Regression tests.
* Search-event tests.
* Benchmark-data validation.

The GUI must not contain the core implementations of BFS, Greedy Best-First Search, or A*.

Do not duplicate successor-generation logic across modules.

---

# 14. Responsiveness and Search Execution

Search algorithms must not freeze the user interface.

Evaluate an appropriate execution strategy based on the selected platform.

Possible approaches include:

* Background threads for suitable workloads.
* Separate processes when CPU isolation or cancellation requirements justify them.
* Asynchronous execution where supported by the framework.
* Incremental search execution for small workloads.

Choose an approach that supports reliable cancellation and safe communication with the UI.

For CPU-intensive Python searches, do not assume that moving computation to a thread automatically provides parallel execution.

Requirements:

* The interface remains responsive during search.
* Users can cancel long-running searches.
* Results from an outdated search cannot overwrite a newer puzzle or search.
* UI updates occur through the framework's supported mechanisms.
* Animation and event playback do not block the main event loop.
* Search termination is handled cleanly.

For a long-running search, use a documented time or resource limit where appropriate.

Never freeze the interface while attempting to render a large search tree.

---

# 15. Automated Testing and Correctness

Testing is a mandatory project component.

Use `unittest` or `pytest`, choosing one primary testing framework.

## 15.1 Puzzle logic tests

Test:

* Goal-state recognition.
* State validation.
* Legal successor generation.
* Boundary conditions.
* Duplicate-state prevention where applicable.
* Solvability detection.
* Random-state generation.
* Correct handling of the solved state.

## 15.2 Heuristic tests

Test:

* Both heuristics return zero for the goal state.
* Manhattan Distance excludes the empty cell.
* Misplaced Tiles excludes the empty cell.
* Results match manually verified examples.
* Both heuristic functions behave correctly on valid puzzle states.

## 15.3 Search correctness tests

For every algorithm that reports success:

* The first state equals the initial state.
* The final state equals the goal state.
* Every consecutive pair of states represents a legal move.
* The solution length matches the number of transitions.
* The result status is correct.

For BFS and A*:

* Verify optimality on manageable test cases.
* Compare returned solution lengths.
* Test the already-solved state.
* Test unsolvable states.

For Greedy Best-First Search:

* Verify the validity of any returned solution.
* Do not require its solution length to equal BFS unless that follows from the particular test case.

## 15.4 Heuristic properties

Test admissibility and consistency on a suitable collection of states or exhaustively over the reachable state space where practical.

For an edge from state `n` to successor `n'`, a consistent heuristic should satisfy:

```text
h(n) <= 1 + h(n')
```

The goal state's heuristic must be zero.

## 15.5 Event and visualization tests

Test:

* Events follow a valid sequence.
* Node identifiers and parent references are consistent.
* The goal event corresponds to the actual goal state.
* Event playback can move forward and backward.
* Search cancellation produces a clear status.
* Truncated visualizations are labeled correctly.
* The final solution path matches the search result.

## 15.6 Regression tests

Whenever a bug is fixed, add a regression test where practical.

Do not remove a failing test merely to obtain a passing test suite.

---

# 16. Educational Features

The project should help users learn, not simply display data.

Include concise explanations for:

* State-space search.
* The frontier.
* Expanded states.
* Parent pointers.
* Path reconstruction.
* Search-tree versus state-graph representations.
* BFS and shortest paths.
* Greedy Best-First Search.
* A* evaluation.
* Heuristic functions.
* Admissibility and consistency.
* Search time and memory complexity.

Add a mode that lets users step through algorithm events and read a short explanation of the current operation.

Explanations must correspond to the actual algorithm event.

Avoid misleading descriptions such as claiming that A* always expands the fewest nodes or that Greedy Best-First Search always finds the fastest solution.

---

# 17. User Experience and Accessibility

Provide:

* Clear labels.
* Helpful tooltips.
* Consistent spacing and typography.
* Distinct visual states.
* Readable performance statistics.
* Clear success and failure messages.
* A visible legend for search-node categories.
* Keyboard accessibility where practical.
* A reasonable default layout.
* A way to reset the application without restarting it.

Do not rely on color alone to distinguish frontier, explored, current, and solution states.

Support reasonable window resizing or explain any minimum-size constraints.

Ensure that the core puzzle remains usable even if an advanced visualization panel is hidden.

---

# 18. Documentation and GitHub Portfolio

Create a complete README.

The README should include:

1. Project title and overview.
2. Main features.
3. Screenshots of the real application.
4. Technology choices.
5. Installation instructions.
6. Run instructions.
7. Algorithm explanations.
8. Heuristic definitions.
9. Architecture overview.
10. Search visualization explanation.
11. Benchmark methodology.
12. Actual experimental results.
13. Automated test instructions.
14. Limitations.
15. Future improvements.

Include commands for the primary supported operating system and additional systems where practical.

Add a `.gitignore` suitable for Python and the selected framework.

Include a dependency manifest and document the supported Python version.

Use meaningful commit messages if version control is used during development.

Never invent screenshots, benchmark results, or test outcomes.

If the project is intended to be presented in a portfolio, provide a short explanation of:

* The problem being solved.
* The AI algorithms implemented.
* The most important engineering challenges.
* How correctness was verified.
* What the experiments demonstrate.

Do not claim that this project alone demonstrates production-level machine learning expertise. Present it accurately as a classical AI search and visualization project.

---

# 19. Development Phases

Complete the project in the following order.

## Phase 0: Repository Inspection and Technical Design

Tasks:

* Inspect the workspace.
* Evaluate platform choices.
* Document the selected stack.
* Define the architecture.
* Define search metrics and event schemas.
* Identify likely performance bottlenecks.

Deliverable:

* A short architecture decision record.
* A concrete implementation plan.

Exit criteria:

* The technology choice is justified.
* Core interfaces between modules are defined.
* Major technical risks have been identified.

## Phase 1: Puzzle Engine

Tasks:

* Implement state representation.
* Implement legal moves.
* Implement goal checking.
* Implement solvability checking.
* Implement puzzle generation.
* Add unit tests.

Exit criteria:

* Puzzle logic tests pass.
* Solvability checks match the standard 8-Puzzle rules.
* The engine is independent of the GUI.

## Phase 2: Search Algorithms

Tasks:

* Implement BFS.
* Implement Greedy Best-First Search.
* Implement A*.
* Implement both heuristics.
* Implement path reconstruction.
* Define a shared search-result structure.
* Add algorithm tests.

Exit criteria:

* All algorithms return valid results for supported cases.
* BFS and A* optimality tests pass.
* Unsolvable states are handled correctly.
* Search statistics follow documented counting rules.

## Phase 3: Basic Interactive Application

Tasks:

* Build the puzzle board.
* Implement manual movement.
* Add random puzzle generation.
* Add reset and solve controls.
* Connect the GUI to the search engine.

Exit criteria:

* The application launches successfully.
* Manual movement is correct.
* Users can solve predefined puzzles.
* The interface remains responsive.

## Phase 4: Solution Path Playback

Tasks:

* Implement Play and Pause.
* Implement Next and Previous.
* Implement Reset and Stop.
* Add speed control.
* Display step numbers and solution length.

Exit criteria:

* Playback follows the actual solution path.
* No illegal moves appear in the animation.
* Playback can be restarted reliably.

## Phase 5: Search Event Visualization

Tasks:

* Introduce structured search events.
* Display the current expanded state.
* Display frontier and explored states.
* Display `g(n)`, `h(n)`, and `f(n)` where applicable.
* Add event playback and history navigation.
* Implement cancellation.

Exit criteria:

* The visualization reflects actual search events.
* Event playback does not rerun the search silently.
* The GUI remains responsive.
* Search status and counters remain consistent.

## Phase 6: Search Tree and State Graph

Tasks:

* Implement the search-tree or state-graph view.
* Display parent relationships.
* Support selecting and inspecting nodes.
* Distinguish duplicate states and repeated encounters.
* Add filters and visualization limits.

Exit criteria:

* The graph representation does not confuse unique states with search events.
* Large visualizations are bounded.
* Truncated or aggregated data is clearly labeled.

## Phase 7: Benchmarking and Reporting

Tasks:

* Add fixed test cases.
* Implement repeated benchmarks where useful.
* Collect performance statistics.
* Export CSV data.
* Generate comparison charts.
* Document the experiment methodology.

Exit criteria:

* All compared algorithms use the same initial states.
* Results are based on actual runs.
* Exported data matches the displayed results.
* Failed, cancelled, and resource-limited runs are distinguished.

## Phase 8: Final Verification and Documentation

Tasks:

* Run the full test suite.
* Fix regression issues.
* Verify installation instructions.
* Complete README and supporting documentation.
* Capture genuine screenshots.
* Review code quality and repository organization.

Exit criteria:

* All required acceptance criteria are verified.
* Known limitations are documented.
* The project can be demonstrated from a clean setup.

Do not skip phases simply to produce a visually impressive early demo.

---

# 20. Acceptance Criteria

The project is complete only when all mandatory requirements below have been implemented and verified.

## Core Functionality

* [ ] The application launches successfully.
* [ ] Users can play the puzzle manually.
* [ ] Random puzzle generation produces solvable states.
* [ ] Unsolvable states are detected.
* [ ] BFS works correctly.
* [ ] Greedy Best-First Search works correctly.
* [ ] A* works correctly.
* [ ] Both heuristic functions are implemented.

## Visualization

* [ ] The solution path can be played and navigated.
* [ ] The search process is visualized separately from the solution path.
* [ ] Frontier and explored states are distinguishable.
* [ ] The current expanded node can be inspected.
* [ ] The search tree or state graph is available.
* [ ] Search priorities and costs are displayed where applicable.
* [ ] Search history can be replayed without silently rerunning the algorithm.
* [ ] Large visualizations are handled safely.

## Performance

* [ ] Search execution time is recorded.
* [ ] Node statistics follow documented definitions.
* [ ] Peak traced Python memory is measured where supported.
* [ ] Benchmark cases are repeatable.
* [ ] Results can be exported.
* [ ] The interface remains responsive during search.

## Quality

* [ ] Automated tests cover puzzle logic, heuristics, algorithms, and event behavior.
* [ ] BFS and A* optimality are verified on suitable test cases.
* [ ] No known critical correctness defects remain.
* [ ] Installation and run instructions are documented.
* [ ] The README explains algorithms and limitations.
* [ ] No fabricated experimental results are included.

Mark each criterion as complete only after verification.

---

# 21. Final Deliverables

The final repository should contain:

1. A runnable Python application.
2. A modular and documented search engine.
3. Interactive puzzle controls.
4. Search-process visualization.
5. Search-tree or state-graph visualization.
6. Solution path playback.
7. Performance statistics.
8. A reproducible benchmark module.
9. CSV export and comparison charts.
10. Automated tests.
11. A complete README.
12. Supporting architecture and algorithm documentation.
13. Genuine application screenshots.
14. A summary of verified features and known limitations.

The exact file structure may differ from the proposal if the selected platform justifies a different arrangement.

# 22. Final Instructions

Build a correct, maintainable, educational, and demonstrable classical AI search project.

Prioritize the following principles:

1. Correct algorithms before advanced visualization.
2. Independent core logic before GUI integration.
3. Real search events before decorative animations.
4. Reproducible experiments before performance claims.
5. Automated verification before declaring completion.
6. Clear explanations before unnecessary complexity.

Keep the initial implementation focused on classical AI search. Do not introduce reinforcement learning, neural networks, or unrelated features into the mandatory scope.

After completing the project, provide a final report containing:

* Selected platform and justification.
* Implemented features.
* Project architecture.
* Algorithms and heuristics.
* Test commands and actual results.
* Benchmark methodology and actual results.
* Instructions for running the application.
* Known limitations.
* Recommended next improvements.

If a requirement cannot be completed, explain why, identify its impact, and provide the most appropriate next step instead of silently omitting it.

The objective is a verified AI search visualizer that demonstrates both a sound understanding of classical AI algorithms and good software engineering practices.
