"""Automated unit, benchmark, and reproducibility tests for COMP2321 8-Puzzle coursework."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import agent
import main as app_main
import visualizer

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSolverValidationAndParity(unittest.TestCase):
    def test_validate_state_accepts_valid_tuple_and_list(self) -> None:
        self.assertEqual(agent.validate_state([1, 2, 3, 4, 5, 6, 7, 8, 0]), agent.GOAL_STATE)

    def test_validate_state_rejects_wrong_length_duplicates_and_booleans(self) -> None:
        with self.assertRaises(ValueError):
            agent.validate_state((1, 2, 3))
        with self.assertRaises(ValueError):
            agent.validate_state((1, 1, 2, 3, 4, 5, 6, 7, 8))
        # Guard against isinstance(True, int) == True in Python
        with self.assertRaises(ValueError):
            agent.validate_state((True, 2, 3, 4, 5, 6, 7, 8, 0))  # type: ignore[arg-type]

    def test_inversion_parity_invariance_and_c9_rejection(self) -> None:
        c9 = dict(agent.BENCHMARK_SUITE)["C9: Unsolv"]
        self.assertEqual(agent.count_inversions(c9), 1)
        self.assertFalse(agent.is_solvable(c9))
        res = agent.solve(c9, algorithm="astar", heuristic="manhattan")
        self.assertFalse(res.success)
        self.assertEqual(res.status, "unsolvable")
        self.assertEqual(res.expanded_nodes, 0)
        self.assertEqual(res.generated_nodes, 0)
        self.assertIsNone(agent.agent(c9))


class TestBenchmarkSuiteExactness(unittest.TestCase):
    EXPECTED_ASTAR_H2 = {
        "C1: Solved": (0, 0, 1),
        "C2: Easy-2": (2, 2, 7),
        "C3: Easy-4": (4, 4, 10),
        "C4: Med-8": (8, 8, 16),
        "C5: Med-9": (9, 9, 20),
        "C6: Med-12": (12, 12, 26),
        "C7: Hard-18": (18, 252, 418),
        "C8: Hard-31": (31, 6744, 10396),
    }

    def _assert_valid_path(self, start: agent.PuzzleState, res: agent.SearchResult) -> None:
        self.assertTrue(res.success)
        self.assertEqual(res.path[0], start)
        self.assertEqual(res.path[-1], agent.GOAL_STATE)
        self.assertEqual(len(res.path), len(res.actions) + 1)
        current = start
        for action, nxt in zip(res.actions, res.path[1:]):
            legal = dict(agent.get_successors(current))
            self.assertIn(action, legal)
            self.assertEqual(legal[action], nxt)
            self.assertTrue(agent.is_solvable(nxt))
            current = nxt

    def test_astar_manhattan_matches_reported_table_and_paths(self) -> None:
        suite = dict(agent.BENCHMARK_SUITE)
        for name, (moves, exp, gen) in self.EXPECTED_ASTAR_H2.items():
            board = suite[name]
            res = agent.solve(board, algorithm="astar", heuristic="manhattan", max_expansions=50_000, timeout_sec=10.0)
            self._assert_valid_path(board, res)
            self.assertEqual(res.solution_length, moves, msg=name)
            self.assertEqual(res.expanded_nodes, exp, msg=name)
            self.assertEqual(res.generated_nodes, gen, msg=name)

    def test_dominance_h2_expands_no_more_than_h1_on_c1_to_c7(self) -> None:
        for name, board in agent.BENCHMARK_SUITE[:7]:
            r_h1 = agent.solve(board, algorithm="astar", heuristic="misplaced", max_expansions=50_000)
            r_h2 = agent.solve(board, algorithm="astar", heuristic="manhattan", max_expansions=50_000)
            self.assertEqual(r_h1.solution_length, r_h2.solution_length, msg=name)
            self.assertLessEqual(r_h2.expanded_nodes, r_h1.expanded_nodes, msg=name)


class TestReproducibilityAndUIConsistency(unittest.TestCase):
    def test_random_benchmark_helper_exists_and_is_deterministic(self) -> None:
        self.assertTrue(hasattr(agent, "run_random_benchmark"), "agent.run_random_benchmark missing")
        summary1 = agent.run_random_benchmark(sample_size=25, seed=2321, max_expansions=50_000)
        summary2 = agent.run_random_benchmark(sample_size=25, seed=2321, max_expansions=50_000)
        self.assertEqual(summary1, summary2)
        self.assertEqual(summary1["A* (Manhattan)"]["solved_pct"], 100.0)
        self.assertEqual(summary1["A* (Manhattan)"]["shortest_pct"], 100.0)

    def test_cli_random_benchmark_flag_works(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "agent.py"), "--random-benchmark", "10", "--seed", "2321"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("seed=2321", proc.stdout)
        self.assertIn("A* (Manhattan)", proc.stdout)

    def test_visualizer_presets_cover_all_nine_benchmark_boards(self) -> None:
        preset_boards = set(visualizer.PRESETS.values())
        for name, board in agent.BENCHMARK_SUITE:
            self.assertIn(board, preset_boards, msg=f"{name} missing from visualizer.PRESETS")

    def test_visualizer_has_custom_board_parser_and_font_selector(self) -> None:
        self.assertTrue(hasattr(visualizer, "parse_board_input"), "visualizer.parse_board_input missing")
        parsed = visualizer.parse_board_input("8, 6, 7, 2, 5, 4, 3, 0, 1")
        self.assertEqual(parsed, (8, 6, 7, 2, 5, 4, 3, 0, 1))
        self.assertTrue(hasattr(visualizer, "pick_ui_font"), "visualizer.pick_ui_font missing")
        self.assertEqual(visualizer.pick_ui_font(["Arial", "Courier"]), "Arial")

    def test_main_docstring_mentions_visualizer(self) -> None:
        self.assertIn("visualizer.py", app_main.__doc__ or "")
        self.assertNotIn("Delegates cleanly to agent.py", app_main.__doc__ or "")


if __name__ == "__main__":
    unittest.main()
