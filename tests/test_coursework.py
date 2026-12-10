"""Automated unit, benchmark, and reproducibility tests for COMP2321 8-Puzzle coursework."""
# python -m tests.test_coursework

from __future__ import annotations

import subprocess
import sys
import time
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

    def test_cli_random_benchmark_unbounded_median_flag(self) -> None:
        capped = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "agent.py"),
                "--random-benchmark", "3",
                "--seed", "2321",
                "--max-expansions", "10",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(capped.returncode, 0, msg=capped.stderr)
        capped_bfs = next(line for line in capped.stdout.splitlines() if line.startswith("BFS"))
        self.assertEqual(int(capped_bfs.split()[-2].replace(",", "")), 10)

        unbounded = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "agent.py"),
                "--random-benchmark", "3",
                "--seed", "2321",
                "--max-expansions", "10",
                "--unbounded-median",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(unbounded.returncode, 0, msg=unbounded.stderr)
        unbounded_bfs = next(line for line in unbounded.stdout.splitlines() if line.startswith("BFS"))
        self.assertGreater(int(unbounded_bfs.split()[-2].replace(",", "")), 10)

    def test_no_stale_scratch_tex_files(self) -> None:
        self.assertFalse((REPO_ROOT / "latex" / "task2" / "test_tikz.tex").exists())
        self.assertFalse((REPO_ROOT / "latex" / "task5" / "eval_charts.tex").exists())

    def test_latex_reports_synced_third_person_and_word_budget(self) -> None:
        import re

        report_files = sorted((REPO_ROOT / "latex").glob("task*/task*.tex"))
        self.assertEqual(len(report_files), 5)
        for tex_path in report_files:
            content = tex_path.read_text(encoding="utf-8")
            content_no_imgs = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", " ", content)
            for stale in ("_search", "_reconstruct", r"ACTION\_DELTAS"):
                self.assertNotIn(stale, content_no_imgs, msg=f"Stale symbol {stale} in {tex_path.name}")
            no_math = re.sub(r"\$.*?\$", " ", content, flags=re.S)
            no_math = re.sub(
                r"\\begin\{(equation|align|multline|lstlisting)\}.*?\\end\{\1\}",
                " ",
                no_math,
                flags=re.S,
            )
            pronouns = re.findall(r"\b(I|me|my|mine|we|us|our|ours)\b", no_math, flags=re.I)
            self.assertEqual(pronouns, [], msg=f"First-person pronouns in {tex_path.name}: {pronouns}")
            pdf_path = tex_path.with_suffix(".pdf")
            self.assertTrue(pdf_path.exists() and pdf_path.stat().st_size > 10_000, msg=f"Missing PDF {pdf_path}")

        t5 = (REPO_ROOT / "latex" / "task5" / "task5_evaluation_ethics.tex").read_text(encoding="utf-8")
        body = t5.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
        body_no_env = re.sub(
            r"\\begin\{(table\*?|figure\*?|lstlisting|equation|align|multline)\}.*?\\end\{\1\}",
            " ",
            body,
            flags=re.S,
        )
        body_clean = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", body_no_env)
        words = len(re.findall(r"\b\w+\b", body_clean))
        self.assertGreaterEqual(words, 400, msg=f"Task 5 prose too short: {words} words")
        self.assertLessEqual(words, 700, msg=f"Task 5 prose too long: {words} words")
        self.assertIn("acm2018", t5)
        self.assertIn("unbounded-median", t5)

    def test_task3_latex_log_has_no_overfull_protrusion(self) -> None:
        import re

        log_text = (REPO_ROOT / "latex" / "task3" / "task3_implementation_results.log").read_text(
            encoding="utf-8", errors="replace"
        )
        hbox_pts = [float(m) for m in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text)]
        vbox_pts = [float(m) for m in re.findall(r"Overfull \\vbox \(([0-9.]+)pt too high\)", log_text)]
        self.assertTrue(all(pt <= 1.0 for pt in hbox_pts), msg=f"Overfull hbox in Task 3: {hbox_pts}")
        self.assertTrue(all(pt <= 5.0 for pt in vbox_pts), msg=f"Overfull vbox in Task 3: {vbox_pts}")

    def test_task3_gui_screenshot_unclipped_height(self) -> None:
        import struct

        png = (REPO_ROOT / "latex" / "task3" / "gui_screenshot.png").read_bytes()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", png[16:24])
        self.assertGreaterEqual(width, 2700)
        self.assertGreaterEqual(height, 2000, msg=f"GUI screenshot height {height}px clips frontier chart")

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


# ---------------------------------------------------------------------------
# Presentation layer: 让 unittest 的输出"看得见" benchmark 数字
# ---------------------------------------------------------------------------

class _TimedResult(unittest.TextTestResult):
    """在 ok 之后追加一行耗时，方便看出是哪条测试在拖时间。"""

    def startTest(self, test: unittest.TestCase) -> None:
        self._t0 = time.perf_counter()
        super().startTest(test)

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.stream.writeln(f"        ({self._elapsed_ms():.1f} ms)")
        self.stream.flush()

    def addFailure(self, test: unittest.TestCase, err) -> None:  # type: ignore[override]
        super().addFailure(test, err)
        self.stream.writeln(f"        ({self._elapsed_ms():.1f} ms)")
        self.stream.flush()

    def addError(self, test: unittest.TestCase, err) -> None:  # type: ignore[override]
        super().addError(test, err)
        self.stream.writeln(f"        ({self._elapsed_ms():.1f} ms)")
        self.stream.flush()


class _TimedRunner(unittest.TextTestRunner):
    resultclass = _TimedResult

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("verbosity", 2)
        super().__init__(*args, **kwargs)


def _print_benchmark_table() -> None:
    """打印 benchmark 的期望值 vs 实测值，一眼能对上课件表格。"""
    expected = TestBenchmarkSuiteExactness.EXPECTED_ASTAR_H2
    suite = dict(agent.BENCHMARK_SUITE)

    print()
    print("=" * 80)
    print("A* (Manhattan) — expected vs actual")
    print("=" * 80)
    print(f"{'Board':<14}{'Moves':>6}{'Exp':>8}{'Gen':>10}{'Time':>12}   Status")
    print("-" * 80)

    all_ok = True
    for name, (moves, exp, gen) in expected.items():
        t0 = time.perf_counter()
        res = agent.solve(
            suite[name],
            algorithm="astar",
            heuristic="manhattan",
            max_expansions=50_000,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        actual = (res.solution_length, res.expanded_nodes, res.generated_nodes)
        ok = actual == (moves, exp, gen)
        all_ok = all_ok and ok
        status = "OK" if ok else f"MISMATCH {actual}"

        print(
            f"{name:<14}{moves:>6}{exp:>8}{gen:>10}{dt_ms:>10.1f}ms   {status}"
        )

    print("=" * 80)
    print("All rows match." if all_ok else "Some rows differ — see MISMATCH above.")
    print()


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])

    result = _TimedRunner(stream=sys.stdout).run(suite)

    if result.wasSuccessful():
        _print_benchmark_table()

    sys.exit(0 if result.wasSuccessful() else 1)