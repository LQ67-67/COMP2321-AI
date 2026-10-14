"""
Unit tests for agent.py using strictly standard library unittest.
"""

import unittest
from agent import (
    EightPuzzleAgent,
    solve,
    agent,
    astar_search,
    breadth_first_search,
    greedy_best_first_search,
    manhattan_distance,
    misplaced_tiles,
    linear_conflict,
    is_solvable,
    is_valid_state,
    get_successors,
)


class TestEightPuzzleAgent(unittest.TestCase):
    def setUp(self):
        self.solved = (1, 2, 3, 4, 5, 6, 7, 8, 0)
        self.one_step = (1, 2, 3, 4, 5, 0, 7, 8, 6)
        self.unsolvable = (1, 2, 3, 4, 5, 6, 8, 7, 0)

    def test_state_validation(self):
        self.assertTrue(is_valid_state(self.solved))
        self.assertFalse(is_valid_state((1, 2, 3)))
        self.assertFalse(is_valid_state((1, 2, 3, 4, 5, 6, 7, 8, 9)))
        self.assertFalse(is_valid_state((1, 1, 2, 3, 4, 5, 6, 7, 0)))

    def test_solvability_parity(self):
        self.assertTrue(is_solvable(self.solved))
        self.assertTrue(is_solvable(self.one_step))
        self.assertFalse(is_solvable(self.unsolvable))

    def test_heuristics(self):
        # On goal state, all heuristics must be 0
        self.assertEqual(manhattan_distance(self.solved), 0)
        self.assertEqual(misplaced_tiles(self.solved), 0)
        self.assertEqual(linear_conflict(self.solved), 0)

        # On 1 move away
        self.assertEqual(manhattan_distance(self.one_step), 1)
        self.assertEqual(misplaced_tiles(self.one_step), 1)

        # Admissibility check: misplaced <= manhattan <= linear_conflict
        test_state = (7, 2, 4, 5, 0, 6, 8, 3, 1)
        h1 = misplaced_tiles(test_state)
        h2 = manhattan_distance(test_state)
        h3 = linear_conflict(test_state)
        self.assertLessEqual(h1, h2)
        self.assertLessEqual(h2, h3)

    def test_successors(self):
        # Blank in center has 4 moves
        center_blank = (1, 2, 3, 4, 0, 5, 6, 7, 8)
        succs = get_successors(center_blank)
        self.assertEqual(len(succs), 4)

        # Blank in top-left corner has 2 moves
        corner_blank = (0, 1, 2, 3, 4, 5, 6, 7, 8)
        succs_corner = get_successors(corner_blank)
        self.assertEqual(len(succs_corner), 2)

    def test_astar_search(self):
        res = astar_search(self.one_step, manhattan_distance)
        self.assertTrue(res.success)
        self.assertEqual(res.status, "SUCCESS")
        self.assertEqual(res.cost, 1)
        self.assertEqual(len(res.actions), 1)
        self.assertEqual(res.actions[0], "DOWN")

    def test_bfs_search(self):
        res = breadth_first_search(self.one_step)
        self.assertTrue(res.success)
        self.assertEqual(res.cost, 1)
        self.assertEqual(res.actions[0], "DOWN")

    def test_greedy_search(self):
        res = greedy_best_first_search(self.one_step, manhattan_distance)
        self.assertTrue(res.success)
        self.assertEqual(res.cost, 1)

    def test_unsolvable_rejection(self):
        res_astar = astar_search(self.unsolvable)
        self.assertFalse(res_astar.success)
        self.assertEqual(res_astar.status, "UNSOLVABLE")

        res_bfs = breadth_first_search(self.unsolvable)
        self.assertFalse(res_bfs.success)
        self.assertEqual(res_bfs.status, "UNSOLVABLE")

    def test_agent_class_interface(self):
        bot = EightPuzzleAgent(algorithm="A*", heuristic="manhattan")
        action = bot.get_action(self.one_step)
        self.assertEqual(action, "DOWN")

        plan = bot.get_plan(self.one_step)
        self.assertEqual(plan, ["DOWN"])

        # Already solved
        self.assertIsNone(bot.get_action(self.solved))

    def test_functional_hooks(self):
        act = agent(self.one_step)
        self.assertEqual(act, "DOWN")

        res = solve(self.one_step)
        self.assertTrue(res.success)
        self.assertEqual(res.cost, 1)

    def test_gui_speed_controls(self):
        try:
            import tkinter as tk
            from agent import EightPuzzleGUI
            root = tk.Tk()
        except Exception:
            return  # Skip if display is unavailable
        try:
            gui = EightPuzzleGUI(root)
            gui._set_speed_preset(140)
            self.assertIn("2.0x", gui.speed_display_var.get())
            self.assertEqual(int(float(gui.speed_slider.get())), 140)

            gui._set_speed_preset(560)
            self.assertIn("0.5x", gui.speed_display_var.get())
            self.assertEqual(int(float(gui.speed_slider.get())), 560)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
