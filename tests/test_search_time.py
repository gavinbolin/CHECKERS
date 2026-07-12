"""Tests for time-budget search, iterative deepening, legal moves."""
import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Player import (  # noqa: E402
    AIPlayer,
    get_all_legal_actions,
    enumerate_complete_turns,
    parse_ai_params,
    order_turns,
)
from Utility import Utility  # noqa: E402


def start_board():
    b = np.zeros((8, 8), dtype=np.uint8)
    u = Utility(False, False, None, [], None)
    for i in range(0, 8, 2):
        u.update_board(b, None, [0, i], 2)
        u.update_board(b, None, [1, i + 1], 2)
        u.update_board(b, None, [2, i], 2)
        u.update_board(b, None, [5, i + 1], 1)
        u.update_board(b, None, [6, i], 1)
        u.update_board(b, None, [7, i + 1], 1)
    return b


def assert_legal(move, piece, board, player, must=None):
    legal = get_all_legal_actions(board, player, must)
    ok = any(m == move and list(p) == list(piece) for m, p in legal)
    if not ok:
        raise AssertionError(f'illegal {move} {piece}; legal={legal}')


class TestTimeBudgetSearch(unittest.TestCase):
    def test_parse_time_ms(self):
        cfg = parse_ai_params('ab', 'time_ms=250,depth=6')
        self.assertEqual(cfg['time_ms'], 250)
        self.assertEqual(cfg['depth'], 6)

    def test_parse_time_seconds(self):
        cfg = parse_ai_params('mcts', 'time=0.2,iters=5000')
        self.assertEqual(cfg['time_ms'], 200)

    def test_ab_time_budget_legal_move(self):
        b = start_board()
        ai = AIPlayer(1, 'ab', 'ab', 'time_ms=150,max_depth=6,depth=2')
        t0 = time.perf_counter()
        move, piece = ai.get_move(b)
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        assert_legal(move, piece, b, 1)
        # Should not run vastly longer than budget (slack for CI)
        self.assertLess(elapsed, 2.5)
        self.assertIn('depth', ai.last_search_stats)

    def test_mcts_time_budget_legal_move(self):
        b = start_board()
        ai = AIPlayer(1, 'mcts', 'mcts', 'time_ms=100,iters=5000,rollout=8')
        t0 = time.perf_counter()
        move, piece = ai.get_move(b)
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        assert_legal(move, piece, b, 1)
        self.assertLess(elapsed, 2.5)
        self.assertGreaterEqual(ai.last_search_stats.get('iters', 0), 1)

    def test_order_turns_prefers_captures(self):
        b = np.zeros((8, 8), dtype=np.uint8)
        b[5, 2] = 1
        b[4, 3] = 2
        b[6, 0] = 1
        turns = enumerate_complete_turns(b, 1)
        ordered = order_turns(turns, 1)
        self.assertTrue(ordered)
        self.assertGreaterEqual(ordered[0].get('captures', 0), 1)

    def test_ab_forced_capture_still_holds(self):
        b = np.zeros((8, 8), dtype=np.uint8)
        b[5, 2] = 1
        b[4, 3] = 2
        b[7, 0] = 1
        ai = AIPlayer(1, 'ab', 'ab', 'time_ms=100,max_depth=4')
        move, piece = ai.get_move(b)
        self.assertEqual(move, 'ne')
        self.assertEqual(list(piece), [5, 2])


if __name__ == '__main__':
    unittest.main()
