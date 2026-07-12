"""Tests for MCTS / alpha-beta / expectimax agents under real rules."""
import os
import sys
import random
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Player import (  # noqa: E402
    AIPlayer,
    RandomPlayer,
    evaluate_board,
    enumerate_complete_turns,
    get_all_legal_actions,
    parse_ai_params,
)
from Utility import Utility  # noqa: E402
from Checkers import Game  # noqa: E402


def empty_board():
    return np.zeros((8, 8), dtype=np.uint8)


def start_board():
    b = empty_board()
    u = Utility(False, False, None, [], None)
    for i in range(0, 8, 2):
        u.update_board(b, None, [0, i], 2)
        u.update_board(b, None, [1, i + 1], 2)
        u.update_board(b, None, [2, i], 2)
        u.update_board(b, None, [5, i + 1], 1)
        u.update_board(b, None, [6, i], 1)
        u.update_board(b, None, [7, i + 1], 1)
    return b


class TestAIHelpers(unittest.TestCase):
    def test_parse_params_mcts(self):
        cfg = parse_ai_params('mcts', 'iters=100,c=2.0,rollout=10')
        self.assertEqual(cfg['iters'], 100)
        self.assertEqual(cfg['c'], 2.0)
        self.assertEqual(cfg['rollout'], 10)

    def test_parse_params_ab_bare(self):
        cfg = parse_ai_params('ab', '3')
        self.assertEqual(cfg['depth'], 3)

    def test_enumerate_turns_start(self):
        b = start_board()
        turns = enumerate_complete_turns(b, 1)
        self.assertGreater(len(turns), 0)
        for t in turns:
            self.assertIn('first', t)
            self.assertIn('board', t)
            m, p = t['first']
            self.assertIn(m, ('ne', 'nw', 'se', 'sw'))

    def test_evaluate_symmetric_start(self):
        b = start_board()
        # Start is roughly balanced
        s1 = evaluate_board(b, 1)
        s2 = evaluate_board(b, 2)
        self.assertLess(abs(s1), 50)
        self.assertLess(abs(s2), 50)


class TestSearchAgents(unittest.TestCase):
    def test_mcts_returns_legal_move(self):
        b = start_board()
        ai = AIPlayer(1, 'mcts', 'mcts', 'iters=40,rollout=8')
        move, piece = ai.get_move(b)
        legal = get_all_legal_actions(b, 1)
        self.assertIsNotNone(move)
        self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))

    def test_ab_returns_legal_move(self):
        b = start_board()
        ai = AIPlayer(1, 'ab', 'ab', 'depth=2')
        move, piece = ai.get_move(b)
        legal = get_all_legal_actions(b, 1)
        self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))

    def test_expmax_returns_legal_move(self):
        b = start_board()
        ai = AIPlayer(1, 'expmax', 'expmax', 'depth=2')
        move, piece = ai.get_move(b)
        legal = get_all_legal_actions(b, 1)
        self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))

    def test_forced_capture_taken_by_ab(self):
        b = empty_board()
        b[5, 2] = 1
        b[4, 3] = 2
        b[7, 0] = 1  # quiet piece elsewhere
        ai = AIPlayer(1, 'ab', 'ab', '2')
        move, piece = ai.get_move(b)
        # Only legal is the jump
        self.assertEqual(move, 'ne')
        self.assertEqual(list(piece), [5, 2])

    def test_mcts_vs_random_games_finish(self):
        random.seed(0)
        np.random.seed(0)
        g = Game(
            AIPlayer(1, 'mcts_p1', 'mcts', 'iters=30,rollout=6'),
            RandomPlayer(2, name='random_p2'),
            60,
            interactive=False,
        )
        self.assertTrue(g.game_over)

    def test_ab_vs_random_games_finish(self):
        random.seed(1)
        np.random.seed(1)
        g = Game(
            AIPlayer(1, 'ab_p1', 'ab', 'depth=2'),
            RandomPlayer(2, name='random_p2'),
            60,
            interactive=False,
        )
        self.assertTrue(g.game_over)


if __name__ == '__main__':
    unittest.main()
