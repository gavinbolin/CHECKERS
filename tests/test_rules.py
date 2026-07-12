"""Regression tests for English/American checkers rules."""
import os
import sys
import random
import unittest

import numpy as np

# Allow importing project modules from repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Player import (  # noqa: E402
    get_jumps,
    get_all_legal_actions,
    player_has_jumps,
    RandomPlayer,
)
from Utility import Utility  # noqa: E402
from Checkers import Game, DRAW_PLIES_WITHOUT_CAPTURE  # noqa: E402


def empty_board():
    return np.zeros((8, 8), dtype=np.uint8)


class TestCheckersRules(unittest.TestCase):
    def setUp(self):
        self.u = Utility(False, False, None, [], None)

    def test_forced_capture_blocks_quiet_moves(self):
        b = empty_board()
        b[5, 2] = 1
        b[4, 3] = 2
        acts = get_all_legal_actions(b, 1)
        self.assertTrue(any(m == 'ne' for m, _ in acts))
        self.assertFalse(any(m == 'nw' for m, _ in acts))
        self.assertTrue(player_has_jumps(b, 1))

    def test_multi_jump_chain(self):
        b = empty_board()
        b[5, 1] = 3  # king
        b[4, 2] = 2
        b[2, 4] = 2
        info = self.u.execute_move(b, 'ne', [5, 1], 1)
        self.assertTrue(info['was_capture'])
        self.assertEqual(info['new_pos'], [3, 3])
        self.assertIn('ne', get_jumps(b, info['new_pos']))
        info2 = self.u.execute_move(b, 'ne', info['new_pos'], 1)
        self.assertTrue(info2['was_capture'])
        self.assertEqual(info2['new_pos'], [1, 5])
        self.assertEqual(int(b[4, 2]), 0)
        self.assertEqual(int(b[2, 4]), 0)

    def test_promotion_on_capture(self):
        b = empty_board()
        b[2, 1] = 1
        b[1, 2] = 2
        info = self.u.execute_move(b, 'ne', [2, 1], 1)
        self.assertTrue(info['promoted'])
        self.assertEqual(int(b[0, 3]), 3)

    def test_must_use_piece_during_multi_jump(self):
        b = empty_board()
        b[5, 1] = 3
        b[4, 2] = 2
        b[2, 4] = 2
        b[7, 7] = 3
        info = self.u.execute_move(b, 'ne', [5, 1], 1)
        must = info['new_pos']
        acts = get_all_legal_actions(b, 1, must_use_piece=must)
        self.assertTrue(acts)
        self.assertFalse(any(list(p) == [7, 7] for _, p in acts))

    def test_random_respects_legal_actions(self):
        b = empty_board()
        b[5, 2] = 1
        b[4, 3] = 2
        b[7, 0] = 1
        legal = set((m, tuple(p)) for m, p in get_all_legal_actions(b, 1))
        rp = RandomPlayer(1)
        for _ in range(40):
            m, p = rp.get_move(b)
            self.assertIn((m, tuple(p)), legal)

    def test_full_random_games_finish(self):
        for seed in range(3):
            random.seed(seed)
            np.random.seed(seed)
            g = Game(RandomPlayer(1), RandomPlayer(2), 60, interactive=False)
            self.assertTrue(g.game_over)
            self.assertTrue(g.is_draw or g.winner is not None)

    def test_draw_plies_constant(self):
        self.assertEqual(DRAW_PLIES_WITHOUT_CAPTURE, 80)


if __name__ == '__main__':
    unittest.main()
