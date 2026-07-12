"""King markers, difficulty presets, history API structural tests."""
import os
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Player import difficulty_params, DIFFICULTY_PRESETS  # noqa: E402
from Utility import Utility  # noqa: E402
from Checkers import Game, make_agent  # noqa: E402
from Player import RandomPlayer  # noqa: E402


class TestDifficulty(unittest.TestCase):
    def test_all_presets(self):
        for name in DIFFICULTY_PRESETS:
            p = difficulty_params(name)
            self.assertEqual(p['name'], name)
            self.assertIn(p['method'], ('random', 'ab', 'mcts', 'expmax', 'perc'))

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            difficulty_params('nightmare')

    def test_make_agent_from_difficulty(self):
        p = difficulty_params('medium')
        agent = make_agent('bot', p['method'], 2, p['params'])
        self.assertEqual(agent.type, 'ab')


class TestKingMarkers(unittest.TestCase):
    def test_king_mark_created_and_cleared(self):
        # Mock canvas
        c = MagicMock()
        c.create_text.return_value = 99
        gui = [[0 for _ in range(8)] for _ in range(8)]
        # gui_board[col][row]
        for col in range(8):
            for row in range(8):
                gui[col][row] = f'oval-{col}-{row}'
        u = Utility(True, True, c, gui, ['blue', 'red', 'purple', 'orange', 'gray'])
        u._set_piece_visual(0, 3, 1, is_king=True)
        self.assertIn((0, 3), u.king_marks)
        c.create_text.assert_called()
        # gold outline for kings
        c.itemconfig.assert_called()
        kwargs = c.itemconfig.call_args
        # clear
        u._set_piece_visual(0, 3, 0)
        self.assertNotIn((0, 3), u.king_marks)


class TestHistoryApi(unittest.TestCase):
    def test_record_history(self):
        g = Game(
            RandomPlayer(1), RandomPlayer(2), 60,
            interactive=False, force_headless=True, auto_start=False,
        )
        g.record_history('1. P1 (5,1) ne→(4,2)')
        self.assertEqual(g.move_history[-1], '1. P1 (5,1) ne→(4,2)')


if __name__ == '__main__':
    unittest.main()
