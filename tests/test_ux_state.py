"""Unit tests for pure undo / resign / new-game state APIs."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Checkers import Game  # noqa: E402
from Player import RandomPlayer, get_pieces  # noqa: E402


def make_game():
    return Game(
        RandomPlayer(1, name='r1'),
        RandomPlayer(2, name='r2'),
        60,
        interactive=False,
        force_headless=True,
        auto_start=False,
    )


class TestUXState(unittest.TestCase):
    def test_new_game_standard_start(self):
        g = make_game()
        g.new_game()
        self.assertEqual(len(get_pieces(g.board, 1)), 12)
        self.assertEqual(len(get_pieces(g.board, 2)), 12)
        self.assertEqual(g.current_turn, 0)
        self.assertFalse(g.game_over)
        self.assertEqual(g.move_history, [])
        self.assertEqual(g.undo_stack, [])

    def test_undo_restores_prior_board(self):
        g = make_game()
        g.new_game()
        before = np.array(g.board, copy=True)
        # Apply a known legal hop for player 1 from start
        # man at (5,1) can go nw or ne depending on square — use engine
        from Player import get_all_legal_actions
        acts = get_all_legal_actions(g.board, 1)
        self.assertTrue(acts)
        move, piece = acts[0]
        g.finish_hop(move, piece)
        self.assertFalse(np.array_equal(before, g.board))
        self.assertTrue(g.undo_stack)
        self.assertTrue(g.move_history)
        ok = g.undo_move()
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(before, g.board))
        self.assertEqual(g.current_turn, 0)
        self.assertEqual(g.move_history, [])

    def test_resign_ends_game(self):
        g = make_game()
        g.new_game()
        self.assertTrue(g.resign(player_index=0))
        self.assertTrue(g.game_over)
        self.assertEqual(g.winner, 'r2')
        self.assertEqual(g.loser, 'r1')

    def test_history_records_after_hop(self):
        g = make_game()
        g.new_game()
        from Player import get_all_legal_actions
        move, piece = get_all_legal_actions(g.board, 1)[0]
        g.finish_hop(move, piece)
        self.assertEqual(len(g.move_history), 1)
        self.assertIn(move, g.move_history[0])


if __name__ == '__main__':
    unittest.main()
