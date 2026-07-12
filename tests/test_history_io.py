"""Save/load history and mid-session difficulty APIs."""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Checkers import Game, HISTORY_HEADER  # noqa: E402
from Player import RandomPlayer, AIPlayer, get_all_legal_actions, get_pieces  # noqa: E402


def make_game():
    return Game(
        RandomPlayer(1, name='r1'),
        RandomPlayer(2, name='r2'),
        60,
        interactive=False,
        force_headless=True,
        auto_start=False,
    )


class TestHistoryAndDifficulty(unittest.TestCase):
    def test_set_difficulty_mid_session(self):
        g = make_game()
        g.new_game()
        agent = g.set_difficulty('medium', seat=1)
        self.assertEqual(agent.type, 'ab')
        self.assertEqual(g.difficulty, 'medium')
        self.assertIs(g.players[1], agent)
        # subsequent get_move legal
        move, piece = g.players[1].get_move(g.board)
        # player 2's move on start board
        legal = get_all_legal_actions(g.board, 2)
        # may have no moves if... at start p2 has moves
        self.assertTrue(legal)
        # agent might need tiny depth - medium ab depth=2 is fine
        if move is not None:
            self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))

    def test_save_load_history_roundtrip(self):
        g = make_game()
        g.new_game()
        acts = get_all_legal_actions(g.board, 1)
        move, piece = acts[0]
        g.finish_hop(move, piece)
        self.assertTrue(g.move_history)
        board_after = np.array(g.board, copy=True)

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'h.txt')
            g.save_history(path)
            with open(path, encoding='utf-8') as f:
                text = f.read()
            self.assertIn(HISTORY_HEADER, text)

            g2 = make_game()
            lines = g2.load_history(path, apply=True)
            self.assertTrue(lines)
            # Replayed board should match (single hop from start)
            self.assertTrue(np.array_equal(board_after, g2.board))
            self.assertEqual(len(get_pieces(g2.board, 1)), 12)
            self.assertEqual(len(get_pieces(g2.board, 2)), 12)


if __name__ == '__main__':
    unittest.main()
