"""Tests for self-play weight save/load and legal play with loaded weights."""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Player import Perceptron, get_all_legal_actions  # noqa: E402
from Utility import Utility  # noqa: E402
import train_selfplay  # noqa: E402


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


class TestSelfPlay(unittest.TestCase):
    def test_train_writes_and_load_differs_from_random(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'w.json')
            out, learner, wins = train_selfplay.train(
                games=6, out_path=path, seed=7, quiet=True, lr=0.05
            )
            self.assertTrue(os.path.isfile(path))
            self.assertEqual(out, path)

            fresh = Perceptron('fresh', 'perc', 1, param=None)
            loaded = Perceptron('loaded', 'perc', 1, param=f'load={path}')
            self.assertTrue(loaded.weights_loaded)

            # Loaded weights should match file / trainer, not a fresh random init
            self.assertTrue(np.allclose(loaded.weights, learner.weights))
            self.assertAlmostEqual(loaded.bias, learner.bias)
            # Extremely unlikely identical to a new random draw
            self.assertFalse(np.allclose(loaded.weights, fresh.weights))

            b = start_board()
            move, piece = loaded.get_move(b)
            legal = get_all_legal_actions(b, 1)
            self.assertTrue(
                any(m == move and list(p) == list(piece) for m, p in legal)
            )

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'rt.json')
            p = Perceptron('p', 'perc', 1)
            p.weights = np.linspace(-1, 1, 64)
            p.bias = 0.42
            p.save_weights(path)
            q = Perceptron('q', 'perc', 1)
            q.load_weights(path)
            self.assertTrue(np.allclose(p.weights, q.weights))
            self.assertAlmostEqual(p.bias, q.bias)


if __name__ == '__main__':
    unittest.main()
