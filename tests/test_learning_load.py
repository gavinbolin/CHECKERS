"""Train RL checkpoint and load into playable agent via factory."""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import train_rl  # noqa: E402
from Checkers import make_agent  # noqa: E402
from Player import get_all_legal_actions, load_linear_agent  # noqa: E402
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


class TestLearningLoad(unittest.TestCase):
    def test_train_eval_and_playable_load(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'rl.json')
            out, payload = train_rl.train(
                episodes=4,
                max_steps=40,
                out_path=path,
                seed=2,
                quiet=True,
                eval_games=4,
            )
            self.assertTrue(os.path.isfile(out))
            self.assertIsNotNone(payload['metrics'].get('eval_vs_random'))
            ev = payload['metrics']['eval_vs_random']
            self.assertEqual(ev['games'], 4)
            self.assertEqual(ev['learned'] + ev['random'] + ev['draw'], 4)

            agent = make_agent('rl1', 'rl', 1, f'load={path}')
            self.assertTrue(agent.weights_loaded)
            b = start_board()
            move, piece = agent.get_move(b)
            legal = get_all_legal_actions(b, 1)
            self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))

            agent2 = load_linear_agent(path, 1)
            self.assertTrue(np.allclose(agent.weights, agent2.weights))


if __name__ == '__main__':
    unittest.main()
