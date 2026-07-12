"""Tests for Gym self-play RL trainer (real env + artifact)."""
import os
import sys
import json
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Agent import CheckersEnv  # noqa: E402
import train_rl  # noqa: E402


class TestTrainRL(unittest.TestCase):
    def test_env_dual_seat_step(self):
        env = CheckersEnv()
        obs, info = env.reset(seed=0)
        self.assertEqual(info['current_player'], 1)
        mask = env.legal_action_mask()
        a = int(np.flatnonzero(mask)[0])
        obs, r, term, trunc, info = env.step(a)
        self.assertTrue(np.isfinite(r))
        if not term:
            self.assertEqual(info['current_player'], 2)
            mask2 = env.legal_action_mask()
            self.assertTrue(mask2.any())
            a2 = int(np.flatnonzero(mask2)[0])
            obs2, r2, term2, trunc2, info2 = env.step(a2)
            self.assertTrue(np.isfinite(r2))

    def test_train_writes_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'rl.json')
            out, payload = train_rl.train(
                episodes=3, max_steps=40, out_path=path, seed=1, quiet=True
            )
            self.assertEqual(out, path)
            self.assertTrue(os.path.isfile(path))
            self.assertGreater(os.path.getsize(path), 10)
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(len(data['weights']), 64)
            self.assertIn('metrics', data)
            self.assertEqual(data['metrics']['episodes'], 3)
            self.assertGreaterEqual(data['metrics']['total_steps'], 1)


if __name__ == '__main__':
    unittest.main()
