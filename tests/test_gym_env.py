"""Tests for the shipped Gymnasium CheckersEnv."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Agent import CheckersEnv, MAX_ACTIONS  # noqa: E402
from Player import get_pieces  # noqa: E402


class TestCheckersEnv(unittest.TestCase):
    def test_reset_legal_start(self):
        env = CheckersEnv()
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (8, 8))
        self.assertTrue(np.issubdtype(obs.dtype, np.integer))
        # 12 pieces each side
        self.assertEqual(len(get_pieces(obs, 1)), 12)
        self.assertEqual(len(get_pieces(obs, 2)), 12)
        self.assertEqual(info['current_player'], 1)
        self.assertGreater(info['legal_count'], 0)

    def test_step_legal_and_illegal(self):
        env = CheckersEnv()
        obs, info = env.reset(seed=1)
        mask = env.legal_action_mask()
        legal_idx = int(np.flatnonzero(mask)[0])

        obs2, reward, term, trunc, info2 = env.step(legal_idx)
        self.assertEqual(obs2.shape, (8, 8))
        self.assertTrue(np.isfinite(reward))
        self.assertIn(term, (True, False))
        self.assertIn(trunc, (True, False))
        # Board should change on a legal opening step
        self.assertFalse(np.array_equal(obs, obs2) and not term)

        # Illegal action: out of range — board unchanged, no crash
        snap = obs2.copy()
        player = info2['current_player']
        obs3, r3, t3, tr3, info3 = env.step(MAX_ACTIONS - 1)
        if info2['legal_count'] < MAX_ACTIONS - 1:
            self.assertTrue(info3.get('illegal', False) or np.array_equal(snap, obs3))
            self.assertEqual(r3, 0.0)
            self.assertFalse(t3)

    def test_capture_path_when_present(self):
        env = CheckersEnv()
        env.reset(seed=0)
        # Craft a capture position
        env.board = np.zeros((8, 8), dtype=np.int32)
        env.board[5, 2] = 1
        env.board[4, 3] = 2
        env.board[7, 7] = 1
        env.current_player = 1
        env.multi_jump_piece = None
        env.plies = 0
        env.plies_since_capture = 0
        env._refresh_legal()
        self.assertGreater(len(env._legal_cache), 0)
        # All legal turns should be the jump (forced capture)
        for t in env._legal_cache:
            self.assertGreaterEqual(t.get('captures', 0), 1)
        obs, reward, term, trunc, info = env.step(0)
        # Captured man removed
        self.assertEqual(int(env.board[4, 3]), 0)
        self.assertEqual(int(env.board[3, 4]), 1)

    def test_episode_terminates_on_wipeout(self):
        env = CheckersEnv()
        env.reset(seed=0)
        env.board = np.zeros((8, 8), dtype=np.int32)
        env.board[5, 2] = 1
        env.board[4, 3] = 2
        # No other enemy pieces
        env.current_player = 1
        env._refresh_legal()
        obs, reward, term, trunc, info = env.step(0)
        self.assertTrue(term)
        self.assertEqual(reward, 1.0)
        self.assertEqual(len(get_pieces(env.board, 2)), 0)


if __name__ == '__main__':
    unittest.main()
