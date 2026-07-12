"""Search strength: TT bound types / PV and legal difficulty moves."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Player import (  # noqa: E402
    AIPlayer,
    TT_EXACT,
    TT_LOWER,
    TT_UPPER,
    get_all_legal_actions,
    difficulty_params,
    DIFFICULTY_PRESETS,
)
from Checkers import make_agent  # noqa: E402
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


class TestSearchStrength(unittest.TestCase):
    def test_ab_tt_has_bound_types_and_pv(self):
        b = start_board()
        ai = AIPlayer(1, 'ab', 'ab', 'depth=3')
        move, piece = ai.get_move(b)
        legal = get_all_legal_actions(b, 1)
        self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))
        stats = ai.last_search_stats
        self.assertTrue(stats.get('has_bound_types'))
        self.assertGreaterEqual(stats.get('tt_size', 0), 1)
        self.assertTrue(ai.last_pv)
        # TT entries are 4-tuples (depth, value, bound, best_move)
        sample = next(iter(ai._tt.values()))
        self.assertEqual(len(sample), 4)
        self.assertIn(sample[2], (TT_EXACT, TT_LOWER, TT_UPPER))

    def test_ab_id_legal_moves(self):
        b = start_board()
        ai = AIPlayer(1, 'ab', 'ab', 'time_ms=120,max_depth=4,depth=2')
        move, piece = ai.get_move(b)
        legal = get_all_legal_actions(b, 1)
        self.assertTrue(any(m == move and list(p) == list(piece) for m, p in legal))
        self.assertIn('pv', ai.last_search_stats)

    def test_difficulty_presets_legal(self):
        b = start_board()
        for name in DIFFICULTY_PRESETS:
            preset = difficulty_params(name)
            agent = make_agent('bot', preset['method'], 1, preset['params'])
            # random has no search; still legal
            if agent.type == 'random':
                move, piece = agent.get_move(b)
            else:
                # keep search tiny
                if agent.type == 'ab':
                    agent.cfg['depth'] = 1
                    agent.cfg['max_depth'] = 1
                    agent.cfg['time_ms'] = 0
                if agent.type == 'mcts':
                    agent.cfg['iters'] = 20
                    agent.cfg['rollout'] = 5
                    agent.cfg['time_ms'] = 50
                move, piece = agent.get_move(b)
            legal = get_all_legal_actions(b, 1)
            self.assertTrue(
                any(m == move and list(p) == list(piece) for m, p in legal),
                msg=f'difficulty {name} illegal {move} {piece}',
            )


if __name__ == '__main__':
    unittest.main()
