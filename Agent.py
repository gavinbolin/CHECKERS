"""Gymnasium environment for English/American checkers.

Action space: Discrete index into the list of legal *complete turns*
(from the real rules API). Observation: 8x8 board with cell values 0-4.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    import gym
    from gym import spaces

from Player import (
    enumerate_complete_turns,
    get_pieces,
    has_any_moves,
    get_jumps,
)
from Utility import Utility

_UTIL = Utility(False, False, None, [], None)
DRAW_PLIES = 80
# Upper bound on concurrent legal complete turns (ample for 8x8 checkers)
MAX_ACTIONS = 128


def _standard_start():
    board = np.zeros((8, 8), dtype=np.int32)
    for i in range(0, 8, 2):
        _UTIL.update_board(board, None, [0, i], 2)
        _UTIL.update_board(board, None, [1, i + 1], 2)
        _UTIL.update_board(board, None, [2, i], 2)
        _UTIL.update_board(board, None, [5, i + 1], 1)
        _UTIL.update_board(board, None, [6, i], 1)
        _UTIL.update_board(board, None, [7, i + 1], 1)
    return board


class CheckersEnv(gym.Env):
    """Single-agent Gym env: the learning agent is always the side to move.

    After each successful step the environment flips `current_player`. For
    self-play style training, wrap or alternate policies externally.
    """

    metadata = {'render_modes': ['ansi', 'human']}

    def __init__(self, render_mode=None, max_plies=300):
        super().__init__()
        self.render_mode = render_mode
        self.max_plies = max_plies
        self.action_space = spaces.Discrete(MAX_ACTIONS)
        self.observation_space = spaces.Box(
            low=0, high=4, shape=(8, 8), dtype=np.int32
        )
        self.board = None
        self.current_player = 1
        self.multi_jump_piece = None
        self.plies = 0
        self.plies_since_capture = 0
        self._legal_cache = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.board = _standard_start()
        self.current_player = 1
        self.multi_jump_piece = None
        self.plies = 0
        self.plies_since_capture = 0
        self._refresh_legal()
        return self._obs(), self._info()

    def _obs(self):
        return np.array(self.board, dtype=np.int32, copy=True)

    def _refresh_legal(self):
        self._legal_cache = enumerate_complete_turns(
            self.board, self.current_player, self.multi_jump_piece
        )
        return self._legal_cache

    def legal_action_mask(self):
        """Boolean mask over action_space for currently legal actions."""
        mask = np.zeros(MAX_ACTIONS, dtype=bool)
        n = min(len(self._legal_cache), MAX_ACTIONS)
        mask[:n] = True
        return mask

    def _info(self):
        return {
            'current_player': self.current_player,
            'legal_count': len(self._legal_cache),
            'plies': self.plies,
            'multi_jump': self.multi_jump_piece,
        }

    def step(self, action):
        """Apply action index into current legal complete-turn list.

        Illegal indices leave the board unchanged, reward 0, and do not
        advance the player (no-op). Terminal transitions set terminated=True.
        """
        if self.board is None:
            raise RuntimeError('Call reset() before step()')

        terminated = False
        truncated = False
        reward = 0.0

        self._refresh_legal()
        legal = self._legal_cache

        if not legal:
            # Side to move has no moves → loses
            reward = -1.0
            terminated = True
            return self._obs(), reward, terminated, truncated, self._info()

        try:
            idx = int(action)
        except (TypeError, ValueError):
            idx = -1

        if idx < 0 or idx >= len(legal) or idx >= MAX_ACTIONS:
            # Illegal: no-op, no corruption
            return self._obs(), 0.0, False, False, {**self._info(), 'illegal': True}

        turn = legal[idx]
        # Apply full multi-jump sequence hop-by-hop so board state matches engine
        player = self.current_player
        for move, piece in turn['sequence']:
            info = _UTIL.execute_move(self.board, move, piece, player)
            if not info.get('ok'):
                # Should not happen for enumerated turns; treat as no-op
                return self._obs(), 0.0, False, False, {**self._info(), 'illegal': True}
            self.plies += 1
            if info.get('was_capture'):
                self.plies_since_capture = 0
            else:
                self.plies_since_capture += 1

        # After a complete turn, multi-jump is done
        self.multi_jump_piece = None

        other = 3 - player
        if not get_pieces(self.board, other):
            reward = 1.0
            terminated = True
        elif not get_pieces(self.board, player):
            reward = -1.0
            terminated = True
        elif self.plies_since_capture >= DRAW_PLIES:
            reward = 0.0
            terminated = True
        elif self.plies >= self.max_plies:
            reward = 0.0
            truncated = True
        else:
            self.current_player = other
            self._refresh_legal()
            if not self._legal_cache:
                # Opponent has no moves → we win
                reward = 1.0
                terminated = True

        if self.render_mode == 'human':
            self.render()

        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        symbols = {0: '.', 1: 'x', 2: 'o', 3: 'X', 4: 'O'}
        lines = []
        for r in range(8):
            lines.append(' '.join(symbols[int(self.board[r, c])] for c in range(8)))
        text = '\n'.join(lines)
        if self.render_mode == 'human':
            print(text)
            print(f'to_move={self.current_player} plies={self.plies}')
        return text
