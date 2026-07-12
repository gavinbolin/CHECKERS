"""Self-play trainer for the linear Perceptron checker agent.

Generates games under the real rules engine (forced capture + multi-jump),
labels board features by game outcome, updates weights, and saves JSON.

Usage:
  python train_selfplay.py --games 40 --out weights/perceptron.json
  python Checkers.py perc random -p1 "load=weights/perceptron.json"
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

from Player import (
    Perceptron,
    RandomPlayer,
    AIPlayer,
    enumerate_complete_turns,
    get_pieces,
    has_any_moves,
    terminal_result,
)
from Utility import Utility

_UTIL = Utility(False, False, None, [], None)
DRAW_PLIES = 80


def initial_board():
    board = np.zeros((8, 8), dtype=np.uint8)
    for i in range(0, 8, 2):
        _UTIL.update_board(board, None, [0, i], 2)
        _UTIL.update_board(board, None, [1, i + 1], 2)
        _UTIL.update_board(board, None, [2, i], 2)
        _UTIL.update_board(board, None, [5, i + 1], 1)
        _UTIL.update_board(board, None, [6, i], 1)
        _UTIL.update_board(board, None, [7, i + 1], 1)
    return board


def play_training_game(agent1, agent2, max_plies=300):
    """Play one game; return (winner_player_num or 0 for draw, trajectory).

    trajectory: list of (player_number, feature_vector) after each of that
    player's moves.
    """
    board = initial_board()
    players = {1: agent1, 2: agent2}
    to_move = 1
    plies = 0
    plies_since_capture = 0
    trajectory = []  # (player, features)
    multi = None

    while plies < max_plies:
        if not has_any_moves(board, to_move, multi):
            winner = 3 - to_move
            return winner, trajectory

        agent = players[to_move]
        move, piece = agent.get_move(board, must_use_piece=multi)
        if move is None or piece is None:
            winner = 3 - to_move
            return winner, trajectory

        info = _UTIL.execute_move(board, move, piece, to_move)
        if not info.get('ok'):
            winner = 3 - to_move
            return winner, trajectory

        plies += 1
        if info.get('was_capture'):
            plies_since_capture = 0
        else:
            plies_since_capture += 1

        # Record position after this hop (features from mover's perspective)
        extractor = Perceptron('_feat', 'perc', to_move)
        trajectory.append((to_move, extractor.extract_features(board)))

        # Win by wipeout
        other = 3 - to_move
        if not get_pieces(board, other):
            return to_move, trajectory

        # Multi-jump continuation
        if info.get('was_capture') and not info.get('promoted'):
            from Player import get_jumps
            more = get_jumps(board, info['new_pos'])
            if more:
                multi = list(info['new_pos'])
                continue

        multi = None
        if plies_since_capture >= DRAW_PLIES:
            return 0, trajectory
        to_move = other

    return 0, trajectory


def train(
    games=40,
    out_path='perceptron_weights.json',
    seed=0,
    opponent='random',
    lr=0.02,
    quiet=False,
):
    random.seed(seed)
    np.random.seed(seed)

    # Train one shared weight vector from player-1's perspective; when training
    # as player 2 we flip the feature polarity via that agent's extract_features.
    learner = Perceptron('perc_train', 'perc', 1, param=f'lr={lr}')
    # Second seat also uses same weights but player_number=2 features
    learner2 = Perceptron('perc_train2', 'perc', 2, param=f'lr={lr}')
    learner2.weights = learner.weights
    learner2.bias = learner.bias
    learner2.learning_rate = learner.learning_rate

    if opponent == 'random':
        def make_opp(num):
            return RandomPlayer(num, name='random')
    elif opponent == 'self':
        def make_opp(num):
            return learner if num == 1 else learner2
    else:
        def make_opp(num):
            return AIPlayer(num, 'ab', 'ab', 'depth=2')

    wins = {1: 0, 2: 0, 0: 0}

    for g in range(games):
        # Alternate who uses learned weights as P1 vs P2
        if g % 2 == 0:
            a1, a2 = learner, make_opp(2)
            if opponent == 'self':
                a2 = learner2
        else:
            a1, a2 = make_opp(1), learner2
            if opponent == 'self':
                a1 = learner

        winner, traj = play_training_game(a1, a2)
        wins[winner] = wins.get(winner, 0) + 1

        # Outcome targets from each player's view: +1 win, -1 loss, 0 draw
        for player_num, features in traj:
            if winner == 0:
                target = 0.0
            elif winner == player_num:
                target = 1.0
            else:
                target = -1.0
            # Always update the shared weight arrays on learner
            learner.train(features, target)
        # keep learner2 aliases in sync
        learner2.weights = learner.weights
        learner2.bias = learner.bias

        if not quiet and (g + 1) % max(1, games // 5) == 0:
            print(f'  game {g + 1}/{games}  wins P1={wins[1]} P2={wins[2]} draw={wins[0]}')

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    learner.save_weights(out_path)
    if not quiet:
        print(f'Saved weights to {out_path}')
        print(f'Results over {games} games: {wins}')
    return out_path, learner, wins


def main(argv=None):
    p = argparse.ArgumentParser(description='Self-play train Perceptron checkers agent')
    p.add_argument('--games', type=int, default=40)
    p.add_argument('--out', default='perceptron_weights.json')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--opponent', choices=['random', 'self', 'ab'], default='random')
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--quiet', action='store_true')
    args = p.parse_args(argv)
    train(
        games=args.games,
        out_path=args.out,
        seed=args.seed,
        opponent=args.opponent,
        lr=args.lr,
        quiet=args.quiet,
    )


if __name__ == '__main__':
    main()
