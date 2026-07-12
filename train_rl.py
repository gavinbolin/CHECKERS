"""Self-play / RL loop on the real CheckersEnv (both seats).

Trains a linear value model, optionally evaluates vs random, and writes a
checkpoint JSON loadable by the playable `rl` / `perc` agent:

  python train_rl.py --episodes 20 --eval-games 6 --out rl_checkpoint.json
  python Checkers.py rl random --no-gui -p1 "load=rl_checkpoint.json"
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np

from Agent import CheckersEnv, MAX_ACTIONS
from Player import evaluate_board, enumerate_complete_turns, RandomPlayer


def board_features(board, player):
    """64-d features from the given player's perspective."""
    other = 3 - player
    flat = np.asarray(board, dtype=float).ravel()
    feat = np.zeros(64, dtype=float)
    feat[flat == player] = 1.0
    feat[flat == player + 2] = 2.0
    feat[flat == other] = -0.5
    feat[flat == other + 2] = -1.0
    return feat


def select_action(env, weights, bias, epsilon, rng):
    """Epsilon-greedy over legal complete turns scored by linear model + material."""
    legal = env._legal_cache
    if not legal:
        return None
    n = min(len(legal), MAX_ACTIONS)
    if rng.random() < epsilon:
        return int(rng.integers(0, n))

    player = env.current_player
    best_i, best_s = 0, -1e18
    for i in range(n):
        b = legal[i]['board']
        feat = board_features(b, player)
        score = float(np.dot(weights, feat) + bias)
        score += 0.001 * evaluate_board(b, player)
        if score > best_s:
            best_s = score
            best_i = i
    return best_i


def _play_env_game(env, policy_fn, max_steps, seed):
    """Run one dual-seat episode; policy_fn(env) -> action index or None."""
    obs, info = env.reset(seed=seed)
    traj = []
    for _ in range(max_steps):
        player = env.current_player
        action = policy_fn(env)
        if action is None:
            break
        obs, reward, terminated, truncated, info = env.step(action)
        traj.append({
            'player': player,
            'feat': board_features(obs, player),
            'reward': float(reward),
        })
        if terminated or truncated:
            break
    winner = 0
    if traj:
        last_r = traj[-1]['reward']
        last_p = traj[-1]['player']
        if last_r > 0:
            winner = last_p
        elif last_r < 0:
            winner = 3 - last_p
    return winner, traj


def eval_vs_random(weights, bias, games=10, max_steps=150, seed=0):
    """Pit linear policy (as both seats alternating) vs random on CheckersEnv.

    Returns dict with wins for learned (when it plays as P1 or P2), random, draws.
    """
    rng = np.random.default_rng(seed + 99)
    env = CheckersEnv()
    stats = {'learned': 0, 'random': 0, 'draw': 0, 'games': games}

    def learned_policy(e):
        return select_action(e, weights, bias, epsilon=0.0, rng=rng)

    def random_policy(e):
        legal = e._legal_cache
        if not legal:
            return None
        n = min(len(legal), MAX_ACTIONS)
        return int(rng.integers(0, n))

    for g in range(games):
        # Even: learned as seat that moves when current_player matches start seat
        # Use alternate policies by wrapping
        learned_is_p1 = (g % 2 == 0)

        def dual_policy(e, _lip=learned_is_p1):
            if e.current_player == 1:
                return learned_policy(e) if _lip else random_policy(e)
            return random_policy(e) if _lip else learned_policy(e)

        winner, _ = _play_env_game(env, dual_policy, max_steps, seed=seed + 1000 + g)
        if winner == 0:
            stats['draw'] += 1
        elif (winner == 1 and learned_is_p1) or (winner == 2 and not learned_is_p1):
            stats['learned'] += 1
        else:
            stats['random'] += 1
    return stats


def train(
    episodes=15,
    max_steps=150,
    out_path='rl_checkpoint.json',
    epsilon=0.2,
    lr=0.05,
    seed=0,
    quiet=False,
    eval_games=0,
):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    # Reuse one env instance (faster than constructing each episode)
    env = CheckersEnv()
    weights = rng.normal(0, 0.01, size=64)
    bias = 0.0

    wins = {1: 0, 2: 0, 0: 0}
    total_steps = 0
    episode_returns = []
    t0 = time.perf_counter()

    def policy(e):
        return select_action(e, weights, bias, epsilon, rng)

    for ep in range(episodes):
        winner, traj = _play_env_game(env, policy, max_steps, seed=seed + ep)
        wins[winner] = wins.get(winner, 0) + 1
        total_steps += len(traj)
        episode_returns.append(float(traj[-1]['reward']) if traj else 0.0)

        # Vectorized-ish update: stack features, single pass
        if traj:
            feats = np.stack([item['feat'] for item in traj], axis=0)
            targets = np.array([
                0.0 if winner == 0 else (1.0 if winner == item['player'] else -1.0)
                for item in traj
            ], dtype=float)
            preds = feats @ weights + bias
            errs = targets - preds
            weights += lr * (feats * errs[:, None]).mean(axis=0)
            bias += lr * float(errs.mean())

        if not quiet and (ep + 1) % max(1, episodes // 5) == 0:
            print(f'  episode {ep + 1}/{episodes} steps={len(traj)} wins={wins}')

    elapsed = time.perf_counter() - t0
    eval_stats = None
    if eval_games and eval_games > 0:
        eval_stats = eval_vs_random(
            weights, bias, games=eval_games, max_steps=max_steps, seed=seed
        )
        if not quiet:
            print(f'eval vs random: {eval_stats}')

    payload = {
        'weights': weights.tolist(),
        'bias': float(bias),
        'metrics': {
            'episodes': episodes,
            'total_steps': total_steps,
            'wins': wins,
            'mean_return': float(np.mean(episode_returns)) if episode_returns else 0.0,
            'elapsed_sec': elapsed,
            'epsilon': epsilon,
            'lr': lr,
            'seed': seed,
            'eval_vs_random': eval_stats,
        },
        'env': 'CheckersEnv',
        'algorithm': 'selfplay_linear_reinforce',
    }
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    if not quiet:
        print(f'Saved RL checkpoint to {out_path}')
        print(f'metrics: {payload["metrics"]}')
    return out_path, payload


def main(argv=None):
    p = argparse.ArgumentParser(description='Self-play RL on CheckersEnv')
    p.add_argument('--episodes', type=int, default=15)
    p.add_argument('--max-steps', type=int, default=150)
    p.add_argument('--out', default='rl_checkpoint.json')
    p.add_argument('--epsilon', type=float, default=0.2)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval-games', type=int, default=0,
                   help='After training, play N games vs random and log results')
    p.add_argument('--quiet', action='store_true')
    args = p.parse_args(argv)
    train(
        episodes=args.episodes,
        max_steps=args.max_steps,
        out_path=args.out,
        epsilon=args.epsilon,
        lr=args.lr,
        seed=args.seed,
        quiet=args.quiet,
        eval_games=args.eval_games,
    )


if __name__ == '__main__':
    main()
