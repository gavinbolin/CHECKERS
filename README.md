# CHECKERS

English/American checkers engine with click-to-move GUI, bot spectator mode, search agents (MCTS / alpha-beta / expectimax), linear self-play training, and a Gymnasium environment.

## Requirements

```bash
pip install -r requirements.txt
```

- Python 3.9+
- `numpy`, `gymnasium` (optional Tkinter for the GUI)

## Play

```bash
# Human vs random (GUI)
python Checkers.py human random

# Human vs medium difficulty bot
python Checkers.py human random -d medium

# Watch two bots (hold SPACE to fast-forward)
python Checkers.py mcts random -p1 "iters=200,time_ms=300"
```

### Headless / no board (fast testing)

Use **`--no-gui`** or **`--headless`** so a single game does **not** open the board window:

```bash
python Checkers.py random ab -n 1 --no-gui -p2 "depth=2,time_ms=100"
python Checkers.py random random -n 1 --headless -d hard
```

- `n>1` is always headless batch mode.
- `--no-gui` cannot be combined with a `human` player.

### Difficulty presets

| Name | Bot |
|------|-----|
| `easy` | random |
| `medium` | alpha-beta depth 2 |
| `hard` | MCTS (time-budgeted) |
| `expert` | deeper alpha-beta |

```bash
python Checkers.py human random -d hard
```

In the GUI, use the **Diff** dropdown to change difficulty mid-session (bot seat).

### GUI controls

- **Undo** / **Resign** / **New Game**
- **Save Hist** / **Load Hist** — simple text history (`# checkers-history v1`)
- Kings show a gold **K** marker
- Move history panel on the right
- Hold **SPACE** to fast-forward bot moves

## Agents

| Type | Role |
|------|------|
| `human` | Click or terminal input |
| `random` | Random legal moves |
| `ab` | Alpha-beta + TT (bounds + PV) + quiescence |
| `mcts` | Monte-Carlo tree search (full turns) |
| `expmax` | Expectimax |
| `perc` / `rl` | Linear value agent; load checkpoint with `load=path` |

Param examples:

```text
-p1 "depth=3,time_ms=400,max_depth=6"
-p1 "iters=300,time_ms=500,rollout=20"
-p1 "load=rl_checkpoint.json"
```

## Training

```bash
# Linear self-play (perceptron-style labels)
python train_selfplay.py --games 40 --out perceptron_weights.json

# Gym dual-seat self-play / RL (+ optional eval vs random)
python train_rl.py --episodes 20 --eval-games 10 --out rl_checkpoint.json

# Play with a trained checkpoint
python Checkers.py rl random --no-gui -p1 "load=rl_checkpoint.json"
python Checkers.py perc random --no-gui -p1 "load=perceptron_weights.json"
```

## Tests

```bash
python -m unittest discover -s tests -q
```

CI runs the same command on push/PR (see `.github/workflows/ci.yml`).

## Project layout

| Path | Purpose |
|------|---------|
| `Checkers.py` | Game loop, GUI, CLI |
| `Player.py` | Agents, rules helpers, search, difficulty |
| `Utility.py` | Board updates / drawing |
| `Agent.py` | Gymnasium `CheckersEnv` |
| `train_rl.py` / `train_selfplay.py` | Training entry points |
| `tests/` | Unit tests |
