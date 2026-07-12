import numpy as np
import random
import json
import time
from Utility import Utility, MOVE_DELTAS

###############################################################################
###########################  DIFFICULTY PRESETS  ##############################
###############################################################################
# Named levels → bot method + param string (same format as -p1/-p2).
DIFFICULTY_PRESETS = {
    'easy': {'method': 'random', 'params': None},
    'medium': {'method': 'ab', 'params': 'depth=2,time_ms=150'},
    'hard': {'method': 'mcts', 'params': 'iters=250,time_ms=400,rollout=20'},
    'expert': {'method': 'ab', 'params': 'depth=4,time_ms=800,max_depth=6'},
}


def difficulty_params(name):
    """Return {'method', 'params'} for a difficulty name (case-insensitive)."""
    if name is None:
        return None
    key = str(name).strip().lower()
    if key not in DIFFICULTY_PRESETS:
        raise ValueError(
            f"Unknown difficulty '{name}'. Choose from: {', '.join(DIFFICULTY_PRESETS)}"
        )
    preset = DIFFICULTY_PRESETS[key]
    return {'method': preset['method'], 'params': preset['params'], 'name': key}

###############################################################################
##################################  HUMAN  ####################################
###############################################################################
class HumanPlayer:
    def __init__(self, player_number, name=None):
        self.player_number = player_number
        self.type = 'human'
        self.name = name or 'human'
        self.player_string = 'Player {}: {}'.format(player_number, self.name)

    def get_move(self, board, must_use_piece=None):
        """Terminal input path (used when Tkinter GUI is unavailable)."""
        actions = get_all_legal_actions(board, self.player_number, must_use_piece)
        if not actions:
            print('No legal moves available.')
            return None, None

        pieces_with_moves = sorted({(a[1][0], a[1][1]) for a in actions})
        print('Legal pieces (forced-capture rules apply)::', pieces_with_moves)
        if must_use_piece is not None:
            print('Multi-jump: you must continue with piece', must_use_piece)

        while True:
            try:
                r = int(input('Choose piece row (0-7):: '))
                c = int(input('Choose piece column (0-7):: '))
            except ValueError:
                print('Please enter integers.')
                continue
            if not (0 <= r <= 7 and 0 <= c <= 7):
                print('Row and column must be between 0 and 7.')
                continue
            valid = get_legal_moves_for_piece(
                board, [r, c], self.player_number, must_use_piece
            )
            if not valid:
                print('That piece has no legal moves right now. Pick another.')
                continue
            print('Moves::', valid)
            val_move = input('Choose available move:: ').strip().lower()
            while val_move not in valid:
                val_move = input('Incorrect input, choose available move:: ').strip().lower()
            return val_move, [r, c]


###############################################################################
##################################  RANDOM  ###################################
###############################################################################
class RandomPlayer:
    def __init__(self, player_number, name=None):
        self.player_number = player_number
        self.type = 'random'
        self.name = name or 'random'
        self.player_string = 'Player {}: {}'.format(player_number, self.name)

    def get_move(self, board, must_use_piece=None):
        actions = get_all_legal_actions(board, self.player_number, must_use_piece)
        if not actions:
            return None, None
        move, piece = random.choice(actions)
        return move, list(piece)


###############################################################################
################################  PERCEPTRON  #################################
###############################################################################
class Perceptron:
    def __init__(self, name, ptype, player_number, param=None):
        # play_game calls Perceptron(name, method, num, params)
        # Also used as type 'rl' for linear RL checkpoints (same weight schema).
        self.player_number = player_number
        self.enum = 1 if player_number == 2 else 2
        self.name = name
        self.type = ptype if ptype in ('perc', 'rl') else ptype
        self.player_string = 'Player {}: '.format(player_number) + str(self.name)
        self.u = Utility(False, False, None, [], None)
        self.param = param
        self.cfg = parse_ai_params('perc' if ptype == 'rl' else ptype, param)
        if ptype == 'rl' and param:
            # ensure load key parsed under rl defaults
            self.cfg = parse_ai_params('rl', param)

        self.weights = np.random.randn(64) * 0.01
        self.bias = 0.0
        self.learning_rate = float(self.cfg.get('lr', 0.01))
        self.weights_loaded = False

        load_path = self.cfg.get('load')
        if load_path:
            self.load_weights(load_path)

    def get_move(self, board, must_use_piece=None):
        # Prefer complete-turn enumeration so multi-jump lines are scored as wholes
        turns = enumerate_complete_turns(board, self.player_number, must_use_piece)
        if not turns:
            return None, None

        move = None
        piece = None
        best = -float('inf')
        for t in turns:
            features = self.extract_features(t['board'])
            score = self.predict(features)
            if score > best:
                best = score
                m, p = t['first']
                move = m
                piece = list(p)
        return move, piece

    def predict(self, x):
        return float(np.dot(x, self.weights) + self.bias)

    def train(self, x, target):
        pred = self.predict(x)
        error = target - pred
        self.weights += self.learning_rate * error * x
        self.bias += self.learning_rate * error

    def extract_features(self, board):
        if not isinstance(board, np.ndarray) or board.shape != (8, 8):
            raise ValueError(
                f"Expected 2D board with shape (8, 8), got {type(board)} "
                f"with shape {getattr(board, 'shape', None)}"
            )
        features = np.zeros(64, dtype=float)
        board_flat = board.flatten()
        features[board_flat == self.player_number] = 1
        features[board_flat == self.player_number + 2] = 2
        features[board_flat == self.enum] = -0.5
        features[board_flat == self.enum + 2] = -1
        return features

    def save_weights(self, filename="perceptron_weights.json"):
        with open(filename, 'w') as f:
            json.dump({
                'weights': self.weights.tolist(),
                'bias': float(self.bias),
                'player_number': int(self.player_number),
            }, f)
        return filename

    def load_weights(self, filename="perceptron_weights.json"):
        """Load JSON from train_selfplay or train_rl (weights + bias)."""
        with open(filename, 'r') as f:
            data = json.load(f)
        self.weights = np.array(data['weights'], dtype=float)
        self.bias = float(data['bias'])
        if self.weights.shape != (64,):
            raise ValueError(f'Expected 64 weights, got {self.weights.shape}')
        self.weights_loaded = True
        return True


def load_linear_agent(path, player_number, name='rl_loaded', agent_type='rl'):
    """Factory: playable linear agent from a checkpoint path (perc or rl)."""
    return Perceptron(name, agent_type, player_number, param=f'load={path}')


###############################################################################
###########################  SEARCH AGENTS (AI)  ##############################
###############################################################################
# Shared silent utility for search (no GUI updates).
_SEARCH_UTIL = Utility(False, False, None, [], None)

MAN_VALUE = 100
KING_VALUE = 175


def parse_ai_params(method, params):
    """Parse -p1/-p2 strings into a config dict.

    Examples:
      mcts:  "300" | "iters=400,c=1.4" | "time_ms=500,iters=5000"
      ab:    "3"   | "depth=4" | "time_ms=400,depth=8"
      expmax:"2"   | "depth=3"
      perc:  "load=weights.json" | "lr=0.02"
    """
    cfg = {
        'mcts': {'iters': 350, 'c': 1.41, 'rollout': 35, 'time_ms': 0},
        'ab': {'depth': 4, 'time_ms': 0, 'max_depth': 4},
        'expmax': {'depth': 3, 'time_ms': 0},
        'perc': {'load': None, 'lr': 0.01},
        'rl': {'load': None, 'lr': 0.01},
    }.get(method, {'time_ms': 0, 'load': None}).copy()

    if not params:
        return cfg

    text = str(params).strip()
    if text.isdigit():
        if method == 'mcts':
            cfg['iters'] = int(text)
        else:
            cfg['depth'] = int(text)
            cfg['max_depth'] = int(text)
        return cfg

    max_depth_explicit = False
    for part in text.replace(';', ',').split(','):
        part = part.strip()
        if not part or '=' not in part:
            continue
        key, val = part.split('=', 1)
        key = key.strip().lower()
        val = val.strip()
        try:
            if key in ('iters', 'iter', 'n', 'simulations'):
                cfg['iters'] = int(val)
            elif key in ('c', 'exploration', 'uct'):
                cfg['c'] = float(val)
            elif key in ('depth', 'd'):
                cfg['depth'] = int(val)
                if not max_depth_explicit:
                    cfg['max_depth'] = int(val)
            elif key in ('max_depth', 'maxdepth', 'md'):
                cfg['max_depth'] = int(val)
                max_depth_explicit = True
            elif key in ('rollout', 'rollout_depth', 'rd'):
                cfg['rollout'] = int(val)
            elif key in ('time_ms', 'time', 'budget_ms', 'ms'):
                # bare "time=1" treated as seconds if value looks like small seconds
                v = float(val)
                if key == 'time' and v < 100:
                    cfg['time_ms'] = int(v * 1000)
                else:
                    cfg['time_ms'] = int(v)
            elif key in ('load', 'weights', 'w'):
                cfg['load'] = val
            elif key in ('lr', 'learning_rate'):
                cfg['lr'] = float(val)
        except ValueError:
            pass
    return cfg


def turn_is_capture(turn):
    """True if a complete-turn dict includes at least one capture hop."""
    seq = turn.get('sequence') or []
    if len(seq) > 1:
        return True
    board_before = turn.get('board_before')
    # Heuristic: multi-hop sequences are captures; single hop check via length of path
    # Prefer explicit flag if present
    if turn.get('captures', 0) > 0:
        return True
    # Compare piece counts if we have prior board (optional)
    return len(seq) > 1


def order_turns(turns, player):
    """Capture-first, then static eval descending (for maximizing player)."""
    def key(t):
        caps = int(t.get('captures', 0) or 0)
        ev = evaluate_board(t['board'], player)
        return (caps, ev)

    return sorted(turns, key=key, reverse=True)


def board_key(board, to_move):
    """Hashable key for transposition table."""
    return (to_move, board.tobytes())


def evaluate_board(board, player):
    """Heuristic score from `player`'s perspective (higher is better)."""
    other = 3 - player
    my_pieces = get_pieces(board, player)
    opp_pieces = get_pieces(board, other)

    if not opp_pieces:
        return 100000.0
    if not my_pieces:
        return -100000.0
    if not has_any_moves(board, player):
        return -100000.0
    if not has_any_moves(board, other):
        return 100000.0

    score = 0.0
    for r, c in my_pieces:
        val = int(board[r, c])
        if val == player + 2:
            score += KING_VALUE
        else:
            score += MAN_VALUE
            # Encourage men toward promotion
            progress = (7 - r) if player == 1 else r
            score += 3.0 * progress
        # Slight center preference
        score += 1.5 * (3.5 - abs(c - 3.5))

    for r, c in opp_pieces:
        val = int(board[r, c])
        if val == other + 2:
            score -= KING_VALUE
        else:
            score -= MAN_VALUE
            progress = (7 - r) if other == 1 else r
            score -= 3.0 * progress
        score -= 1.5 * (3.5 - abs(c - 3.5))

    # Mobility
    my_mob = len(get_all_legal_actions(board, player))
    opp_mob = len(get_all_legal_actions(board, other))
    score += 2.0 * (my_mob - opp_mob)
    return score


def enumerate_complete_turns(board, player, must_use_piece=None):
    """Enumerate full legal turns (multi-jump sequences expanded).

    Returns list of dicts:
      {
        'first': (move, piece),   # what get_move should return
        'sequence': [(move, piece), ...],
        'board': final_board after the full turn,
        'captures': int,
      }
    """
    results = []

    def dfs(b, piece_constraint, sequence, captures):
        actions = get_all_legal_actions(b, player, piece_constraint)
        if not actions:
            if sequence:
                results.append({
                    'first': sequence[0],
                    'sequence': list(sequence),
                    'board': np.array(b, copy=True),
                    'captures': captures,
                })
            return

        for move, piece in actions:
            nb = np.array(b, copy=True)
            info = _SEARCH_UTIL.execute_move(nb, move, piece, player)
            if not info.get('ok'):
                continue
            new_seq = sequence + [(move, list(piece))]
            new_caps = captures + (1 if info.get('was_capture') else 0)
            if info.get('was_capture') and not info.get('promoted'):
                more = get_jumps(nb, info['new_pos'])
                if more:
                    dfs(nb, list(info['new_pos']), new_seq, new_caps)
                    continue
            results.append({
                'first': new_seq[0],
                'sequence': new_seq,
                'board': nb,
                'captures': new_caps,
            })

    dfs(board, must_use_piece, [], 0)
    return results


def apply_random_full_turn(board, player, must_use_piece=None):
    """Apply one random complete turn; return new board or None if no moves."""
    turns = enumerate_complete_turns(board, player, must_use_piece)
    if not turns:
        return None
    choice = random.choice(turns)
    return choice['board']


def terminal_result(board, to_move, root_player):
    """Return +1 / -1 / 0 if game over from root_player view, else None."""
    other = 3 - root_player
    if not get_pieces(board, other):
        return 1.0
    if not get_pieces(board, root_player):
        return -1.0
    if not has_any_moves(board, to_move):
        # side to move loses
        return -1.0 if to_move == root_player else 1.0
    return None


class MCTSNode:
    """Node for multi-jump-aware MCTS (edges = complete turns)."""

    __slots__ = (
        'board', 'to_move', 'root_player', 'parent', 'turn',
        'children', 'untried', 'n', 'w', 'c',
    )

    def __init__(self, board, to_move, root_player, parent=None, turn=None, c=1.41):
        self.board = board
        self.to_move = to_move
        self.root_player = root_player
        self.parent = parent
        self.turn = turn  # the complete turn dict that led here
        self.children = []
        self.untried = None
        self.n = 0
        self.w = 0.0
        self.c = c

    def _ensure_untried(self, must_use_piece=None):
        if self.untried is None:
            # must_use_piece only applies at root (mid multi-jump in live game)
            constraint = must_use_piece if self.parent is None else None
            self.untried = enumerate_complete_turns(self.board, self.to_move, constraint)
            random.shuffle(self.untried)

    def is_terminal(self):
        return terminal_result(self.board, self.to_move, self.root_player) is not None

    def ucb(self, parent_n, chooser):
        """UCB1. `w` is always stored from root_player's perspective.

        When the opponent is choosing, invert exploit so they pick what hurts us.
        """
        if self.n == 0:
            return float('inf')
        exploit = self.w / self.n
        if chooser != self.root_player:
            exploit = -exploit
        explore = self.c * np.sqrt(np.log(parent_n + 1e-9) / self.n)
        return exploit + explore

    def select_child(self):
        return max(self.children, key=lambda ch: ch.ucb(self.n, self.to_move))

    def expand(self, must_use_piece=None):
        self._ensure_untried(must_use_piece)
        if not self.untried:
            return self
        turn = self.untried.pop()
        child_board = turn['board']
        child = MCTSNode(
            child_board,
            3 - self.to_move,
            self.root_player,
            parent=self,
            turn=turn,
            c=self.c,
        )
        self.children.append(child)
        return child

    def rollout(self, max_depth):
        term = terminal_result(self.board, self.to_move, self.root_player)
        if term is not None:
            return term

        b = np.array(self.board, copy=True)
        player = self.to_move
        for _ in range(max_depth):
            term = terminal_result(b, player, self.root_player)
            if term is not None:
                return term
            nxt = apply_random_full_turn(b, player)
            if nxt is None:
                return -1.0 if player == self.root_player else 1.0
            b = nxt
            player = 3 - player

        # Depth cutoff: use scaled heuristic
        ev = evaluate_board(b, self.root_player)
        return float(np.tanh(ev / 400.0))

    def backpropagate(self, reward):
        node = self
        while node is not None:
            node.n += 1
            # reward is always from root_player's perspective
            node.w += reward
            node = node.parent


# Transposition-table bound types (standard alpha-beta)
TT_EXACT = 0
TT_LOWER = 1  # fail-high: value is a lower bound
TT_UPPER = 2  # fail-low: value is an upper bound


def _turn_key(turn):
    """Stable key for a complete-turn dict (first hop only)."""
    m, p = turn['first']
    return (m, int(p[0]), int(p[1]))


class AIPlayer:
    """Search-based agents: mcts | ab (alpha-beta) | expmax (expectimax).

    Uses complete turns (multi-jump sequences) under English/American rules.
    get_move returns only the *first hop*; the game loop re-invokes for
    multi-jump continuations (must_use_piece set).

    Time budgets: pass time_ms=N (or time=0.5 for seconds) to stop search when
    the budget expires. Alpha-beta uses iterative deepening when time_ms > 0.
    TT stores (depth, value, bound, best_move_key) for cutoffs and move ordering.
    """

    def __init__(self, player_number, name, method, params=None):
        self.player_number = player_number
        self.name = name
        self.type = method
        self.params = params
        self.cfg = parse_ai_params(method, params)
        self.player_string = 'Player {}: {}'.format(player_number, method)
        if params:
            self.player_string += f'[{params}]'
        self._deadline = None
        self._tt = {}  # key -> (depth, value, bound, best_move_key|None)
        self.last_search_stats = {}
        self.last_pv = []  # principal variation as list of turn keys

    def get_move(self, board, must_use_piece=None):
        if self.type == 'mcts':
            return self._mcts_move(board, must_use_piece)
        if self.type == 'ab':
            return self._alphabeta_move(board, must_use_piece)
        if self.type == 'expmax':
            return self._expectimax_move(board, must_use_piece)
        return self._mcts_move(board, must_use_piece)

    def get_mcts_move(self, board):
        """Back-compat for older Checkers multiprocessing path."""
        return self.get_move(board, must_use_piece=None)

    def _start_clock(self):
        time_ms = int(self.cfg.get('time_ms', 0) or 0)
        if time_ms > 0:
            self._deadline = time.perf_counter() + (time_ms / 1000.0)
        else:
            self._deadline = None

    def _timed_out(self):
        return self._deadline is not None and time.perf_counter() >= self._deadline

    # ----- MCTS -----
    def _mcts_move(self, board, must_use_piece=None):
        turns = enumerate_complete_turns(board, self.player_number, must_use_piece)
        if not turns:
            return None, None
        if len(turns) == 1:
            m, p = turns[0]['first']
            return m, list(p)

        iters = max(1, int(self.cfg.get('iters', 350)))
        c = float(self.cfg.get('c', 1.41))
        rollout_depth = max(1, int(self.cfg.get('rollout', 35)))
        self._start_clock()

        root = MCTSNode(
            np.array(board, copy=True),
            self.player_number,
            self.player_number,
            c=c,
        )

        done_iters = 0
        for _ in range(iters):
            if self._timed_out():
                break
            node = root
            while not node.is_terminal():
                if self._timed_out():
                    break
                constraint = must_use_piece if node is root else None
                node._ensure_untried(constraint)
                if node.untried:
                    node = node.expand(constraint)
                    break
                if node.children:
                    node = node.select_child()
                    continue
                break
            reward = node.rollout(rollout_depth)
            node.backpropagate(reward)
            done_iters += 1

        self.last_search_stats = {'iters': done_iters, 'method': 'mcts'}

        if not root.children:
            m, p = random.choice(turns)['first']
            return m, list(p)

        best = max(root.children, key=lambda ch: ch.n)
        m, p = best.turn['first']
        return m, list(p)

    # ----- Alpha-beta (iterative deepening + quiescence + TT bounds/PV) -----
    def _alphabeta_move(self, board, must_use_piece=None):
        turns = enumerate_complete_turns(board, self.player_number, must_use_piece)
        if not turns:
            return None, None
        if len(turns) == 1:
            m, p = turns[0]['first']
            self.last_pv = [_turn_key(turns[0])]
            return m, list(p)

        base_depth = max(1, int(self.cfg.get('depth', 4)))
        max_depth = int(self.cfg.get('max_depth', base_depth))
        if max_depth < base_depth:
            max_depth = base_depth
        time_ms = int(self.cfg.get('time_ms', 0) or 0)
        self._start_clock()
        # Keep TT across ID depths; clear only at search start
        self._tt = {}
        self.last_pv = []

        # Iterative deepening when timed or when max_depth > depth
        if time_ms > 0:
            depths = range(1, max_depth + 1)
        elif max_depth > base_depth:
            depths = range(1, max_depth + 1)
        else:
            depths = [base_depth]

        best_turn = order_turns(turns, self.player_number)[0]
        completed_depth = 0
        tt_hits = 0

        for depth in depths:
            if self._timed_out():
                break
            alpha = -float('inf')
            beta = float('inf')
            ordered = order_turns(turns, self.player_number)
            if self.last_pv:
                prefer = self.last_pv[0]
                ordered = (
                    [t for t in ordered if _turn_key(t) == prefer]
                    + [t for t in ordered if _turn_key(t) != prefer]
                )
            depth_best = None
            depth_score = -float('inf')
            timed_out_mid = False

            for turn in ordered:
                if self._timed_out():
                    timed_out_mid = True
                    break
                score, hits = self._ab(
                    turn['board'],
                    depth - 1,
                    alpha,
                    beta,
                    maximizing=False,
                    to_move=3 - self.player_number,
                )
                tt_hits += hits
                if score > depth_score:
                    depth_score = score
                    depth_best = turn
                alpha = max(alpha, depth_score)

            if timed_out_mid and depth_best is None:
                break
            if depth_best is not None:
                best_turn = depth_best
                completed_depth = depth
                self.last_pv = [_turn_key(best_turn)]
                # Store root exact entry for tests / next ID layer
                root_key = board_key(board, self.player_number)
                self._tt[root_key] = (
                    depth, depth_score, TT_EXACT, _turn_key(best_turn)
                )
            if self._timed_out():
                break

        self.last_search_stats = {
            'depth': completed_depth,
            'method': 'ab',
            'tt_size': len(self._tt),
            'tt_hits': tt_hits,
            'pv': list(self.last_pv),
            'has_bound_types': True,
        }
        m, p = best_turn['first']
        return m, list(p)

    def _ab(self, board, depth, alpha, beta, maximizing, to_move):
        """Returns (value, tt_hits)."""
        hits = 0
        if self._timed_out():
            return evaluate_board(board, self.player_number), hits

        term = terminal_result(board, to_move, self.player_number)
        if term is not None:
            return term * 100000.0, hits

        key = board_key(board, to_move)
        entry = self._tt.get(key)
        if entry is not None and entry[0] >= depth:
            edepth, eval_, bound, _bm = entry
            hits = 1
            if bound == TT_EXACT:
                return eval_, hits
            if bound == TT_LOWER and eval_ >= beta:
                return eval_, hits
            if bound == TT_UPPER and eval_ <= alpha:
                return eval_, hits
            # Partial info: tighten window
            if bound == TT_LOWER:
                alpha = max(alpha, eval_)
            elif bound == TT_UPPER:
                beta = min(beta, eval_)

        if depth <= 0:
            return self._quiescence(board, alpha, beta, maximizing, to_move, qdepth=3), hits

        turns = order_turns(enumerate_complete_turns(board, to_move), to_move)
        if not turns:
            val = -100000.0 if to_move == self.player_number else 100000.0
            self._tt[key] = (depth, val, TT_EXACT, None)
            return val, hits

        # TT move ordering hint
        if entry is not None and entry[3] is not None:
            prefer = entry[3]
            turns = (
                [t for t in turns if _turn_key(t) == prefer]
                + [t for t in turns if _turn_key(t) != prefer]
            )

        best_move_key = None
        orig_alpha = alpha

        if maximizing:
            value = -float('inf')
            for turn in turns:
                if self._timed_out():
                    break
                child, ch = self._ab(
                    turn['board'], depth - 1, alpha, beta, False, 3 - to_move
                )
                hits += ch
                if child > value:
                    value = child
                    best_move_key = _turn_key(turn)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = float('inf')
            for turn in turns:
                if self._timed_out():
                    break
                child, ch = self._ab(
                    turn['board'], depth - 1, alpha, beta, True, 3 - to_move
                )
                hits += ch
                if child < value:
                    value = child
                    best_move_key = _turn_key(turn)
                beta = min(beta, value)
                if alpha >= beta:
                    break

        if value <= orig_alpha:
            bound = TT_UPPER
        elif value >= beta:
            bound = TT_LOWER
        else:
            bound = TT_EXACT
        self._tt[key] = (depth, value, bound, best_move_key)
        return value, hits

    def _quiescence(self, board, alpha, beta, maximizing, to_move, qdepth):
        """Stand-pat eval; only explore capturing turns to reduce horizon effect."""
        if self._timed_out() or qdepth <= 0:
            return evaluate_board(board, self.player_number)

        term = terminal_result(board, to_move, self.player_number)
        if term is not None:
            return term * 100000.0

        stand = evaluate_board(board, self.player_number)
        if maximizing:
            if stand >= beta:
                return stand
            alpha = max(alpha, stand)
        else:
            if stand <= alpha:
                return stand
            beta = min(beta, stand)

        turns = [
            t for t in enumerate_complete_turns(board, to_move)
            if t.get('captures', 0) > 0
        ]
        if not turns:
            return stand
        turns = order_turns(turns, to_move)

        if maximizing:
            value = stand
            for turn in turns:
                if self._timed_out():
                    break
                value = max(
                    value,
                    self._quiescence(
                        turn['board'], alpha, beta, False, 3 - to_move, qdepth - 1
                    ),
                )
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value

        value = stand
        for turn in turns:
            if self._timed_out():
                break
            value = min(
                value,
                self._quiescence(
                    turn['board'], alpha, beta, True, 3 - to_move, qdepth - 1
                ),
            )
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    # ----- Expectimax -----
    def _expectimax_move(self, board, must_use_piece=None):
        depth = max(1, int(self.cfg.get('depth', 3)))
        turns = enumerate_complete_turns(board, self.player_number, must_use_piece)
        if not turns:
            return None, None
        if len(turns) == 1:
            m, p = turns[0]['first']
            return m, list(p)

        best_score = -float('inf')
        best_turn = turns[0]
        for turn in order_turns(turns, self.player_number):
            score = self._expectimax(
                turn['board'],
                depth - 1,
                maximizing=False,
                to_move=3 - self.player_number,
            )
            if score > best_score:
                best_score = score
                best_turn = turn

        m, p = best_turn['first']
        return m, list(p)

    def _expectimax(self, board, depth, maximizing, to_move):
        term = terminal_result(board, to_move, self.player_number)
        if term is not None:
            return term * 100000.0
        if depth <= 0:
            return evaluate_board(board, self.player_number)

        turns = enumerate_complete_turns(board, to_move)
        if not turns:
            return -100000.0 if to_move == self.player_number else 100000.0

        if maximizing:
            return max(
                self._expectimax(t['board'], depth - 1, False, 3 - to_move)
                for t in turns
            )

        total = 0.0
        for t in turns:
            total += self._expectimax(t['board'], depth - 1, True, 3 - to_move)
        return total / len(turns)


###############################################################################
##############################  RULES / MOVES  ################################
###############################################################################

def digitize(move):
    if move == 'ne':
        return 0
    if move == 'nw':
        return 1
    if move == 'se':
        return 2
    if move == 'sw':
        return 3
    return None


def undigitize(n):
    return {0: 'ne', 1: 'nw', 2: 'se', 3: 'sw'}.get(n)


def get_pieces(board, p):
    pieces = []
    for r in range(board.shape[0]):
        for c in range(board.shape[1]):
            if (board[r, c] == p) or (board[r, c] == p + 2):
                pieces.append([r, c])
    return pieces


def _player_from_cell(val):
    """Return (player_number, is_king) for a board cell value, or (None, False)."""
    if val == 1:
        return 1, False
    if val == 2:
        return 2, False
    if val == 3:
        return 1, True
    if val == 4:
        return 2, True
    return None, False


def enemy_values(player_number):
    """Board values belonging to the opponent of player_number."""
    if player_number == 1:
        return (2, 4)
    return (1, 3)


def _directions_for_piece(val):
    """Diagonal directions a piece value may move (before occupancy checks)."""
    player, is_king = _player_from_cell(val)
    if player is None:
        return []
    if is_king:
        return [('se', 1, 1), ('sw', 1, -1), ('ne', -1, 1), ('nw', -1, -1)]
    if player == 1:
        # Player 1 starts at bottom; men advance toward row 0
        return [('ne', -1, 1), ('nw', -1, -1)]
    return [('se', 1, 1), ('sw', 1, -1)]


def get_jumps(board, piece):
    """Return jump direction names available from piece (ignores forced-capture)."""
    if not piece:
        return []
    r, c = int(piece[0]), int(piece[1])
    if not (0 <= r < 8 and 0 <= c < 8):
        return []
    val = int(board[r, c])
    player, _ = _player_from_cell(val)
    if player is None:
        return []
    enemies = enemy_values(player)
    jumps = []
    for name, dr, dc in _directions_for_piece(val):
        mid_r, mid_c = r + dr, c + dc
        end_r, end_c = r + 2 * dr, c + 2 * dc
        if not (0 <= mid_r < 8 and 0 <= mid_c < 8):
            continue
        if not (0 <= end_r < 8 and 0 <= end_c < 8):
            continue
        if int(board[mid_r, mid_c]) in enemies and int(board[end_r, end_c]) == 0:
            jumps.append(name)
    return jumps


def get_steps(board, piece):
    """Return non-capturing step direction names available from piece."""
    if not piece:
        return []
    r, c = int(piece[0]), int(piece[1])
    if not (0 <= r < 8 and 0 <= c < 8):
        return []
    val = int(board[r, c])
    if _player_from_cell(val)[0] is None:
        return []
    steps = []
    for name, dr, dc in _directions_for_piece(val):
        mid_r, mid_c = r + dr, c + dc
        if 0 <= mid_r < 8 and 0 <= mid_c < 8 and int(board[mid_r, mid_c]) == 0:
            steps.append(name)
    return steps


def player_has_jumps(board, player_number):
    """True if any of the player's pieces can currently jump."""
    for p in get_pieces(board, player_number):
        if get_jumps(board, p):
            return True
    return False


def get_available_moves(board, piece, player_number=None, must_use_piece=None):
    """Legal direction names for a piece under English/American checkers rules.

    - Men: forward diagonals only; kings: all four diagonals
    - Forced capture: if the side has any jump, only jumps are legal
    - Multi-jump: if must_use_piece is set, only jumps from that piece are legal
    """
    return get_legal_moves_for_piece(board, piece, player_number, must_use_piece)


def get_legal_moves_for_piece(board, piece, player_number=None, must_use_piece=None):
    if not piece:
        return []
    r, c = int(piece[0]), int(piece[1])
    if not (0 <= r < 8 and 0 <= c < 8):
        return []

    val = int(board[r, c])
    owner, _ = _player_from_cell(val)
    if owner is None:
        return []
    if player_number is not None and owner != player_number:
        return []

    pn = player_number if player_number is not None else owner

    # Multi-jump continuation: only this piece, only jumps
    if must_use_piece is not None:
        if [r, c] != list(must_use_piece) and (r, c) != tuple(must_use_piece):
            return []
        return get_jumps(board, [r, c])

    # Forced capture: if any jump exists for the side, quiet moves are illegal
    if player_has_jumps(board, pn):
        return get_jumps(board, [r, c])
    return get_steps(board, [r, c])


def get_all_legal_actions(board, player_number, must_use_piece=None):
    """All legal (move_name, piece) pairs for the player under current rules."""
    actions = []
    if must_use_piece is not None:
        pieces = [list(must_use_piece)]
    else:
        pieces = get_pieces(board, player_number)

    for p in pieces:
        for m in get_legal_moves_for_piece(board, p, player_number, must_use_piece):
            actions.append((m, list(p)))
    return actions


def has_any_moves(board, player_number, must_use_piece=None):
    """True if the player has at least one legal action."""
    return bool(get_all_legal_actions(board, player_number, must_use_piece))


def is_jump_direction(board, piece, move):
    """True if applying this direction from piece would capture."""
    return move in get_jumps(board, piece)


def destination_for_move(board, piece, move, player_number=None):
    """Landing square (row, col) for a legal-looking direction, or None."""
    if move not in MOVE_DELTAS or not piece:
        return None
    dr, dc = MOVE_DELTAS[move]
    r, c = int(piece[0]), int(piece[1])
    if player_number is None:
        player_number, _ = _player_from_cell(int(board[r, c]))
    if player_number is None:
        return None
    enemies = enemy_values(player_number)
    mid_r, mid_c = r + dr, c + dc
    end_r, end_c = r + 2 * dr, c + 2 * dc

    if (
        0 <= mid_r < 8 and 0 <= mid_c < 8
        and int(board[mid_r, mid_c]) in enemies
        and 0 <= end_r < 8 and 0 <= end_c < 8
        and int(board[end_r, end_c]) == 0
    ):
        return (end_r, end_c)
    if 0 <= mid_r < 8 and 0 <= mid_c < 8 and int(board[mid_r, mid_c]) == 0:
        return (mid_r, mid_c)
    return None


def would_promote(board, piece, dest, player_number):
    """True if a non-king landing on dest would become a king."""
    r0, c0 = int(piece[0]), int(piece[1])
    val = int(board[r0, c0])
    _, is_king = _player_from_cell(val)
    if is_king:
        return False
    dest_r = int(dest[0])
    if player_number == 1 and dest_r == 0:
        return True
    if player_number == 2 and dest_r == 7:
        return True
    return False


def apply_full_turn(board, first_move, piece, player_number, utility=None):
    """Apply a move and automatically continue multi-jumps (for AI/sim).

    Returns (new_board, info) where info includes captures, promotions, path.
    For multi-jump branches after the first move, chooses randomly among jumps.
    Prefer calling execute_move once per hop when the player chooses each hop.
    """
    if utility is None:
        utility = Utility(False, False, None, [], None)

    b = board.copy() if board is not None else board
    # work in-place on a copy
    work = np.array(board, copy=True)
    path = []
    total_captures = 0
    promoted = False
    pos = list(piece)
    move = first_move

    while move is not None:
        before = int(work[pos[0], pos[1]])
        info = utility.execute_move(work, move, pos, player_number)
        if not info.get('ok'):
            break
        path.append((move, list(pos), info.get('new_pos')))
        if info.get('was_capture'):
            total_captures += 1
        pos = list(info['new_pos'])
        if info.get('promoted'):
            promoted = True
            break  # English draughts: crowning ends the turn
        # Continue multi-jump if more jumps exist
        cont = get_jumps(work, pos)
        if not cont:
            break
        move = random.choice(cont)  # only used in sim helper
    return work, {
        'captures': total_captures,
        'promoted': promoted,
        'final_pos': pos,
        'path': path,
    }
