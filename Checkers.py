# Checkers engine with English/American rules:
#  - Forced captures
#  - Multi-jump chains
#  - Men move forward; kings all diagonals (no flying kings)
#  - Promotion ends a multi-jump (crowning stops the turn)
#  - Win: capture all enemy pieces, or opponent has no legal moves
#  - Draw: 80 plies (40 full moves) without a capture
#
# GUI: human click-to-move, or bot-vs-bot spectator (hold SPACE to fast-forward).
#
# Modified 10.3.2023 by Chris Archibald for experiments / MCTS hooks.

import argparse
import numpy as np
try:
    import tkinter as tk
    from tkinter import *
    graphics = True
except ImportError as err:
    graphics = False

from Player import (
    HumanPlayer, RandomPlayer, Perceptron, AIPlayer,
    get_legal_moves_for_piece, has_any_moves, get_jumps,
    player_has_jumps, destination_for_move, get_all_legal_actions,
    difficulty_params, DIFFICULTY_PRESETS,
)
from Utility import Utility, MOVE_DELTAS

HISTORY_HEADER = '# checkers-history v1'

CELL = 50
BOARD_PX = CELL * 8

# 40 full moves without a capture → draw (each side moving once = 2 plies)
DRAW_PLIES_WITHOUT_CAPTURE = 80

# Spectator pacing (milliseconds)
DELAY_THINK_NORMAL = 350
DELAY_HOP_NORMAL = 550
DELAY_TURN_NORMAL = 650
DELAY_THINK_FAST = 5
DELAY_HOP_FAST = 25
DELAY_TURN_FAST = 30

#List of symbols
symbols = ['.', 'X', 'O']

###############################################################################
###################################  GAME  ####################################
###############################################################################
class Game:
    def __init__(
        self, player1, player2, time, interactive, verbose=False,
        force_headless=False, difficulty=None, auto_start=True,
    ):
        self.players = [player1, player2]
        self.colors = ['blue', 'red', 'purple', 'orange', 'gray']
        self.current_turn = 0
        self.board = np.zeros([8, 8]).astype(np.uint8)
        self.gui_board = []
        self.game_over = False
        self.winner = None
        self.loser = None
        self.is_draw = False
        self.ai_turn_limit = time
        self.interactive = interactive
        self.verbose = verbose
        self.force_headless = force_headless
        self.difficulty = difficulty
        self.count = 0  # plies completed
        self.plies_since_capture = 0

        # Multi-jump: when set, only this piece may move (must jump)
        self.multi_jump_piece = None

        # Pure state for undo / history (no Tk required)
        self.undo_stack = []
        self.move_history = []  # list of human-readable hop strings

        # Click-to-move / spectator GUI state
        self.selected_piece = None
        self.legal_destinations = {}
        self.highlights = []
        self.last_move_marks = []
        self.waiting_for_human = False
        self.squares = []
        self.root = None
        self.space_held = False
        self.spectator_mode = False
        self.last_move_text = ''
        self.history_list = None

        # GUI only when interactive, Tk available, and not forced headless.
        self.use_gui = bool(graphics and interactive and not force_headless)
        self.spectator_mode = self.use_gui and all(
            p.type != 'human' for p in self.players
        )

        if self.use_gui:
            self.root = tk.Tk()
            title = 'CHECKERS — Spectator' if self.spectator_mode else 'CHECKERS'
            if difficulty:
                title += f' [{difficulty}]'
            self.root.title(title)

            self.player_string = tk.Label(
                self.root, text=player1.player_string, font=('Segoe UI', 11, 'bold')
            )
            self.player_string.pack(pady=(6, 0))

            self.move_string = tk.Label(
                self.root, text='Ready', font=('Consolas', 10), fg='#222222'
            )
            self.move_string.pack()

            # Fast-forward indicator (spacebar)
            self.speed_frame = tk.Frame(self.root)
            self.speed_frame.pack(pady=4)
            self.speed_indicator = tk.Label(
                self.speed_frame,
                text='  Hold SPACE to fast-forward  ',
                font=('Segoe UI', 10, 'bold'),
                bg='#2d2d2d',
                fg='#f0f0f0',
                padx=10,
                pady=4,
            )
            self.speed_indicator.pack()

            self.hint_string = tk.Label(
                self.root,
                text=(
                    'Spectator: watch bots · SPACE fast-forward · Undo/Resign/New below'
                    if self.spectator_mode
                    else 'Click pieces · kings show K · Undo / Resign / New Game'
                ),
                fg='#444444',
            )
            self.hint_string.pack(pady=(0, 2))

            # Control buttons (pure state APIs wired to GUI)
            btn_row = tk.Frame(self.root)
            btn_row.pack(pady=4)
            tk.Button(btn_row, text='Undo', command=self.on_undo_clicked, width=10).pack(
                side=tk.LEFT, padx=3
            )
            tk.Button(btn_row, text='Resign', command=self.on_resign_clicked, width=10).pack(
                side=tk.LEFT, padx=3
            )
            tk.Button(btn_row, text='New Game', command=self.on_new_game_clicked, width=10).pack(
                side=tk.LEFT, padx=3
            )
            tk.Button(btn_row, text='Save Hist', command=self.on_save_history, width=10).pack(
                side=tk.LEFT, padx=3
            )
            tk.Button(btn_row, text='Load Hist', command=self.on_load_history, width=10).pack(
                side=tk.LEFT, padx=3
            )
            # Mid-session difficulty (applies to non-human seats)
            tk.Label(btn_row, text='Diff:', font=('Segoe UI', 9)).pack(side=tk.LEFT, padx=(8, 2))
            self._diff_var = tk.StringVar(value=difficulty or 'medium')
            diff_menu = tk.OptionMenu(
                btn_row, self._diff_var,
                *sorted(DIFFICULTY_PRESETS.keys()),
                command=self.on_difficulty_chosen,
            )
            diff_menu.pack(side=tk.LEFT, padx=2)

            body = tk.Frame(self.root)
            body.pack()
            self.c = tk.Canvas(body, width=BOARD_PX, height=BOARD_PX, highlightthickness=0)
            self.c.pack(side=tk.LEFT)
            hist_frame = tk.Frame(body)
            hist_frame.pack(side=tk.LEFT, fill=tk.Y, padx=6)
            tk.Label(hist_frame, text='Move history', font=('Segoe UI', 9, 'bold')).pack()
            self.history_list = tk.Listbox(
                hist_frame, width=28, height=18, font=('Consolas', 9)
            )
            self.history_list.pack(fill=tk.Y, expand=True)

            self.u = Utility(True, True, self.c, self.gui_board, self.colors)

            self._build_board_gui()
            self.c.bind('<Button-1>', self.on_canvas_click)

            for widget in (self.root, self.c):
                widget.bind('<KeyPress-space>', self._on_space_press)
                widget.bind('<KeyRelease-space>', self._on_space_release)
            self.root.bind('<KeyPress-space>', self._on_space_press)
            self.root.bind('<KeyRelease-space>', self._on_space_release)
            self.root.focus_force()
            self.c.focus_set()

            self.start_state()
            self._update_speed_indicator()
            if auto_start:
                self.root.after(80, self.play_turn)
                self.root.mainloop()
        else:
            self.u = Utility(False, False, None, self.gui_board, self.colors)
            self.start_state()
            if auto_start:
                self.gameloop()

    # ------------------------------------------------------------------
    # Spacebar / pacing
    # ------------------------------------------------------------------
    def _on_space_press(self, event=None):
        if self.game_over:
            return
        if not self.space_held:
            self.space_held = True
            self._update_speed_indicator()

    def _on_space_release(self, event=None):
        if self.space_held:
            self.space_held = False
            self._update_speed_indicator()

    def _update_speed_indicator(self):
        if not self.use_gui or self.root is None:
            return
        if self.space_held:
            self.speed_indicator.configure(
                text='  ⚡ FAST-FORWARD  (release SPACE for normal speed)  ',
                bg='#c62828',
                fg='#ffffff',
            )
        else:
            self.speed_indicator.configure(
                text='  Hold SPACE to fast-forward  ',
                bg='#2d2d2d',
                fg='#f0f0f0',
            )

    def _think_delay(self):
        return DELAY_THINK_FAST if self.space_held else DELAY_THINK_NORMAL

    def _hop_delay(self):
        return DELAY_HOP_FAST if self.space_held else DELAY_HOP_NORMAL

    def _turn_delay(self):
        return DELAY_TURN_FAST if self.space_held else DELAY_TURN_NORMAL

    def _log(self, *args):
        if self.verbose or (self.interactive and not self.use_gui):
            print(*args)

    def _set_move_status(self, text):
        self.last_move_text = text
        if self.use_gui and self.root is not None:
            self.move_string.configure(text=text)
        elif self.verbose:
            print(text)

    def _clear_last_move_marks(self):
        if not self.use_gui or self.root is None:
            self.last_move_marks = []
            return
        for item in self.last_move_marks:
            try:
                self.c.delete(item)
            except Exception:
                pass
        self.last_move_marks = []

    def _show_last_move(self, from_pos, to_pos, was_capture=False):
        """Draw a trail from the square the piece left to where it landed."""
        if not self.use_gui or self.root is None:
            return
        self._clear_last_move_marks()
        if not from_pos or not to_pos:
            return
        fr, fc = int(from_pos[0]), int(from_pos[1])
        tr, tc = int(to_pos[0]), int(to_pos[1])
        # From square (dim gold)
        x0, y0 = fc * CELL, fr * CELL
        self.last_move_marks.append(self.c.create_rectangle(
            x0 + 2, y0 + 2, x0 + CELL - 2, y0 + CELL - 2,
            outline='#FFD54F', width=3
        ))
        # To square (bright)
        x1, y1 = tc * CELL, tr * CELL
        color = '#FF6F00' if was_capture else '#29B6F6'
        self.last_move_marks.append(self.c.create_rectangle(
            x1 + 2, y1 + 2, x1 + CELL - 2, y1 + CELL - 2,
            outline=color, width=3
        ))
        # Keep pieces on top
        for c in range(8):
            for r in range(8):
                self.c.tag_raise(self.gui_board[c][r])

    def _build_board_gui(self):
        """Draw checkerboard squares and piece ovals (click targets)."""
        light = '#d0a87a'
        dark = '#6b3f24'
        self.squares = [[None for _ in range(8)] for _ in range(8)]

        for r in range(8):
            for c in range(8):
                x0, y0 = c * CELL, r * CELL
                fill = light if (r + c) % 2 == 0 else dark
                self.squares[r][c] = self.c.create_rectangle(
                    x0, y0, x0 + CELL, y0 + CELL,
                    fill=fill, outline='#3d2414', width=1
                )

        pad = 6
        for col in range(8):
            column = []
            for row in range(8):
                x0, y0 = col * CELL, row * CELL
                oid = self.c.create_oval(
                    x0 + pad, y0 + pad, x0 + CELL - pad, y0 + CELL - pad,
                    fill='', outline='', width=2
                )
                column.append(oid)
            self.gui_board.append(column)

    def start_state(self):
        # Standard setup: player 2 (top) rows 0-2, player 1 (bottom) rows 5-7
        self.board[:, :] = 0
        for i in range(0, 8, 2):
            self.u.update_board(self.board, None, [0, i], 2)
            self.u.update_board(self.board, None, [1, i + 1], 2)
            self.u.update_board(self.board, None, [2, i], 2)
            self.u.update_board(self.board, None, [3, i + 1], 0)
            self.u.update_board(self.board, None, [4, i], 0)
            self.u.update_board(self.board, None, [5, i + 1], 1)
            self.u.update_board(self.board, None, [6, i], 1)
            self.u.update_board(self.board, None, [7, i + 1], 1)

    # ------------------------------------------------------------------
    # Pure state APIs (unit-tested without Tk)
    # ------------------------------------------------------------------
    def snapshot_state(self):
        """Return a deep-enough copy of mutable game fields for undo."""
        return {
            'board': np.array(self.board, copy=True),
            'current_turn': self.current_turn,
            'multi_jump_piece': (
                list(self.multi_jump_piece) if self.multi_jump_piece is not None else None
            ),
            'count': self.count,
            'plies_since_capture': self.plies_since_capture,
            'game_over': self.game_over,
            'winner': self.winner,
            'loser': self.loser,
            'is_draw': self.is_draw,
            'move_history': list(self.move_history),
        }

    def restore_state(self, snap):
        """Restore fields from snapshot_state()."""
        self.board = np.array(snap['board'], copy=True)
        self.current_turn = snap['current_turn']
        mp = snap['multi_jump_piece']
        self.multi_jump_piece = list(mp) if mp is not None else None
        self.count = snap['count']
        self.plies_since_capture = snap['plies_since_capture']
        self.game_over = snap['game_over']
        self.winner = snap['winner']
        self.loser = snap['loser']
        self.is_draw = snap['is_draw']
        self.move_history = list(snap['move_history'])

    def push_undo_snapshot(self):
        """Push current state so undo_move() can restore it."""
        self.undo_stack.append(self.snapshot_state())

    def undo_move(self):
        """Undo the last hop. Returns True if a snapshot was restored."""
        if not self.undo_stack:
            return False
        snap = self.undo_stack.pop()
        self.restore_state(snap)
        self.waiting_for_human = False
        self.clear_selection()
        self._sync_gui_from_board()
        self._refresh_history_list()
        if self.use_gui and self.root is not None and not self.game_over:
            self.player_string.configure(
                text=self.players[self.current_turn].player_string + ' (undone)'
            )
            # Resume turn loop for bots / human
            self.root.after(50, self.play_turn)
        return True

    def resign(self, player_index=None):
        """Current player (or player_index) resigns; opponent wins.

        Returns True if resign applied.
        """
        if self.game_over:
            return False
        if player_index is None:
            player_index = self.current_turn
        if player_index not in (0, 1):
            return False
        winner = self.players[1 - player_index]
        self._declare_winner(winner, reason='resign')
        return True

    def new_game(self):
        """Reset board to standard start; clear undo/history; player 1 to move."""
        self.undo_stack.clear()
        self.move_history.clear()
        self.game_over = False
        self.winner = None
        self.loser = None
        self.is_draw = False
        self.current_turn = 0
        self.count = 0
        self.plies_since_capture = 0
        self.multi_jump_piece = None
        self.waiting_for_human = False
        self.clear_selection()
        self._clear_last_move_marks()
        # Clear board then start
        self.board[:, :] = 0
        if self.use_gui and self.u is not None:
            # wipe visuals
            for r in range(8):
                for c in range(8):
                    self.u._set_piece_visual(r, c, 0)
        self.start_state()
        self._refresh_history_list()
        if self.use_gui and self.root is not None:
            self.player_string.configure(text=self.players[0].player_string)
            self.move_string.configure(text='New game')
            self.root.after(80, self.play_turn)
        return True

    def record_history(self, text):
        """Append a completed hop line to move history."""
        self.move_history.append(text)
        self._refresh_history_list()

    def set_difficulty(self, name, seat=1):
        """Mid-session difficulty change for a seat (default player 2).

        Returns the new agent. Pure API — no Tk required.
        """
        preset = difficulty_params(name)
        agent = make_agent(
            f"{preset['method']}#{preset['name']}",
            preset['method'],
            seat + 1,
            preset['params'],
        )
        self.players[seat] = agent
        self.difficulty = preset['name']
        return agent

    def save_history(self, path):
        """Write PGN-like text history of recorded hops to path."""
        lines = [HISTORY_HEADER, '# start standard']
        for line in self.move_history:
            lines.append(line)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        return path

    def load_history(self, path, apply=True):
        """Load history file. If apply=True, reset and replay hops on this game.

        Returns list of history lines (non-comment).
        """
        with open(path, 'r', encoding='utf-8') as f:
            raw = f.read().splitlines()
        records = [
            ln.strip() for ln in raw
            if ln.strip() and not ln.strip().startswith('#')
        ]
        if apply:
            self._replay_history_lines(records)
        return records

    def _replay_history_lines(self, records):
        """Reset to start and re-apply hops parsed from history lines.

        Expected line format produced by finish_hop/record_history:
          '{count}. P{n} (r, c) move→(r2, c2)[ capture][ KING]'
        """
        import re
        self.new_game()
        # new_game may schedule play_turn in GUI; clear history after reset
        self.move_history.clear()
        self.undo_stack.clear()
        pat = re.compile(
            r'P(\d)\s+\((\d+),\s*(\d+)\)\s+(ne|nw|se|sw)→\((\d+),\s*(\d+)\)'
        )
        for line in records:
            m = pat.search(line)
            if not m:
                continue
            pn = int(m.group(1))
            r, c = int(m.group(2)), int(m.group(3))
            move = m.group(4)
            # Ensure correct side to move
            if self.players[self.current_turn].player_number != pn:
                # skip or force turn — only apply if legal for current
                pass
            legal = get_legal_moves_for_piece(
                self.board, [r, c], pn, self.multi_jump_piece
            )
            if move not in legal:
                # try applying if current player matches
                if self.players[self.current_turn].player_number != pn:
                    continue
            cont = self.finish_hop(move, [r, c])
            # finish_hop advances turn when not multi-jump
            if cont:
                # stay on multi-jump
                continue
        self._refresh_history_list()
        self._sync_gui_from_board()
        return True

    def on_difficulty_chosen(self, name):
        try:
            # Prefer seat 1 (player 2) if non-human, else seat 0
            seat = 1 if self.players[1].type != 'human' else 0
            if self.players[seat].type == 'human':
                self._set_move_status('No bot seat to apply difficulty')
                return
            agent = self.set_difficulty(name, seat=seat)
            self._set_move_status(f'Difficulty → {name} ({agent.player_string})')
        except Exception as e:
            self._set_move_status(f'Difficulty error: {e}')

    def on_save_history(self):
        path = 'game_history.txt'
        try:
            from tkinter import filedialog
            path = filedialog.asksaveasfilename(
                defaultextension='.txt',
                filetypes=[('Text', '*.txt'), ('All', '*.*')],
                initialfile='game_history.txt',
            ) or path
        except Exception:
            pass
        self.save_history(path)
        self._set_move_status(f'Saved history → {path}')

    def on_load_history(self):
        path = 'game_history.txt'
        try:
            from tkinter import filedialog
            path = filedialog.askopenfilename(
                filetypes=[('Text', '*.txt'), ('All', '*.*')],
            ) or path
        except Exception:
            pass
        try:
            self.load_history(path, apply=True)
            self._set_move_status(f'Loaded history ← {path}')
            if self.use_gui and self.root is not None and not self.game_over:
                self.root.after(80, self.play_turn)
        except Exception as e:
            self._set_move_status(f'Load failed: {e}')

    def _refresh_history_list(self):
        if self.history_list is None:
            return
        self.history_list.delete(0, tk.END)
        for line in self.move_history:
            self.history_list.insert(tk.END, line)
        if self.move_history:
            self.history_list.see(tk.END)

    def _sync_gui_from_board(self):
        """Redraw all piece ovals/king marks from self.board."""
        if not self.use_gui or self.u is None:
            return
        for r in range(8):
            for c in range(8):
                val = int(self.board[r, c])
                if val == 0:
                    self.u._set_piece_visual(r, c, 0)
                elif val in (1, 2):
                    self.u._set_piece_visual(r, c, val, is_king=False)
                else:
                    base = val - 2
                    self.u._set_piece_visual(r, c, base, is_king=True)

    def on_undo_clicked(self):
        if not self.undo_move():
            self._set_move_status('Nothing to undo')

    def on_resign_clicked(self):
        if not self.resign():
            self._set_move_status('Cannot resign now')

    def on_new_game_clicked(self):
        self.new_game()

    def gameloop(self):
        while not self.game_over:
            if self.interactive and not self.use_gui:
                self.u.print_board(self.board)
                command = input("Press enter to continue game, Type x to end game: ")
                if command == 'x':
                    break
            self.make_move()
            if self.count > 2000:
                self._declare_draw(reason='move limit safety')
                break

        if self.interactive and not self.use_gui:
            print('Game is over.  Thanks for playing')

    # ------------------------------------------------------------------
    # Event-driven turn loop (graphics mode)
    # ------------------------------------------------------------------
    def play_turn(self):
        """Start (or continue) the current player's turn."""
        if self.game_over:
            return

        current_player = self.players[self.current_turn]
        self.clear_selection()

        if not has_any_moves(self.board, current_player.player_number, self.multi_jump_piece):
            if self.multi_jump_piece is not None:
                self.multi_jump_piece = None
            self._declare_winner(
                self.players[int(not self.current_turn)],
                reason='opponent has no moves'
            )
            return

        if current_player.type == 'human':
            self.waiting_for_human = True
            if self.multi_jump_piece is not None:
                r, c = self.multi_jump_piece
                self.player_string.configure(
                    text=f'{current_player.player_string} — MULTI-JUMP: continue with the highlighted piece'
                )
                self.select_piece(r, c, force=True)
            elif player_has_jumps(self.board, current_player.player_number):
                self.player_string.configure(
                    text=f'{current_player.player_string} — jump required (forced capture)'
                )
            else:
                self.player_string.configure(
                    text=f'{current_player.player_string} — click a piece'
                )
            return

        # Bot turn (including spectator mode)
        self.waiting_for_human = False
        mode = ' ⚡' if self.space_held else ''
        self.player_string.configure(
            text=f'{current_player.player_string} thinking...{mode}'
        )
        if self.root is not None:
            self.root.after(self._think_delay(), self._ai_hop_once)
        else:
            self._ai_hop_once()

    def _ai_hop_once(self):
        """Execute a single AI hop, then schedule multi-jump continuation or next turn."""
        if self.game_over:
            return

        current_player = self.players[self.current_turn]
        if current_player.type == 'human':
            return

        # All search agents (mcts / ab / expmax / random / perc) share get_move.
        # Multi-jump continuations pass must_use_piece so search stays on that piece.
        try:
            move, piece = current_player.get_move(
                self.board, must_use_piece=self.multi_jump_piece
            )
        except NotImplementedError as e:
            print('AI error for Player {}: {}'.format(current_player.player_number, e))
            raise Exception('Game Over') from e

        continues = self.finish_hop(move, piece)
        if continues and not self.game_over and self.use_gui:
            # Pace multi-jump hops so spectators can see each capture
            self.root.after(self._hop_delay(), self._ai_hop_once)

    def _declare_winner(self, winner_player, reason=''):
        loser_player = (
            self.players[0] if winner_player is self.players[1] else self.players[1]
        )
        self.winner = winner_player.name
        self.loser = loser_player.name
        self.game_over = True
        self.is_draw = False
        win_text = winner_player.player_string + ' wins!'
        if reason:
            win_text = f'{win_text} ({reason})'
        if self.use_gui and self.root is not None:
            self.player_string.configure(text=win_text)
            self.speed_indicator.configure(
                text='  Game over  ',
                bg='#1565C0',
                fg='#ffffff',
            )
        print(win_text)
        print('Game over!')

    def _declare_draw(self, reason='no captures'):
        self.game_over = True
        self.is_draw = True
        self.winner = None
        self.loser = None
        text = f'Draw! ({reason})'
        if self.use_gui and self.root is not None:
            self.player_string.configure(text=text)
            self.speed_indicator.configure(
                text='  Draw  ',
                bg='#6A1B9A',
                fg='#ffffff',
            )
        print(text)
        print('Game over!')

    def finish_hop(self, move, piece):
        """Apply one hop (step or single jump). Returns True if multi-jump continues."""
        if self.game_over:
            return False

        current_player = self.players[self.current_turn]
        pn = current_player.player_number
        is_human = current_player.type == 'human'

        if move is None or piece is None:
            self.multi_jump_piece = None
            self._declare_winner(
                self.players[int(not self.current_turn)],
                reason='no legal move'
            )
            return False

        legal = get_legal_moves_for_piece(
            self.board, piece, pn, self.multi_jump_piece
        )
        if move not in legal:
            print(f'Illegal move rejected: {move} from {piece} (legal={legal})')
            self.multi_jump_piece = None
            self._declare_winner(
                self.players[int(not self.current_turn)],
                reason='illegal move'
            )
            return False

        # Snapshot before applying so Undo restores prior legal position
        self.push_undo_snapshot()
        self.count += 1

        from_pos = list(piece)
        info = self.u.execute_move(self.board, move, piece, pn)
        if not info.get('ok'):
            self.multi_jump_piece = None
            self._declare_winner(
                self.players[int(not self.current_turn)],
                reason='failed move'
            )
            return False

        if info.get('was_capture'):
            self.plies_since_capture = 0
        else:
            self.plies_since_capture += 1

        new_pos = info['new_pos']
        cap = ' capture' if info.get('was_capture') else ''
        promo = ' KING' if info.get('promoted') else ''
        hist = (
            f'{self.count}. P{pn} {tuple(from_pos)} {move}→{tuple(new_pos)}{cap}{promo}'
        )
        self.record_history(hist)
        self._show_last_move(from_pos, new_pos, was_capture=info.get('was_capture'))
        self._set_move_status(
            f'Ply {self.count} | {current_player.player_string}: '
            f'{tuple(from_pos)} {move} → {tuple(new_pos)}{cap}{promo}'
        )
        self._log(self.last_move_text)

        # Win by elimination
        if self.game_won(pn):
            self.multi_jump_piece = None
            self._declare_winner(current_player, reason='captured all pieces')
            return False

        # Multi-jump continuation (English: crowning ends the chain)
        if info.get('was_capture') and not info.get('promoted'):
            further = get_jumps(self.board, new_pos)
            if further:
                self.multi_jump_piece = list(new_pos)
                if self.use_gui:
                    self.player_string.configure(
                        text=f'{current_player.player_string} — multi-jump…'
                    )
                return True

        # End of this player's turn
        self.multi_jump_piece = None

        if self.plies_since_capture >= DRAW_PLIES_WITHOUT_CAPTURE:
            self._declare_draw(
                reason=f'{DRAW_PLIES_WITHOUT_CAPTURE} plies without capture'
            )
            return False

        self.current_turn = int(not self.current_turn)
        if self.use_gui and self.root is not None:
            nxt = self.players[self.current_turn]
            self.player_string.configure(text=nxt.player_string)
            # Humans need the next play_turn; bots too (paced)
            delay = 80 if is_human else self._turn_delay()
            self.root.after(delay, self.play_turn)
        else:
            self._log(
                'Current Turn:', self.players[self.current_turn].name,
                'symbol:', symbols[self.players[self.current_turn].player_number]
            )
        return False

    # ------------------------------------------------------------------
    # Click selection + move highlights
    # ------------------------------------------------------------------
    def on_canvas_click(self, event):
        # Clicks only for human turns; still allow focus for spacebar
        self.c.focus_set()
        if not self.waiting_for_human or self.game_over:
            return

        col = event.x // CELL
        row = event.y // CELL
        if not (0 <= row < 8 and 0 <= col < 8):
            return

        player = self.players[self.current_turn]
        pn = player.player_number

        # 1) Click a highlighted legal destination → make the hop
        if self.selected_piece is not None and (row, col) in self.legal_destinations:
            move = self.legal_destinations[(row, col)]
            piece = list(self.selected_piece)
            self.clear_selection()
            self.waiting_for_human = False
            continues = self.finish_hop(move, piece)
            if continues and not self.game_over:
                self.waiting_for_human = True
                r, c = self.multi_jump_piece
                self.player_string.configure(
                    text=f'{player.player_string} — MULTI-JUMP: click next landing square'
                )
                self.select_piece(r, c, force=True)
            return

        # Mid multi-jump: cannot switch pieces or cancel
        if self.multi_jump_piece is not None:
            mr, mc = self.multi_jump_piece
            if row == mr and col == mc:
                self.select_piece(row, col, force=True)
            else:
                self.player_string.configure(
                    text='Multi-jump in progress — you must continue with the same piece'
                )
            return

        # 2) Click one of your own pieces → select & light legal squares
        cell = int(self.board[row, col])
        if cell == pn or cell == pn + 2:
            self.select_piece(row, col)
            return

        # 3) Click empty / opponent → deselect
        self.clear_selection()
        if player_has_jumps(self.board, pn):
            self.player_string.configure(
                text=f'{player.player_string} — jump required (forced capture)'
            )
        else:
            self.player_string.configure(
                text=f'{player.player_string} — click a piece'
            )

    def select_piece(self, row, col, force=False):
        """Select a piece and highlight every square it can move to."""
        self.clear_selection()
        player = self.players[self.current_turn]
        pn = player.player_number

        valid = get_legal_moves_for_piece(
            self.board, [row, col], pn, self.multi_jump_piece
        )
        if not valid:
            if player_has_jumps(self.board, pn) and not force:
                self.player_string.configure(
                    text='That piece cannot jump — pick a piece that can capture'
                )
            else:
                self.player_string.configure(
                    text='No moves for that piece — pick another'
                )
            return

        self.selected_piece = [row, col]
        self.legal_destinations = {}

        oid = self.gui_board[col][row]
        self.c.itemconfig(oid, outline='gold', width=3)
        self.highlights.append(('piece_outline', oid))

        for m in valid:
            dest = destination_for_move(self.board, [row, col], m, pn)
            if dest is None:
                continue
            dr, dc = dest
            self.legal_destinations[(dr, dc)] = m

            x0, y0 = dc * CELL, dr * CELL
            hid = self.c.create_rectangle(
                x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3,
                fill='#7CFF6B', outline='#1B8A0A', width=2, stipple='gray50'
            )
            self.highlights.append(('rect', hid))

            pad = 16
            tid = self.c.create_oval(
                x0 + pad, y0 + pad, x0 + CELL - pad, y0 + CELL - pad,
                fill='#39FF14', outline='#0B5C00', width=1
            )
            self.highlights.append(('rect', tid))

        for c in range(8):
            for r in range(8):
                self.c.tag_raise(self.gui_board[c][r])

        if self.multi_jump_piece is not None:
            self.player_string.configure(
                text='MULTI-JUMP: click a highlighted square to continue'
            )
        elif player_has_jumps(self.board, pn):
            self.player_string.configure(
                text='Jump required — click a highlighted capture square'
            )
        else:
            self.player_string.configure(
                text='Click a highlighted square to move (click elsewhere to cancel)'
            )

    def clear_selection(self):
        """Remove selection outline and destination highlights."""
        if not self.use_gui or self.root is None:
            self.highlights = []
            self.selected_piece = None
            self.legal_destinations = {}
            return
        for kind, item in self.highlights:
            if kind == 'piece_outline':
                try:
                    self.c.itemconfig(item, outline='', width=2)
                except Exception:
                    pass
            else:
                try:
                    self.c.delete(item)
                except Exception:
                    pass
        self.highlights = []
        self.selected_piece = None
        self.legal_destinations = {}

    # ------------------------------------------------------------------
    # Headless / terminal turn loop
    # ------------------------------------------------------------------
    def make_move(self):
        """Play one full turn for the current player (including multi-jumps)."""
        if self.game_over:
            return

        current_player = self.players[self.current_turn]
        pn = current_player.player_number

        if not has_any_moves(self.board, pn, self.multi_jump_piece):
            self.multi_jump_piece = None
            self._declare_winner(
                self.players[int(not self.current_turn)],
                reason='opponent has no moves'
            )
            return

        while not self.game_over:
            move, piece = current_player.get_move(
                self.board, must_use_piece=self.multi_jump_piece
            )
            continues = self.finish_hop(move, piece)
            if not continues:
                break

    def game_tied(self):
        """True when neither side has a legal move (rare) or draw counter hit."""
        if self.plies_since_capture >= DRAW_PLIES_WITHOUT_CAPTURE:
            return True
        p1 = self.players[0].player_number
        p2 = self.players[1].player_number
        return (not has_any_moves(self.board, p1)) and (not has_any_moves(self.board, p2))

    def game_won(self, player_num):
        other = 2 if player_num == 1 else 1
        has_self = (player_num in self.board) or ((player_num + 2) in self.board)
        has_other = (other in self.board) or ((other + 2) in self.board)
        return has_self and not has_other


def make_agent(name, method, num, params):
    """Construct a player agent by method string."""
    if method == 'ab' or method == 'expmax' or method == 'mcts':
        return AIPlayer(num, name, method, params)
    if method == 'random':
        return RandomPlayer(num, name=name)
    if method == 'human':
        return HumanPlayer(num, name=name)
    if method in ('perc', 'rl'):
        # Linear checkpoints from train_selfplay / train_rl (load=path)
        return Perceptron(name, method, num, params)
    raise ValueError(f'Unknown player method: {method}')


def play_game(
    player1name, player2name, player1, player2, time, params1, params2,
    interactive, stats, verbose=False, force_headless=False, difficulty=None,
):
    """
    INPUTS:
    player1 - a string ['ab', 'random', 'human', 'mcts', 'expmax', 'perc']
    player2 - a string ['ab', 'random', 'human', 'mcts', 'expmax', 'perc']
    """
    g = Game(
        make_agent(player1name, player1, 1, params1),
        make_agent(player2name, player2, 2, params2),
        time,
        interactive,
        verbose=verbose,
        force_headless=force_headless,
        difficulty=difficulty,
    )

    # Stats keys: use unique side labels when both share the same agent name
    wkey = g.winner
    lkey = g.loser
    if g.is_draw:
        stats[player1name]['ties'] += 1
        stats[player2name]['ties'] += 1
    elif wkey and wkey in stats and lkey in stats:
        stats[wkey]['wins'] += 1
        stats[lkey]['losses'] += 1
    elif g.winner:
        # Both named e.g. "random" — attribute by which player number won
        if g.winner == g.players[0].name:
            stats[player1name]['wins'] += 1
            stats[player2name]['losses'] += 1
        else:
            stats[player2name]['wins'] += 1
            stats[player1name]['losses'] += 1
    else:
        stats[player1name]['ties'] += 1
        stats[player2name]['ties'] += 1


def main(
    player1, player2, time, n, params1, params2, verbose=False,
    no_gui=False, difficulty=None,
):
    # Difficulty can override player2 method/params (bot opponent preset)
    diff_name = None
    if difficulty:
        preset = difficulty_params(difficulty)
        diff_name = preset['name']
        # Apply preset to the non-human seat; default to player2
        if player1 == 'human':
            player2 = preset['method']
            params2 = preset['params']
        elif player2 == 'human':
            player1 = preset['method']
            params1 = preset['params']
        else:
            player2 = preset['method']
            params2 = preset['params']

    if no_gui and (player1 == 'human' or player2 == 'human'):
        raise SystemExit(
            'Error: --no-gui/--headless cannot be used with a human player '
            '(no board for input). Use bots only, or drop --no-gui.'
        )

    p1name = f'{player1}[{params1}]' if params1 else player1
    p2name = f'{player2}[{params2}]' if params2 else player2
    if diff_name:
        p2name = f'{p2name}#{diff_name}'

    # Unique stat keys when both agents have the same type name
    if p1name == p2name:
        p1name = p1name + '_p1'
        p2name = p2name + '_p2'

    pnames = [p1name, p2name]
    pstring = {p1name: player1, p2name: player2}
    params = {p1name: params1, p2name: params2}

    stats = {
        p1name: {'wins': 0, 'ties': 0, 'losses': 0},
        p2name: {'wins': 0, 'ties': 0, 'losses': 0},
    }

    # n==1 → GUI unless --no-gui/--headless. n>1 always headless batch.
    force_headless = bool(no_gui) or (n != 1)
    interactive = (n == 1) and not force_headless

    N = n if n >= 1 else 1

    if force_headless:
        mode = 'headless (no board/GUI)'
    else:
        mode = 'GUI spectator/play'
    print(f"Playing {N} games between {player1} and {player2} ({mode})")

    for i in range(N):
        play_game(
            pnames[0], pnames[1],
            pstring[pnames[0]], pstring[pnames[1]],
            time, params[pnames[0]], params[pnames[1]],
            interactive, stats, verbose=verbose,
            force_headless=force_headless,
            difficulty=diff_name,
        )
        pnames.reverse()

    print('Experiment results: ')
    print(stats)
    return stats


def build_parser():
    """Argparse factory (used by CLI and unit tests)."""
    player_types = ['ab', 'random', 'human', 'mcts', 'expmax', 'perc', 'rl']
    parser = argparse.ArgumentParser(
        description=(
            'Checkers (English/American rules). '
            'n=1 opens GUI unless --no-gui/--headless. '
            'Hold SPACE to fast-forward bot games.'
        )
    )
    parser.add_argument('player1', choices=player_types)
    parser.add_argument('player2', choices=player_types)
    parser.add_argument(
        '-p1', '--params1',
        help=(
            'Agent 1 params. mcts: iters=350,c=1.41,time_ms=500 | '
            'ab: depth=4,time_ms=400,max_depth=8 | '
            'perc/rl: load=weights.json (train_selfplay or train_rl checkpoint)'
        ),
        default=None,
    )
    parser.add_argument(
        '-p2', '--params2',
        help='Agent 2 params (same format as -p1)',
        default=None,
    )
    parser.add_argument(
        '-n', '--number',
        help='Games to play. n=1 opens GUI unless --no-gui. n>1 is headless.',
        type=int,
        default=1,
    )
    parser.add_argument(
        '-t', '--time',
        type=int,
        default=60,
        help='Legacy AI time limit seconds (int)',
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print every move (useful for headless debugging)',
    )
    parser.add_argument(
        '--no-gui', '--headless',
        dest='no_gui',
        action='store_true',
        help=(
            'Do not open the board/GUI even for n=1. '
            'Speeds up automated testing of bot games.'
        ),
    )
    parser.add_argument(
        '-d', '--difficulty',
        choices=sorted(DIFFICULTY_PRESETS.keys()),
        default=None,
        help='Bot difficulty preset applied to player2 (easy/medium/hard/expert)',
    )
    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()

    main(
        args.player1, args.player2, args.time, args.number,
        args.params1, args.params2, verbose=args.verbose,
        no_gui=args.no_gui, difficulty=args.difficulty,
    )
