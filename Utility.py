# Shared board-update helpers for the Checkers engine.

MOVE_DELTAS = {
    'se': (1, 1),
    'sw': (1, -1),
    'ne': (-1, 1),
    'nw': (-1, -1),
}


class Utility:
    def __init__(self, interactive, graphics, tkinter, gui_board, colors):
        self.interactive = interactive
        self.graphics = graphics
        self.c = tkinter
        self.gui_board = gui_board
        self.colors = colors
        # (row, col) -> canvas text id for king crown marker
        self.king_marks = {}

    def _clear_king_mark(self, row, col):
        key = (int(row), int(col))
        mid = self.king_marks.pop(key, None)
        if mid is not None and self.c is not None:
            try:
                self.c.delete(mid)
            except Exception:
                pass

    def _set_piece_visual(self, row, col, player_num, is_king=False):
        """Update the oval fill/outline for a board cell; kings get a crown mark."""
        if not self.graphics or self.c is None:
            return
        oval = self.gui_board[col][row]
        self._clear_king_mark(row, col)
        if player_num == 0:
            self.c.itemconfig(oval, fill='', outline='', width=2)
            return
        if is_king:
            fill = self.colors[player_num + 1]  # purple / orange
            outline = '#FFD700'  # gold rim for kings
            width = 3
        else:
            fill = self.colors[player_num - 1]  # blue / red
            outline = '#111111'
            width = 2
        self.c.itemconfig(oval, fill=fill, outline=outline, width=width)
        if is_king:
            # Distinct king marker: crown letter centered on the piece
            cell = 50  # matches Checkers.CELL
            cx = col * cell + cell // 2
            cy = row * cell + cell // 2
            tid = self.c.create_text(
                cx, cy, text='K', fill='#FFD700',
                font=('Segoe UI', 11, 'bold'),
            )
            self.king_marks[(int(row), int(col))] = tid
            self.c.tag_raise(tid)

    def execute_move(self, board, move, piece, current_player):
        """Apply a named direction move for current_player.

        Returns a result dict:
          ok, was_capture, promoted, new_pos, from_pos
        """
        result = {
            'ok': False,
            'was_capture': False,
            'promoted': False,
            'new_pos': None,
            'from_pos': None,
        }
        if move is None or piece is None:
            return result
        if move not in MOVE_DELTAS:
            return result

        dr, dc = MOVE_DELTAS[move]
        r, c = int(piece[0]), int(piece[1])
        result['from_pos'] = [r, c]
        other_player = 2 if current_player == 1 else 1
        enemies = {other_player, other_player + 2}

        if not (0 <= r < 8 and 0 <= c < 8):
            return result
        start_val = int(board[r][c])
        was_king = start_val == current_player + 2
        if start_val not in (current_player, current_player + 2):
            return result

        mid_r, mid_c = r + dr, c + dc
        end_r, end_c = r + 2 * dr, c + 2 * dc

        # Jump: adjacent enemy (man or king) and empty landing square
        if (
            0 <= mid_r < 8 and 0 <= mid_c < 8
            and int(board[mid_r][mid_c]) in enemies
            and 0 <= end_r < 8 and 0 <= end_c < 8
            and int(board[end_r][end_c]) == 0
        ):
            self.update_board(board, [2 * dr, 2 * dc], [r, c], current_player)
            self.update_board(board, [0, 0], [mid_r, mid_c], other_player)
            dest_r, dest_c = end_r, end_c
            result['ok'] = True
            result['was_capture'] = True
            result['new_pos'] = [dest_r, dest_c]
            result['promoted'] = (not was_king) and (
                (current_player == 1 and dest_r == 0)
                or (current_player == 2 and dest_r == 7)
            )
            return result

        # Step onto empty adjacent square
        if 0 <= mid_r < 8 and 0 <= mid_c < 8 and int(board[mid_r][mid_c]) == 0:
            self.update_board(board, [dr, dc], [r, c], current_player)
            dest_r, dest_c = mid_r, mid_c
            result['ok'] = True
            result['was_capture'] = False
            result['new_pos'] = [dest_r, dest_c]
            result['promoted'] = (not was_king) and (
                (current_player == 1 and dest_r == 0)
                or (current_player == 2 and dest_r == 7)
            )
            return result

        return result

    def update_board(self, board, move, piece, player_num):
        if move is not None:
            # Remove piece (captured or vacated intermediate)
            if move == [0, 0]:
                board[piece[0]][piece[1]] = 0
                if self.interactive:
                    if self.graphics:
                        self._set_piece_visual(piece[0], piece[1], 0)
                    else:
                        self.print_board(board)
            # Move current piece
            else:
                dest_r = piece[0] + move[0]
                dest_c = piece[1] + move[1]
                was_king = board[piece[0]][piece[1]] == player_num + 2

                if was_king:
                    board[dest_r][dest_c] = player_num + 2
                    if self.interactive:
                        if self.graphics:
                            self._set_piece_visual(dest_r, dest_c, player_num, is_king=True)
                        else:
                            self.print_board(board)
                else:
                    board[dest_r][dest_c] = player_num
                    if self.interactive:
                        if self.graphics:
                            self._set_piece_visual(dest_r, dest_c, player_num, is_king=False)
                        else:
                            self.print_board(board)
                board[piece[0]][piece[1]] = 0

                # King promotion (English/American: man reaching last rank)
                if dest_r == 0 and player_num == 1 and not was_king:
                    board[dest_r][dest_c] = 3
                    if self.graphics:
                        self._set_piece_visual(dest_r, dest_c, player_num, is_king=True)
                    elif self.interactive:
                        self.print_board(board)
                if dest_r == 7 and player_num == 2 and not was_king:
                    board[dest_r][dest_c] = 4
                    if self.graphics:
                        self._set_piece_visual(dest_r, dest_c, player_num, is_king=True)
                    elif self.interactive:
                        self.print_board(board)

                if self.interactive:
                    if self.graphics:
                        self._set_piece_visual(piece[0], piece[1], 0)
                    else:
                        self.print_board(board)
        else:
            # Placement / setup (player_num 0 clears a cell)
            board[piece[0]][piece[1]] = player_num
            if self.interactive:
                if self.graphics:
                    if player_num == 0:
                        self._set_piece_visual(piece[0], piece[1], 0)
                    else:
                        is_king = player_num in (3, 4)
                        base = player_num - 2 if is_king else player_num
                        self._set_piece_visual(piece[0], piece[1], base, is_king=is_king)
                else:
                    self.print_board(board)

    def print_board(self, board):
        for r in range(0, board.shape[0]):
            for c in range(0, board.shape[1]):
                if board[r, c] == 0:
                    print(' . ', end="")
                elif board[r, c] == 1:
                    print(' x ', end="")
                elif board[r, c] == 2:
                    print(' o ', end="")
                elif board[r, c] == 3:
                    print(' X ', end="")
                elif board[r, c] == 4:
                    print(' O ', end="")
            print(' ')
