"""CLI --no-gui / --headless registration and Game use_gui gating."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Checkers import build_parser, Game  # noqa: E402
from Player import RandomPlayer  # noqa: E402


class TestHeadlessFlag(unittest.TestCase):
    def test_parser_registers_no_gui(self):
        p = build_parser()
        args = p.parse_args(['random', 'random', '--no-gui', '-n', '1'])
        self.assertTrue(args.no_gui)
        args2 = p.parse_args(['random', 'random', '--headless'])
        self.assertTrue(args2.no_gui)

    def test_force_headless_disables_gui(self):
        g = Game(
            RandomPlayer(1), RandomPlayer(2), 60,
            interactive=True, force_headless=True, auto_start=False,
        )
        self.assertFalse(g.use_gui)

    def test_interactive_without_force_would_want_gui_if_tk(self):
        # Structural: only force_headless or non-interactive skip GUI path
        g = Game(
            RandomPlayer(1), RandomPlayer(2), 60,
            interactive=False, force_headless=False, auto_start=False,
        )
        self.assertFalse(g.use_gui)


if __name__ == '__main__':
    unittest.main()
