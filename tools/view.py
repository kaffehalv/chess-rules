#!/usr/bin/env python3
"""Terminal viewer for a chess-rules .bin dataset.

Shows one record at a time on the terminal: the board, the legal move and its
kind, the illegal move and its reason, and the record index. Records are shown
in sequential order (default) or at random, starting from --start, and the
loop goes on until quit (or until --count is reached).

    python3 tools/view.py train.bin
    python3 tools/view.py train.bin --start 1000 --count 20
    python3 tools/view.py train.bin --random --seed 7 --count 10
    python3 tools/view.py train.bin --start 42 --count 1 --json

When stdin is not a terminal (piped, redirected, ...) the viewer does not read
any keys; in that case --count (or --json with --count) is required.

Interactive single keys (no Enter needed):
    n / Enter   next record          p   previous record
    r           random record         j   jump to record N (asks for the index)
    h           show the help        q   quit
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit import (  # noqa: E402  (same directory as this file)
    KINDS,
    REASONS,
    PROMO,
    RESIGN_CODE,
    NO_EP,
    load_records,
    build_board,
    decode,
)

try:
    import termios
    import tty
except ImportError:  # non-POSIX: the interactive loop falls back to line input
    termios = None
    tty = None

RESET_CODE = "\x1b[0m"

# Colour scheme: dark (colour-blind friendly) blues and reds, gold for shared
# squares, light/dark gray board. Dark blue vs dark red stays readable for
# deuteranopes; the gold is much brighter than either red or gold.
LIGHT_BG = (224, 224, 224)
LIGHT_FG = (30, 30, 30)
DARK_BG = (64, 64, 64)
DARK_FG = (240, 240, 240)
LEGAL_FROM_BG = (0, 78, 125)
LEGAL_TO_BG = (0, 105, 165)
ILLEGAL_FROM_BG = (128, 16, 16)
ILLEGAL_TO_BG = (170, 38, 38)
BOTH_BG = (196, 158, 30)
BOTH_FG = (30, 30, 30)

FILES = "abcdefgh"
PROMO_SYMBOL = {1: "n", 2: "b", 3: "r", 4: "q"}

# Arrow marks: the move goes from (↑) to (↓). A simultaneous arrow (↕) marks
# a square a piece is lifted from and another one lands on. Shared from-squares
# (both moves lift there) use a fork with two tips pointing up (⋁), shared
# to-squares (both moves land there) a fork with two tips pointing down (⋀).
MARK_CHAR = {
    "LF": "↑", "LT": "↓", "IF": "↑", "IT": "↓",
    "B": "↕", "IB": "↕", "BF": "⋁", "BT": "⋀",
}

HELP_TEXT = """\
    n / Enter   next record
    p           previous record
    r           random record
    j           jump to record N (asks for the index)
    h           this help
    q           quit
(single keys, no Enter needed; Enter is next)"""


def ansi(text, fg=None, bg=None, color=True):
    """Color a string with background/foreground (24-bit truecolor)."""
    if not color or (fg is None and bg is None):
        return text
    codes = []
    if bg is not None:
        codes.append(f"48;2;{bg[0]};{bg[1]};{bg[2]}")
    if fg is not None:
        codes.append(f"38;2;{fg[0]};{fg[1]};{fg[2]}")
    return f"\x1b[{';'.join(codes)}m{text}{RESET_CODE}"


def move_text(f, t, promo):
    """Coordinate notation of a move, e.g. e2e4 or e7e8q."""
    text = f"{chess.square_name(f)}{chess.square_name(t)}"
    if promo:
        text += PROMO_SYMBOL.get(promo, f"?{promo}")
    return text


def cell(letter, mark, is_light, color):
    """One 2-character cell of the board.

    letter: the piece letter (or "").  mark: None, LF, LT, IF, IT or B.
    """
    marker = MARK_CHAR[mark] if mark else " "
    body = (letter or " ") + marker
    if not color:
        return body
    if mark is None:
        bg, fg = (LIGHT_BG, LIGHT_FG) if is_light else (DARK_BG, DARK_FG)
    elif mark in ("B", "BF", "BT"):
        bg, fg = BOTH_BG, BOTH_FG
    elif mark == "IB":
        bg, fg = ILLEGAL_FROM_BG, DARK_FG
    elif mark[0] == "L":
        bg = LEGAL_FROM_BG if mark == "LF" else LEGAL_TO_BG
        fg = DARK_FG
    else:
        bg = ILLEGAL_FROM_BG if mark == "IF" else ILLEGAL_TO_BG
        fg = DARK_FG
    return ansi(body, fg=fg, bg=bg, color=color)


def render_board(board, marks, color, orient):
    """Render the board as a list of lines (strings)."""
    flip = orient == "stm" and not board.turn  # black to move: black at the bottom
    ranks = list(range(7, -1, -1))
    files = list(range(8))
    if flip:
        ranks = list(range(8))
        files = list(range(7, -1, -1))

    lines = []
    lines.append("  " + "".join(f"{FILES[f]} " for f in files))
    for rank in ranks:
        row = [f"{rank + 1} "]
        for f in files:
            sq = rank * 8 + f
            piece = board.piece_at(sq)
            letter = ""
            if piece is not None:
                letter = chess.piece_symbol(piece.piece_type).upper()
                if piece.color == chess.BLACK:
                    letter = letter.lower()
            is_light = (rank + f) % 2 == 1
            row.append(cell(letter, marks.get(sq), is_light, color))
        lines.append("".join(row))
    lines.append("  " + "".join(f"{FILES[f]} " for f in files))
    return lines


def legend(color):
    if color:
        parts = [
            (LEGAL_FROM_BG, "↑↓", "legal", DARK_FG),
            (ILLEGAL_FROM_BG, "↑↓", "illegal", DARK_FG),
            (BOTH_BG, "↕", "lifted & landed", BOTH_FG),
            (BOTH_BG, "⋁", "shared from", BOTH_FG),
            (BOTH_BG, "⋀", "shared to", BOTH_FG),
            (ILLEGAL_FROM_BG, "↕", "same square", DARK_FG),
        ]
        return "   ".join(
            ansi("  ", bg=bg, fg=fg, color=True) + f" {mark} {name}"
            for bg, mark, name, fg in parts
        )
    return "markers: ↑ from  ↓ to  ↕ lifted & landed  ⋁ shared from  ⋀ shared to  ↕ same square (red = illegal, gold = shared)"


def compute_marks(legal_squares, illegal_squares):
    """Square -> mark code for both moves.

    Shared squares use the simultaneous arrow only when a piece is lifted there
    and one lands there (legal.from == illegal.to or legal.to == illegal.from);
    otherwise they are shared from-squares (both lift: ⋁) or shared to-squares
    (both land: ⋀).
    """
    marks = {}
    legal_from, legal_to = (legal_squares + [None] * 2)[:2]
    illegal_from, illegal_to = (illegal_squares + [None] * 2)[:2]
    for sq in set(legal_squares) & set(illegal_squares):
        l_from = sq == legal_from
        l_to = sq == legal_to
        i_from = sq == illegal_from
        i_to = sq == illegal_to
        if (l_from and i_to) or (l_to and i_from):
            marks[sq] = "B"  # a piece is lifted there and one lands there
        elif l_to and i_to:
            marks[sq] = "BT"  # both moves land there
        elif l_from and i_from:
            marks[sq] = "BF"  # both moves lift there
    for sq in legal_squares:
        if sq not in marks:
            marks[sq] = "LF" if sq == legal_from else "LT"
    for sq in illegal_squares:
        if sq not in marks:
            if illegal_from == illegal_to:
                marks[sq] = "IB"
            elif sq == illegal_from:
                marks[sq] = "IF"
            else:
                marks[sq] = "IT"
    return marks


def legal_details(board, code):
    """Return (move_text, san, squares) for a legal move code."""
    if code == RESIGN_CODE:
        return "resign", "", []
    f, t, promo = decode(code)
    san = ""
    if promo in PROMO:
        try:
            san = board.san(chess.Move(f, t, PROMO[promo]))
        except ValueError:
            san = ""
    return move_text(f, t, promo), san, [f, t]


def illegal_details(code):
    """Return (move_text, squares) for an illegal move code."""
    if code == RESIGN_CODE:
        return "resign", []
    f, t, promo = decode(code)
    return move_text(f, t, promo), [f, t]


def castling_rooks(rec):
    bits = int(rec["bb"][8])
    return [chess.square_name(i) for i in range(64) if bits & (1 << i)]


def ep_text(rec):
    ep = int(rec["ep"])
    return "none" if ep == NO_EP else f"file {FILES[ep]}"


def move_line(tag, text, san, label, value, note=""):
    """One aligned line: 'legal   e2e4 (e4)        kind: pawn_double'."""
    san_part = f"({san})" if san else ""
    line = f"{tag:<8}{text:<16}{san_part:<14}{label:>7}: {value}"
    if note:
        line += f" ({note})"
    return line


def record_view(rec, index, total, color, orient, show_moves):
    """Build the view of one record: (lines, json_dict)."""
    board = build_board(rec)
    legal_code = int(rec["legal"])
    illegal_code = int(rec["illegal"])
    kind = KINDS[int(rec["kind"])]
    reason = REASONS[int(rec["reason"])]

    legal_text, legal_san, legal_squares = legal_details(board, legal_code)
    illegal_text, illegal_squares = illegal_details(illegal_code)

    # if the legal move is a castling move the kind name says which castle
    castling_note = ""
    if kind in ("castle_king", "castle_queen"):
        castling_note = "castle " + ("king side" if kind == "castle_king" else "queen side")

    lines = []
    lines.append(f"--- record {index} of {total} ---")
    lines.append(f"fen: {board.fen()}")
    lines.extend(render_board(board, compute_marks(legal_squares, illegal_squares), color, orient))
    lines.append(legend(color))
    lines.append("")

    note = castling_note
    if kind == "resign":
        note = "no legal move in this position"
    lines.append(move_line("legal", legal_text, legal_san, "kind", kind, note))
    lines.append(move_line("illegal", illegal_text, "", "reason", reason))
    lines.append("")

    turn = "white" if board.turn else "black"
    rooks = castling_rooks(rec)
    rooks_text = " ".join(rooks) if rooks else "(none)"
    lines.append(f"turn: {turn}  ·  castling rooks: {rooks_text}  ·  en passant: {ep_text(rec)}")
    legal_moves = list(board.legal_moves)
    lines.append(f"legal moves in this position: {len(legal_moves)}")
    if show_moves:
        for i in range(0, len(legal_moves), 4):
            lines.append("      " + "  ".join(board.san(m) for m in legal_moves[i:i + 4]))

    lines.append(
        f"raw: legal=0x{legal_code:04x} illegal=0x{illegal_code:04x}"
        f" kind={int(rec['kind'])} reason={int(rec['reason'])}"
    )

    data = {
        "index": index,
        "total": total,
        "fen": board.fen(),
        "legal": {
            "code": legal_code,
            "kind": kind,
            "move": legal_text,
            "san": legal_san,
            "squares": [chess.square_name(s) for s in legal_squares],
        },
        "illegal": {
            "code": illegal_code,
            "reason": reason,
            "move": illegal_text,
            "squares": [chess.square_name(s) for s in illegal_squares],
        },
        "white_to_move": bool(board.turn),
        "castling_rooks": rooks,
        "ep_file": None if int(rec["ep"]) == NO_EP else FILES[int(rec["ep"])],
        "legal_move_count": len(legal_moves),
        "legal_moves": [board.san(m) for m in legal_moves] if show_moves else None,
    }
    if not show_moves:
        del data["legal_moves"]
    return lines, data


def next_index(mode, current, rng, total):
    if mode == "random":
        return rng.randrange(total)
    return current + 1


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Terminal viewer for a chess-rules .bin dataset."
    )
    parser.add_argument("file", help="dataset file (e.g. train.bin)")
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="index of the first record to show",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="max number of records to show (required when stdin is not a terminal)",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="show records in random order instead of sequential order",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for random order (default 0)")
    parser.add_argument(
        "--orient",
        choices=["standard", "stm"],
        default="standard",
        help="board orientation: standard = white at the bottom; "
        "stm = side to move at the bottom (default standard)",
    )
    parser.add_argument(
        "--moves",
        action="store_true",
        help="list every legal move of the position (SAN) after the view",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object per record instead of the formatted view",
    )
    parser.add_argument(
        "--no-color", action="store_true", help="disable colors even on a terminal"
    )
    return parser.parse_args(argv)


class RawKeys:
    """Single-key input in raw mode; falls back to line input.

    In raw mode each key is handled immediately (no Enter needed); ctrl-C and
    ctrl-D are treated as quit. The raw session covers the whole loop; after
    it the terminal settings are restored. POSIX only; elsewhere the line-based
    loop is used.
    """

    def __init__(self, fd):
        import os

        self._os = os
        self.fd = fd
        self.old = None
        self.enabled = termios is not None and tty is not None

    def __enter__(self):
        if self.enabled:
            self.old = termios.tcgetattr(self.fd)
            tty.setraw(self.fd)
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def _read_byte(self):
        try:
            return self._os.read(self.fd, 1)
        except OSError:
            return b""

    def read_key(self):
        """One character (raw mode) or one line (fallback)."""
        if not self.enabled:
            return sys.stdin.readline().strip()
        data = self._read_byte()
        if data == b"":
            raise EOFError
        return data.decode(errors="replace")

    def read_line(self):
        """Read a line (jump index), echoing characters one by one."""
        if not self.enabled:
            return sys.stdin.readline().strip()
        chars = []
        while True:
            data = self._read_byte()
            if data == b"":
                raise EOFError
            ch = data.decode(errors="replace")
            if ch in ("\r", "\n"):
                break
            if ch in ("\x03", "\x04"):  # ctrl-C / ctrl-D
                raise EOFError
            if ch in ("\x7f", "\b"):  # backspace
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            chars.append(ch)
            sys.stdout.write(ch)
            sys.stdout.flush()
        print()
        return "".join(chars).strip()


class CRLFStdout:
    """Wrap sys.stdout, emitting CRLF line endings.

    tty.setraw() turns off output post-processing (ONLCR), so a bare '\n' no
    longer returns the cursor to the left margin -- every line would drift
    right by the length of the previous line. This wrapper makes all output
    work in raw mode.
    """

    def __init__(self, out):
        self.out = out

    def write(self, s):
        self.out.write(s.replace("\n", "\r\n"))

    def flush(self):
        self.out.flush()

    def fileno(self):
        return self.out.fileno()

    def isatty(self):
        return self.out.isatty()


def interactive_session(args, data, current, total, mode, rng, color, shown):
    """Loop over records: keys are handled immediately. Returns exit code."""
    fd = sys.stdin.fileno()
    raw_mode = termios is not None and tty is not None
    prompt = "[n]ext [p]rev [r]andom [j]ump [h]elp [q]uit › "
    real_out = sys.stdout
    if raw_mode:
        # raw mode disables output post-processing: emit CRLF line endings
        sys.stdout = CRLFStdout(real_out)
    try:
        with RawKeys(fd) as keys:
            while True:
                if mode == "sequential" and current >= total:
                    print("end of file")
                    return 0
                lines, record = record_view(
                    data[current], current, total, color, args.orient, args.moves
                )
                print("\n".join(lines))
                shown += 1
                if args.count is not None and shown >= args.count:
                    print(f"(--count {args.count} reached, {shown} record(s) shown)")
                    return 0

                # inner loop: h/unknown keys stay on the prompt, everything else
                # breaks to the next record
                while True:
                    sys.stdout.write(prompt)
                    sys.stdout.flush()
                    try:
                        ch = keys.read_key()
                    except (EOFError, OSError):
                        return 0
                    if raw_mode:
                        if ch in ("\r", "\n", "n"):
                            current = next_index(mode, current, rng, total)
                            break
                        elif ch == "p":
                            current = max(0, current - 1)
                            break
                        elif ch == "r":
                            current = rng.randrange(total)
                            break
                        elif ch == "j":
                            try:
                                text = keys.read_line()
                            except (EOFError, OSError):
                                return 0
                            try:
                                target = int(text)
                            except ValueError:
                                print("jump: use an index (e.g. 1000)")
                                continue
                            if not 0 <= target < total:
                                print(f"record {target} out of range (file has {total} records)")
                                continue
                            current = target
                            break
                        elif ch == "h":
                            print(HELP_TEXT)
                            continue
                        elif ch in ("q", "\x03", "\x04"):
                            return 0
                        else:
                            print(f"unknown key '{ch}' (h for help)")
                            continue
                    else:
                        cmd = ch.strip().lower()
                        head, _, rest = cmd.partition(" ")
                        if not cmd or head.startswith("n"):
                            current = next_index(mode, current, rng, total)
                            break
                        elif head.startswith("p"):
                            current = max(0, current - 1)
                            break
                        elif head.startswith("r"):
                            current = rng.randrange(total)
                            break
                        elif head == "j":
                            try:
                                target = int(rest)
                            except ValueError:
                                print("jump: use 'j N', e.g. 'j 1000'")
                                continue
                            if not 0 <= target < total:
                                print(f"record {target} out of range (file has {total} records)")
                                continue
                            current = target
                            break
                        elif head.startswith("h"):
                            print(HELP_TEXT)
                            continue
                        elif head.startswith("q"):
                            return 0
                        else:
                            print("unknown command (h for help)")
                            continue
    finally:
        # leave the terminal with the cursor on a clean line
        if sys.stdout is not real_out:
            sys.stdout = real_out
        print()


def main(argv=None):
    args = parse_args(argv)
    data = load_records(args.file)
    total = len(data)
    mode = "random" if args.random else "sequential"
    rng = random.Random(args.seed)

    if args.start is not None and not 0 <= args.start < total:
        raise SystemExit(f"--start {args.start} out of range (file has {total} records)")

    color = sys.stdout.isatty() and not args.no_color

    if args.start is not None:
        current = args.start
    elif mode == "random":
        current = rng.randrange(total)
    else:
        current = 0

    interactive = sys.stdin.isatty() and not args.json
    if not interactive and args.count is None:
        raise SystemExit(
            "stdin is not a terminal: --count is required\n"
            "(e.g. python3 tools/view.py train.bin --count 10)\n"
            "interactive mode needs a terminal, or use --json with --count"
        )

    if interactive:
        return interactive_session(args, data, current, total, mode, rng, color, 0)

    # non-interactive: print the records, then stop
    shown = 0
    while shown < args.count:
        if mode == "sequential" and current >= total:
            print("end of file")
            return 0
        if not 0 <= current < total:
            print("out of range")
            return 1
        lines, record = record_view(
            data[current], current, total, color, args.orient, args.moves
        )
        if args.json:
            print(json.dumps(record))
        else:
            print("\n".join(lines))
        shown += 1
        current = next_index(mode, current, rng, total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
