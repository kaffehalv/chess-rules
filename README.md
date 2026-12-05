# chess-rules

Chess rules dataset generator in C++

Generates a bucket-balanced dataset of (board, legal move, illegal move) for training a neural network on the rules of
chess, for standard chess and Chess960. Header-only library in `include/chess-rules`, command line tool in `src`,
[Catch2](https://github.com/catchorg/Catch2) tests in `tests`, and an independent python-chess audit in `tools`.

## Dependencies

```shell
sudo pacman -S cmake git
```

## Get the sources

[chess-library](https://github.com/Disservin/chess-library) is a git submodule in `external/chess-library`:

```shell
git submodule update --init external/chess-library
```

Configuring without it also works: CMake runs the `git submodule update` itself when `chess.hpp` is missing.

## Build and test

```shell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CMake downloads Catch2 v3.5.4 unless it is installed. Use another copy of chess-library with
`-DCR_CHESS_LIBRARY_DIR=/path/to/dir/containing/chess.hpp` (note: the directory that contains `chess.hpp`, for
example `/path/to/chess-library/include`), skip the tests with `-DCR_BUILD_TESTS=OFF`, and build with ASan and
UBSan using `-DCR_SANITIZE=ON`.

## Generate

```shell
build/chess-rules --dir data --split train --samples-per-kind 100000
build/chess-rules --dir data --split eval  --samples-per-kind 10000
build/chess-rules --dir data --split test  --samples-per-kind 10000
```

The work is split into a fixed number of partitions (at most 64) that the threads take in turn, so the output depends
on the seed and not on `--threads`: the same command gives the same file on any machine. No record occurs twice: a
record that an earlier partition already made is replaced by a new one.

A position belongs to exactly one split. The split is decided by the position as the network sees it, from the side to
move, so a position and its colour-mirrored twin (the same tensors) are always in the same split.

## Weights and hard positions

By default every legal kind gets `--samples-per-kind` examples and every illegal reason gets the same share of the
total. Both can be changed, for example to build an evaluation set that is harder than the balanced one.

```shell
build/chess-rules --dir data --split eval --samples-per-kind 100000 \
    --reason-weight ks_pinned=4,ks_unresolved_check=3 --kind-weight pawn_enpassant=2
build/chess-rules --dir data --split eval --samples-per-kind 100000 --weights weights-hard.txt
```

- **`--kind-weight NAME=W`:** the size of a legal kind relative to `--samples-per-kind`. Weight 2 gives twice the
  examples, 0.5 half, 0 removes the kind. The sizes are exact, also with several threads.
- **`--reason-weight NAME=W`:** the size of an illegal reason relative to the others: weight 3 gives three times the
  examples of a reason of weight 1. Reasons are filled as far as the sources can supply them, and the others make up
  the difference. A reason that ends up more than 10% short is reported on stderr.
- **`--weights FILE`:** the same from a file, one `kind NAME WEIGHT` or `reason NAME WEIGHT` per line, `#` starts a
  comment. The names are the ones in the record layout below.

Besides random play and random boards, the generator builds positions that random play rarely reaches and in which a
model that only knows the common cases goes wrong. They are always part of the data, and the scheduler uses them for
the buckets they can fill: double checks (capturing or blocking one checker does not help), two pieces pinned along
different lines, en passant where the double push gives check or the capturing pawn is pinned, and Chess960 castling in
which a rook or queen on the back rank pins the castling rook -- the castle is illegal because, once the rook has
moved, the king stands in check on its destination (`ks_castling`).

The `.json` next to the data records the weights, the counts that were asked for (`kinds_asked`, `reasons_asked`) next
to the counts that were made (`kinds`, `reasons`), and the examples per source.

A dataset with other weights is not comparable to a balanced one by its overall accuracy: report the accuracy per
bucket.

## Audit

```shell
pip install -r tools/requirements.txt
python3 tools/audit.py data/train.bin --sample 100000 --leak data/eval.bin data/test.bin
```

## Viewer

The viewer prints the board of one record at a time, with the legal move and its
kind, the illegal move and its reason, and the record index. It loops between
records: sequential order or random (`--random`), starting from `--start`.

```shell
python3 tools/view.py data/train.bin            # interactive: single keys, no Enter needed
python3 tools/view.py data/train.bin --random --seed 7 --count 10
python3 tools/view.py data/train.bin --start 1000 --count 20
python3 tools/view.py data/train.bin --start 42 --count 1 --json
```

In a terminal the viewer reads keys immediately (no Enter): `n`/Enter next,
`p` previous, `r` random, `j` jump to a record (then type the index and Enter),
`h` help, `q` quit. A square is marked `↑`/`↓` for the legal (blue) or illegal
(red) move. Gold `↕` marks a square a piece is lifted from and another one lands
on; gold `⋁` marks a square both moves lift from (shared from); gold `⋀` marks a
square both moves land on (shared to). An illegal move with the same from and to
square uses `↕` in red (`same_square`). When stdin is not a
terminal, `--count` is required and the records are printed back to back (or one
JSON line per record with `--json`). `--moves` lists every legal move of the
position, `--orient stm` puts the side to move at the bottom, and `--no-color`
disables colors.

## Python loader

`py/chess_rules.py` reads the dataset files and turns them into PyTorch tensors: worker processes only copy batches
of raw 80 byte records out of a memory map, and `unpack` makes the tensors on whatever device they are on, normally the
GPU. It is independent of any model. To use it from another project, add this repository as a git submodule and install
it, or put `py/` on the `PYTHONPATH`:

```shell
pip install -e path/to/chess_rules          # installs the module chess_rules (needs numpy and torch)
```

This installs the `chess_rules` module from `py/`; it works from an editable install or with `py/` on the
`PYTHONPATH`.

To run its tests:

```shell
pip install -r py/requirements.txt
cd py && python3 -m pytest -q
```

The tests with real data use `build/chess-rules` (or `$CR_BIN`) and are skipped if there is no binary.

### Loading

```python
import torch
import chess_rules as cr

loader = cr.make_loader("train.bin", batch_size=8192, num_workers=4)   # uint8 [B, 80] per batch
for epoch in range(epochs):                                            # one iteration = one epoch
    for raw in loader:
        batch = cr.unpack(raw.to(device, non_blocking=True), resign_prob=0.1)
        boards = torch.cat((batch.board, batch.board))                 # [2B, 15, 8, 8]
        moves = torch.cat((batch.legal, batch.illegal))                # [2B, 134]
        # targets: 1 for the first B rows (legal), 0 for the last B rows (illegal)
```

- **Shuffling:** chess-rules writes shuffled files. Each epoch the file is rotated by a random offset and the batches
  are visited in a random order, so the batches change every epoch without any random access to the file. The
  rotation and the order are a pure function of `(seed, epoch)`: runs are reproducible, persistent workers follow
  the epochs, and `start_epoch=` resumes a run. With `drop_last=True` (the default) the last partial batch is
  dropped: the skipped tail is different every epoch, so no record is skipped permanently. With `drop_last=False`
  every record is seen exactly once per epoch, with a smaller last batch.
- **Distributed:** `rank=` and `world_size=` give every process its own share of every epoch, and every process the
  same number of batches, so that no process waits for the others in a collective. With `drop_last=True` the
  batches that do not divide evenly are left out of that epoch; with `drop_last=False` a few batches are visited
  twice instead.
- **Evaluation:** `shuffle=False, drop_last=False` visits every record once, in file order, with a smaller last batch.
  By default the last partial batch is dropped.

### The planes layout

The tensors are 8x8 planes seen from the side to move: when black is to move the board is mirrored vertically and the
colours are swapped, so the side to move is never an input and "us" always plays up the board. This is a symmetry of
the rules, also for Chess960 and castling; `test_chess_rules.py` checks it against python-chess (`Board.mirror()`)
for every record of a generated dataset.

| field                             | shape           | content                                                                                                                                               |
| --------------------------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `board`                           | `[B, 15, 8, 8]` | our P N B R Q K (0-5), their P N B R Q K (6-11), our and their castling rooks (12, 13), the en passant target square on rank 5 (14, all zero if none) |
| `legal`, `illegal`                | `[B, 134]`      | from-square plane (64), to-square plane (64), promotion N B R Q none (5), resign flag (1), flipped like the board                                     |
| `legal_code`, `illegal_code`      | `[B]`           | the move codes in the record, not flipped                                                                                                             |
| `legal_kind`, `illegal_reason`    | `[B]`           | bucket ids, names in `cr.KINDS` and `cr.REASONS`                                                                                                      |
| `augmented`, `legal_from_illegal` | `[B]`           | see the augmentation                                                                                                                                  |
| `black_to_move`                   | `[B]`           | the position was mirrored                                                                                                                             |

The targets never change: `legal` is always a legal move (target 1) and `illegal` always an illegal one (target 0).
`cr.split_move(move)` cuts a move vector into planes `[N, 2, 8, 8]` and scalars `[N, 6]`. Resign has no squares: a
natural resign (no legal move in the position) has both square planes zero, its promotion is "none" and its resign
flag is set.

**Resign augmentation:** `resign_prob` is the share of records that is augmented. In each of them the legal slot
becomes a resign, either `legal move & resign` (probability `1 - illegal_prob`) or `illegal move & resign`
(probability `illegal_prob`, default 0.5), where `& resign` sets the resign flag and keeps the squares and the
promotion. The illegal slot and the targets never change, so the network learns that the rest of a resign move does
not matter; with `illegal_move & resign` the two moves of a row differ only in the flag. A legal move that already is
a resign is not changed by the first kind. `augmented` and `legal_from_illegal` mark the rows. Leave `augmented` rows
out of the accuracy per legal kind; the illegal side is never changed, so the accuracy per illegal reason can use every
row.

## Record layout (80 bytes, little endian)

    np.dtype([("bb", "<u8", 9), ("legal", "<u2"), ("illegal", "<u2"),
              ("ep", "u1"), ("wtm", "u1"), ("kind", "u1"), ("reason", "u1")])

    bb[0..8]  white, black, pawns, knights, bishops, rooks, queens, kings, castling rooks   (bit i = square i, a1 = 0)
    move      to | from << 6 | promo << 12      promo: 0 none, 1 N, 2 B, 3 R, 4 Q
              castling = king takes own rook (Chess960 style); resign = 65 (b1b1)
    ep        file of the last double pawn push (255 = last move was not one)
    kind      0 pawn_single 1 pawn_double 2 pawn_attack 3 pawn_enpassant 4 pawn_promotion 5 knight 6 bishop
              7 rook 8 queen 9 king 10 castle_king 11 castle_queen 12 resign
    reason    0 same_square 1 empty_from 2 opponent_piece 3 own_capture 4 geometry 5 blocked 6 pawn_blocked
              7 pawn_rule 8 promotion_rule 9 castling_rule 10 ks_king_step 11 ks_pinned 12 ks_unresolved_check
              13 ks_castling 14 ks_ep

## Disclaimer

This is a complete rewrite, by Claude, of my previous code hosted at [Codeberg](https://codeberg.org/).
The old version was based on random play and checking which types of moves were present.
But e.g. en passant discovered checks do not arise very often. It was therefore not very efficient.
So after discussing with Claude I let it rewrite it.
Due to Codebergs strict no-LLM policy I migrated the data generation code to this repo.
