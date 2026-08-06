# chess-ml

A neural network that plays bullet chess (1+1), trained by supervised learning
on human games, playing over the Lichess Bot API.

The goal is to play it myself at bullet time controls.

## How it works

Three pieces, matching the original plan:

1. **The net** — a small policy + value residual CNN (`src/chessml/model.py`).
   Given a position it predicts a distribution over moves and the eventual
   result. No search, at least to start with.
2. **The simulator** — [python-chess](https://python-chess.readthedocs.io/)
   provides move generation, legality and game-over detection, so
   `src/chessml/engine.py` is just the layer that turns net output into a legal
   move under a clock. Writing a fresh chess engine would be a lot of work to
   arrive at a slower python-chess.
3. **Getting on the board** — the Lichess Bot API
   (`src/chessml/bot/lichess.py`), not computer vision.

### Why Lichess and not chess.com vision

The original plan was a vision module that reads the chess.com board. Lichess
has an [official Bot API](https://lichess.org/api#tag/Bot) that streams game
state and accepts UCI moves, which is better on every axis: no OCR errors, no
DOM scraping, no clock burned on screenshots, and it is explicitly sanctioned.
chess.com's Fair Play policy treats engine assistance as cheating regardless of
whose bot it is, and enforcement is by move-matching, so a vision layer would
not change the outcome. You challenge the bot from any device and play it
normally.

## Design notes

**Board encoding** (`src/chessml/encoding.py`) — positions are always presented
from the mover's point of view; when Black is to move the board is mirrored and
colours swapped, so the net only ever sees "White to move". 17 binary planes
(12 piece + 4 castling + 1 en passant) plus a halfmove-clock plane = 18
channels.

**Move encoding** — the AlphaZero 73 × 64 = 4672 scheme. The index is
`plane * 64 + from_square`, plane-major on purpose: that is exactly the layout
of a flattened `(73, 8, 8)` conv output, so the policy head emits logits from a
1×1 conv with no dense layer. Using the other ordering would have forced a
`Linear(4672, 4672)` — 22M parameters for nothing.

One sharp edge: the move index alone cannot tell a pawn promotion from a queen
move, since both can run 7th → 8th rank. `index_to_move` takes an optional
board to disambiguate. The engine never hits this because it scores only the
legal move list and keeps the original move objects.

**Illegal moves** are masked out before the softmax, not merely down-weighted,
so even an untrained net cannot emit an illegal move.

## Measured on this machine

Inference latency, Core Ultra 7 155H, CPU only (`python tools/bench.py`):

| model  |     params | ms/move | moves/s |
| ------ | ---------: | ------: | ------: |
| 4×64   |    414,490 |     4.4 |     228 |
| 6×128  |  2,017,498 |     9.1 |     109 |
| 10×128 |  3,199,194 |    13.6 |      73 |
| 10×256 | 12,525,658 |    26.2 |      38 |

A 1+1 game gives roughly 600ms per move, so all of these fit comfortably. Model
size is not the bottleneck for play — it is the bottleneck for *training*.

## Training

There is no NVIDIA GPU on this machine (Intel Arc integrated), so the intended
workflow is train on a rented GPU, infer locally on CPU. `train.py` picks
cuda / xpu / cpu at runtime, so the same command works in both places.

Ingest streams straight from the URL and stops as soon as it has enough, so you
download a slice rather than the whole archive. Do not `curl` these first: the
recent months are ~31 GB.

```bash
DB=https://database.lichess.org/standard

# Smoke test the pipeline end to end (~1 MB of transfer, a couple of minutes)
python -m chessml.data.ingest $DB/lichess_db_standard_rated_2013-01.pgn.zst \
    data/smoke --min-elo 1500 --max-positions 50000 --all-time-controls
python -m chessml.train data/smoke --epochs 1 --batch-size 256 --blocks 4 --channels 64

# The real run
python -m chessml.data.ingest $DB/lichess_db_standard_rated_2024-01.pgn.zst \
    data/shards --min-elo 2000 --max-positions 20000000
python -m chessml.train data/shards --epochs 2 --batch-size 512

python tools/play.py checkpoints/latest.pt
```

Archive sizes, so you can pick a month to match your patience: 2013-01 is 17 MB,
2016-01 is 831 MB, 2024-01 is 31 GB. Older months have fewer bullet games and
lower ratings, so they are for testing the plumbing, not for training something
you want to play.

Positions are bit-packed to 141 bytes, but the shards compress to about
**11.6 bytes per position** in practice — the planes are mostly empty, so they
deflate hard. 20M positions is roughly 230 MB on disk, not the 2.8 GB the raw
size suggests.

Rating filters bite harder than you would expect. Requiring *both* players
≥2400 in bullet keeps about **1.3% of games**, so reaching 5M positions means
streaming ~1.5 GB of archive. Requiring only *one* player ≥2400 keeps more
games but fewer usable positions per game (you would only learn from the strong
side), which works out worse per byte: 391 MB vs 293 MB per million positions.

### Why not train locally

Measured on this CPU: **~180 positions/second**. A 20M-position epoch would take
roughly 31 hours. A rented T4 does this in well under an hour. Inference is the
opposite story — 9 ms/move locally is fine, which is why the split is train
remote, play local.

## Playing on Lichess

Needs a token with the `bot:play` scope from
<https://lichess.org/account/oauth/token/create>, on an account that has
**never played a game** — the bot upgrade is irreversible and Lichess refuses it
on accounts with game history. Create a fresh account for this.

```bash
export LICHESS_TOKEN=...
python -m chessml.bot.lichess whoami
python -m chessml.bot.lichess upgrade                      # one-time, irreversible
python -m chessml.bot.lichess play checkpoints/latest.pt --only-from your_username
```

Then challenge the bot account from your normal account.

## Playing from any board on screen

`chessml.bot.screen` drives a board purely by reading pixels and clicking --
for boards that don't have an API: a local GUI, or a site other than
Lichess. Prefer `bot.lichess` above whenever the API is available; this
exists for boards that don't have one.

How it works, and what it can and can't know from pixels alone, is in
`src/chessml/vision/`. Short version:

- **Board location** (`vision/board.py`) is found by geometry -- an 8x8
  region whose squares alternate in brightness -- so it works on any skin
  without per-site tuning.
- **Piece recognition** (`vision/templates.py`) is calibrated on the fly:
  the first screenshot is assumed to be the starting position, so a
  template for each of the 12 piece types is cropped straight from it
  rather than shipped as per-site image assets.
- **Move detection** (`vision/reader.py`) recovers castling, en passant, and
  promotion the same way the rest of this project avoids reinventing chess
  rules: compare the newly observed piece placement against every legal
  move's *result* using python-chess, and take whichever one matches.

```bash
pip install -e ".[vision]"
python -m chessml.bot.screen play checkpoints/latest.pt --colour white
```

Start a fresh game with the board fully visible, then run the command -- it
locates the board, calibrates piece templates against the starting
position, and plays from there.

**Known limits:** under-promotion needs a manual click (only queen
promotion is automated, since promotion-picker popups are site-specific and
outside the calibrated board grid); calibration must happen at the starting
position; recognition accuracy depends on how visually distinct a site's
piece set is.

**Before pointing this at a specific site, check that site's terms.**
chess.com's Fair Play policy treats automated or engine-assisted play as
cheating regardless of the mechanism, enforced by move-matching -- this
tool would qualify. Lichess's Bot API (above) is the sanctioned way to have
an engine play there instead of screen automation.

## Setup

```bash
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
```

Torch installs the CPU build by default here; on a training box install the CUDA
build instead.

## Where the data comes from

Worth being explicit, because "Lichess" means two unrelated things here:

- **database.lichess.org** — static monthly dumps of games humans already
  played. This is the *only* source of training data.
- **lichess.org/api** — the live Bot API. Play only, never training.

The simulator does not generate training data. Under supervised learning there
is no self-play: the net learns from human moves, and python-chess is used to
*replay* archived games so each position can be encoded, then again at play
time to track state and enumerate legal moves. Self-play is what an AlphaZero
approach would need, and that is the fork this project did not take.

## Status

Scaffolding is complete and tested (24 tests), and the full path
(ingest → shards → train → checkpoint) has been run end to end on real Lichess
games: 50k positions, one epoch, reaching 21.9% top-1 move agreement. That only
proves the plumbing works. **No net has been trained for real yet**, so there is
no playing strength to report.

## Next

- Train a first net and measure top-1 move agreement against held-out human games
- Opening book from the same ingest pass; bullet rewards instant book moves
- Shallow alpha-beta or MCTS on top of the policy — there is latency headroom for it
- Local GUI (`tools/play.py`) to play the net without going through Lichess
- Export to ONNX / OpenVINO to use the Arc iGPU and NPU for inference
