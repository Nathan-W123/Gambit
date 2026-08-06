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

```bash
# 1. Get a month of games from https://database.lichess.org/ (tens of GB)
curl -O https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.zst

# 2. Filter to strong bullet games and pack into shards (streams the archive)
python -m chessml.data.ingest lichess_db_standard_rated_2024-01.pgn.zst data/shards \
    --min-elo 2000 --max-positions 20000000

# 3. Train
python -m chessml.train data/shards --epochs 2 --batch-size 512

# 4. Play it locally
python tools/play.py checkpoints/latest.pt
```

Positions are stored bit-packed at 141 bytes each, so 20M positions is about
2.8 GB on disk.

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

## Setup

```bash
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
```

Torch installs the CPU build by default here; on a training box install the CUDA
build instead.

## Status

Scaffolding is complete and tested (24 tests). **The net has not been trained
yet** — every number above is architecture and latency, not playing strength.
Nothing here knows how to play chess so far.

## Next

- Train a first net and measure top-1 move agreement against held-out human games
- Opening book from the same ingest pass; bullet rewards instant book moves
- Shallow alpha-beta or MCTS on top of the policy — there is latency headroom for it
- Local GUI (`tools/play.py`) to play the net without going through Lichess
- Export to ONNX / OpenVINO to use the Arc iGPU and NPU for inference
