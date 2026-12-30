# chess-ml

A neural network that plays bullet chess (1+1), trained by supervised learning
on human games, playing over the Lichess Bot API.

The goal is to play it myself at bullet time controls.

## Strongest setup

A 6x96 squeeze-excitation net trained on 23.5M of Lichess's published
Stockfish evaluations, played with MCTS, int8 inference and endgame tables.
At 600 ms a move on one core (Xeon with AMX, 2.1 GHz) it scored
**+53 =27 -24 (63.9%) over 104 games against Stockfish 16 limited to
`UCI_Elo` 2400**: +100 Elo, 95% interval +43 to +162. That scale is
Stockfish's own and only approximate at this speed; it is not a FIDE or
Lichess rating, and this net has not yet played on Lichess.

```bash
python -m chessml.data.evals https://database.lichess.org/lichess_db_eval.jsonl.zst \
    data/evals --max-positions 24000000
python -m chessml.train data/evals --out-dir checkpoints/v1 --epochs 1 \
    --batch-size 1024 --blocks 6 --channels 96 --se-ratio 8
python tools/export_onnx.py checkpoints/v1/latest.pt --check
python tools/quantize_onnx.py checkpoints/v1/latest.onnx data/evals

python -m chessml.match checkpoints/v1/latest.int8.onnx --a mcts \
    --a-syzygy data/syzygy --b stockfish:2400 --games 100 --threads 1
python -m chessml.bot.lichess play checkpoints/v1/latest.int8.onnx --mcts \
    --syzygy data/syzygy --seek
```

What the pieces were worth, each measured on a small pilot net with
everything else equal:

| change | result | Elo (95% interval) |
| --- | --- | --- |
| MCTS instead of alpha-beta, 200 ms | +38 =0 -2 | +512 (+350 to +1079) |
| int8 instead of fp32, 100 ms | +46 =10 -8 | +237 (+156 to +351) |

The better labels, the larger dataset and the endgame tables have not been
measured on their own. `--syzygy` needs the 3-4-5 piece `.rtbw` and `.rtbz`
files (939 MB, from <https://tablebase.lichess.ovh/tables/standard/>).
`tools/build_book.py` makes an opening book for `--book`; none was used here.

The sections below describe the earlier alpha-beta setup and the net trained
on human games, which remain the defaults.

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

## Faster inference (ONNX)

Export the checkpoint once and every consumer gets faster. Both bots pick
the backend from the file suffix, so pass the `.onnx` instead of the `.pt`:

```bash
pip install -e ".[onnx]"
python tools/export_onnx.py checkpoints/latest.pt --check
python -m chessml.bot.screen checkpoints/latest.onnx --search
```

Measured with the 6×128 checkpoint on this machine:

| | torch | onnx |
| --- | ---: | ---: |
| one position | 2.93 ms | **1.02 ms** |
| batch of 10 | 1.43 ms/pos | **0.56 ms/pos** |
| search depth in 600 ms | 2 | **3** |
| startup, cold | 3.14 s | **0.75 s** |

The startup number is the reason `chessml.base` exists and holds
everything backend-independent: `import torch` alone is ~2.5s, so anything
the ONNX path touches has to avoid importing it, transitively included. A
test asserts exactly that, because a stray import anywhere in the chain
would undo it silently.

`--check` compares the exported graph against the torch model before you
trust it (agreement is ~5e-6 here). The exporter is told to keep weights
inside the `.onnx` rather than beside it in a sidecar `.onnx.data`, which
loads fine in place and breaks the moment the file is copied on its own.

## Search

`src/chessml/search.py` wraps the net in alpha-beta so it stops playing on
pure instinct. It is **on by default** for `bot.lichess`; pass `--no-search`
to play the raw policy move instead.

It is on by default because it was measured, not assumed. `chessml.match`
plays two configurations of the same net against each other in
colour-reversed pairs:

```bash
python -m chessml.match checkpoints/bullet2400-6x128/latest.pt --games 30
```

Search scored **+8 =1 −0 over 9 games (94%)** against the raw policy at
600ms a move, every win by checkmate. That is the justification; the
mate-in-one anecdote below is no longer it, since the epoch-2 net finds
that mate unaided.

One thing the match does *not* excuse. Watching real games, search
routinely plays openings the policy rates near zero — `d3`, `b3`, `h4`,
moves logged at `p=0.00`. The likely cause is the value head: it is trained
to predict human game results, and at shallow depth a quiet pawn move
avoids the tactical resolution the eval cannot see far enough to judge. So
search is trading a catastrophic, constant failure (the raw policy hangs
pieces to any two-move tactic) for a lesser, chronic one. Both are real;
only the worse one is fixed.

The design is shaped by one number: ~9ms per evaluation means a 1+1 bullet
move affords roughly 70 sequential evaluations, four orders of magnitude
less than a conventional engine gets. So the search buys depth by giving up
width — the policy head orders moves and only the top few per ply are
searched at all (`widths`, default 10/6/4/3/2) — and every frontier node's
children are evaluated in a single batch, which on CPU costs a fraction of
evaluating them one at a time. Batching is what makes it affordable at all:
2.5ms per position amortised, against 9ms singly.

Measured with the 6×128 checkpoint on this machine, from the position after
1.e4 e5 2.Bc4 Nf6 3.Nf3 Nc6:

| budget | depth | nodes | evaluations |
| -----: | ----: | ----: | ----------: |
|  200ms |     1 |     1 |          39 |
|  400ms |     2 |    29 |         146 |
|  600ms |     3 |    80 |         282 |
| 1000ms |     3 |   136 |         426 |

Depth 1 always completes regardless of budget, so there is always a
searched move to play; deeper iterations are abandoned wholesale when time
runs out, since a half-finished iteration has looked at only its first few
moves. Constructing a `SearchEngine` warms the net first — cold, a single
forward pass costs ~365ms against ~8ms warm, and that would land on the
first move of a game.

Deliberately absent: quiescence search. It is the standard cure for the
horizon effect, but its cost cannot be justified against a 70-evaluation
budget, and the value head scores positions rather than counting material,
which softens the same problem. Worth revisiting after the ONNX/OpenVINO
work below, since that changes the evaluation budget this is all built
around.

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

### Windows throttles background windows

Worth knowing before blaming the model: Windows 11 applies EcoQoS power
throttling to processes whose console window sits in the background,
capping them to efficiency cores at reduced clock. A resumed training run
measured **48 positions/second** that way and **274** with it turned off —
28 hours per epoch against 5. `chessml.perf` opts out, and both the
trainer and the screen bot call it at startup (the bot's window is
background by definition while you are looking at the board).

Two things make it easy to misdiagnose. Raising the process priority class
does *not* clear it — EcoQoS is set through `SetProcessInformation`, not
through scheduling priority — so the obvious fix half-works and misleads.
And WMI's `CurrentClockSpeed` reports the CPU's base clock rather than its
live frequency, so it reads 1400 MHz against a 3800 MHz maximum whether
throttled or not. What actually shows it is process CPU-time against
wall-time: the throttled trainer was using 0.66 of 22 cores.

Setting Windows' Power mode to *Best performance* addresses the same thing
at the source, and outlasts any one process.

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

### Finding games on its own

Waiting to be challenged does not work for a new account: it has no rating,
no games, and nobody is looking for it. `--seek` challenges online bots
instead, which is the only way for a bot to start its own game —
`/api/board/seek` posts a lobby seek but the Board API refuses BOT accounts
by design.

```bash
python -m chessml.bot.lichess play checkpoints/latest.pt --seek --seek-band 250
```

It keeps one challenge outstanding whenever it is idle, targeting bots
within `--seek-band` of its own rating and following that rating as it
moves. Roughly half of outgoing challenges are declined, which is normal;
in practice this yields something like 8–12 games an hour.

**One game at a time**, and that is deliberate rather than a limitation.
Search is CPU-bound, so two concurrent games split the same cores and
*both* overrun their move budgets. Incoming challenges while busy are
declined with `later`. `--max-games` raises it if you have cores to spare.

**A new BOT account is seeded at rating 3000.** Measured here: 1500 before
the upgrade, 3000 immediately after, with `rd: 500` and no games played.
Do not "correct" that by anchoring opponent choice on a lower prior — it
pairs you with opponents you beat, which Glicko already predicts, so the
rating barely moves while RD shrinks, locking the wrong number in. Chasing
it downwards against strong opponents is what actually converges: measured,
3000 → 2780 → 2679 → 2598 over four games. Note that RD collapses faster
than the rating falls (500 → 140 in six games), so the provisional `?`
clears well before the number is trustworthy.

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
  rather than shipped as per-site image assets. It then keeps learning
  during the game -- the tracked game state says what stands on all 64
  squares, which is perfectly labelled data that one look at the starting
  position cannot match. That is what covers pieces the start position
  only ever shows on one square colour: kings and queens. Their missing
  square colour starts as a synthesised guess and is replaced the first
  time one is really seen there, because the guess is not good enough --
  live, a synthesised white queen read as a bishop on every dark square
  it visited.
- **Move detection** (`vision/reader.py`) recovers castling, en passant, and
  promotion the same way the rest of this project avoids reinventing chess
  rules: compare the newly observed piece placement against every legal
  move's *result* using python-chess, and take whichever one matches.

```bash
pip install -e ".[vision]"
python -m chessml.bot.screen checkpoints/latest.pt
```

Start a fresh game with the board fully visible, then run the command -- it
locates the board, calibrates piece templates against the starting
position, and plays from there. Which side it plays is read off the board
itself: the bottom army is the bot's, and the darker bottom army means
Black (pass `--colour white|black` to override if a piece set fools it).
Playing Black and losing the calibration race to a fast opponent is fine
too -- if White's first move is already on the board, the bot recognises
the position as one legal ply past the start, adopts that move, and plays
on from its own turn.

### Where a move's time goes

Every move prints its own timing (`think 240ms, total 470ms`), because
"why is it losing on time" is answered by the split. Reading the board is
the cost that is easy to miss: it happens on every poll, twice per move at
minimum, and it started out at 133ms per read on a 600px board. Now ~16ms:

- classifying a square compares 9 alignments against 12 signatures, which
  was 108 separate small numpy calls; it is now one matmul per square
- resize index arrays are cached by shape, since a read does hundreds of
  resizes in a handful of shapes
- confirming *our own* move takes a single frame rather than two matching
  ones -- we know what we played, so a frame showing exactly that is the
  move landing, not a transient
- the settle-the-mouse wait is skipped when the cursor is still where the
  bot parked it, which means nothing has touched it

That leaves thinking as the dominant term, which is the right place for
the time to go. `--think-ms` defaults to 250; budget roughly 250ms of
overhead on top of it when picking a value for a time control.

### When moves don't register

The cursor gliding to the right squares while the board ignores it is an
input-delivery problem, and the causes are layered:

- **Site move-method setting.** Board sites let users restrict moves to
  click-click or drag-only; the wrong gesture lands and does nothing. The
  bot watches the board after each gesture and automatically retries with
  the other one (start with `--gesture drag` to try drag first).
- **Elevation mismatch.** Windows silently drops synthetic clicks into a
  window running as Administrator (while still moving the cursor) unless
  the sender is elevated too. Run the board app non-elevated, or the bot
  from an admin terminal.
- **Blocked input.** `python tools/click_probe.py` opens a window that
  clicks itself and counts what arrives, isolating the input path from any
  site: 3/3 means input works and the problem is the board site; 0/3 means
  something machine-wide (antivirus input protection, remote-desktop
  policy) is eating synthetic input.

### Startup cost

About 3.3 seconds, of which `import torch` alone is ~2.5s; locating and
learning the board is only ~0.5s. Overlapping the two on a thread was
measured *slower* (3.8s) because torch's import and the numpy-heavy board
search fight over the GIL, so the code does not do that. `--continuous`
keeps playing new games instead of exiting, which is what stops you paying
this per game -- it waits for the board to return to a starting position,
recalibrates (handling the board moving, resizing, or swapping sides), and
plays on. The real fix for the 2.5s is the ONNX/OpenVINO item below, since
ONNX Runtime loads far faster than torch.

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
  played. This is the bulk source of training data.
- **lichess.org/api** — the live Bot API. Primarily play, but also a second,
  much smaller training source: see below.

### Learning from the bot's own games

`chessml.data.lichess_games` turns games the bot has played into shards in
exactly `ingest`'s format, so the trainer reads them with no changes:

```bash
python -m chessml.data.lichess_games Nazebuilds data/live --max-games 200
python -m chessml.train data/live --epochs 1
```

**Only the opponent's moves become labels.** Our side of these games is the
side that lost them; copying it would train the net towards the mistakes
being punished. The opponents are engines rated 2300–3000, so their replies
are expert labels on positions *this net actually reaches* — which no
archive can provide, because no human ever reached them. `--include-own`
exists to experiment with the other choice, and is off for that reason.

Be clear-eyed about the scale. Measured here: 9 games yielded **296
positions**, about 33 per game. The first net was trained on 5M. Matching
that from live play would take ~150,000 games, which at the rate a single
bot can find opponents is not a realistic path. This is a fine-tuning
supplement on hard, on-distribution positions — not a replacement for the
archive.

Still supervised imitation, not reinforcement learning: the label is "a
stronger engine played this", not "this won".

The simulator does not generate training data. Under supervised learning there
is no self-play: the net learns from human moves, and python-chess is used to
*replay* archived games so each position can be encoded, then again at play
time to track state and enumerate legal moves. Self-play is what an AlphaZero
approach would need, and that is the fork this project did not take.

## Status

`bullet2400-6x128`, now two epochs over 5M positions from 2024-01 with both
players ≥2400 in bullet. The first epoch took ~5.5 hours on this CPU.

| metric | epoch 1 | epoch 2 (`latest.pt`) |
| ------ | ------- | --------------------- |
| val top-1 move agreement | 46.2% | **48.2%** (100k held-out positions) |
| val policy loss | 1.772 | **1.663** |
| val value loss | 0.802 | **0.779** |
| inference | 5 ms/move | 5 ms/move |

For scale, Maia — the published reference for this approach — tops out near
50–55%, and that ceiling comes from human unpredictability rather than model
capacity. Random over ~30 legal moves would be ~3%.

`python tools/inspect_net.py <checkpoint>` checks what it actually plays, which
top-1 alone will not tell you:

- **Openings are genuinely human.** From the start it plays e4 36% / d4 29% /
  Nf3 13%; after 1.e4 it answers c5 28% / e5 14% / e6 13%. Left to play itself
  it produced a correct Najdorf Sicilian, English Attack, accurate well into
  double digits.
- **Simple tactics: 4 of 4.** Free queen (53%), free rook (81%), recapture
  (69%), and — new in epoch 2 — **mate in one**, now its first choice at 18%.
  Epoch 1 ranked that mate *second*, behind a pointless king move.

The mate is worth dwelling on, because it was the standing example of what
this net could not do, and more training fixed it rather than search. It is
still an imitator: nothing in the loss rewards winning, only agreeing with
humans, and mating positions are rare in the training games. Epoch 2 did not
change that — it just saw enough of them.

Where imitation still shows is live play. Against engines rated 2200–3000 it
has yet to score, losing every game by checkmate rather than on time. The raw
policy is the weaker half of that: search beats it 94% head to head (see
**Search** above). Both facts are the same fact — the net knows what a human
would play, and that is not the same as knowing what wins.

## Next

- Opening book from the same ingest pass; bullet rewards instant book moves
- A second net at a lower rating floor, for a bot that is fun rather than brutal
- More data: two epochs over 5M is still a first pass, not a converged model
- Export to ONNX / OpenVINO to use the Arc iGPU and NPU for inference
