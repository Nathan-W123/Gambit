"""End-to-end smoke test: PGN in, trained-for-one-step model out.

Cheap enough to run on every commit, and it exercises the seam where most of
the breakage will be -- ingest writing shards the dataset can actually read.
"""

from __future__ import annotations

import io

import chess.pgn
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from chessml.data.dataset import ShardDataset
from chessml.data.ingest import ShardWriter, game_is_usable, positions_from_game
from chessml.encoding import INPUT_PLANES, POLICY_SIZE
from chessml.model import ChessNet, ModelConfig, load_checkpoint, save_checkpoint

SAMPLE_PGN = """[Event "Rated Bullet game"]
[Site "https://lichess.org/abcd1234"]
[White "alice"]
[Black "bob"]
[Result "1-0"]
[WhiteElo "2100"]
[BlackElo "2050"]
[TimeControl "60+0"]
[Termination "Normal"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6
8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. Nbd2 Bb7 12. Bc2 Re8 13. Nf1 Bf8 1-0
"""


def _read_sample_game():
    return chess.pgn.read_game(io.StringIO(SAMPLE_PGN))


def test_headers_filter():
    game = _read_sample_game()
    assert game_is_usable(game.headers, min_elo=1800, max_elo=4000, bullet_only=True)
    assert not game_is_usable(game.headers, min_elo=2200, max_elo=4000, bullet_only=True)


def test_positions_carry_alternating_values():
    game = _read_sample_game()
    rows = positions_from_game(game, min_plies=10)
    assert len(rows) == 26  # 13 full moves

    # White won, so White-to-move positions are +1 and Black-to-move are -1.
    values = [r[3] for r in rows]
    assert values[0::2] == [1] * 13
    assert values[1::2] == [-1] * 13

    for packed, clock, move_idx, _ in rows:
        assert packed.shape == (136,)
        assert 0 <= clock <= 100
        assert 0 <= move_idx < POLICY_SIZE


def test_shards_round_trip_through_the_dataset(tmp_path):
    rows = positions_from_game(_read_sample_game(), min_plies=10)
    writer = ShardWriter(tmp_path, shard_size=10)
    writer.add(rows)
    writer.close()

    shards = sorted(tmp_path.glob("shard_*.npz"))
    assert len(shards) == 3  # 26 rows at 10 per shard

    dataset = ShardDataset(tmp_path)
    assert len(dataset) == len(rows)

    x, move, value = dataset[0]
    assert x.shape == (INPUT_PLANES, 8, 8)
    assert x.dtype == torch.float32
    assert 0 <= int(move) < POLICY_SIZE
    assert float(value) in (-1.0, 0.0, 1.0)

    # Every index must be reachable, including across shard boundaries.
    seen = {int(dataset[i][1]) for i in range(len(dataset))}
    assert len(seen) > 1


def test_preload_and_lazy_modes_agree(tmp_path):
    """Preloading concatenates across shards; it must not reorder or drop rows."""
    rows = positions_from_game(_read_sample_game(), min_plies=10)
    writer = ShardWriter(tmp_path, shard_size=7)  # forces 4 uneven shards
    writer.add(rows)
    writer.close()
    assert len(sorted(tmp_path.glob("shard_*.npz"))) == 4

    eager = ShardDataset(tmp_path, preload=True)
    lazy = ShardDataset(tmp_path, preload=False, cache_shards=1)
    assert len(eager) == len(lazy) == len(rows)

    for i in range(len(rows)):
        xe, me, ve = eager[i]
        xl, ml, vl = lazy[i]
        assert torch.equal(xe, xl), f"row {i} differs between preload and lazy"
        assert int(me) == int(ml) and float(ve) == float(vl)


def test_one_training_step_reduces_loss(tmp_path):
    rows = positions_from_game(_read_sample_game(), min_plies=10)
    writer = ShardWriter(tmp_path, shard_size=100)
    writer.add(rows)
    writer.close()

    dataset = ShardDataset(tmp_path)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False)
    x, move, value = next(iter(loader))

    torch.manual_seed(0)
    model = ChessNet(ModelConfig(blocks=2, channels=32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    def step():
        logits, pred = model(x)
        loss = F.cross_entropy(logits, move) + F.mse_loss(pred, value)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    first = step()
    for _ in range(15):
        last = step()
    assert last < first, f"loss did not fall on a fixed batch ({first:.3f} -> {last:.3f})"


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = ChessNet(ModelConfig(blocks=2, channels=32))
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, epoch=3)

    restored, blob = load_checkpoint(path)
    assert blob["epoch"] == 3
    assert restored.config.blocks == 2 and restored.config.channels == 32

    x = torch.randn(2, INPUT_PLANES, 8, 8)
    model.eval()
    with torch.no_grad():
        a_logits, a_value = model(x)
        b_logits, b_value = restored(x)
    assert torch.allclose(a_logits, b_logits) and torch.allclose(a_value, b_value)


def test_model_output_shapes():
    model = ChessNet(ModelConfig(blocks=2, channels=32)).eval()
    with torch.no_grad():
        logits, value = model(torch.randn(4, INPUT_PLANES, 8, 8))
    assert logits.shape == (4, POLICY_SIZE)
    assert value.shape == (4,)
    assert torch.all(value.abs() <= 1.0)


@pytest.mark.parametrize("se_ratio", [0, 8])
def test_checkpoint_round_trips_with_and_without_squeeze_excitation(tmp_path, se_ratio):
    from chessml.model import load_checkpoint, save_checkpoint

    model = ChessNet(ModelConfig(blocks=2, channels=32, se_ratio=se_ratio)).eval()
    save_checkpoint(tmp_path / "m.pt", model)
    loaded, _ = load_checkpoint(tmp_path / "m.pt")
    x = torch.rand(2, 18, 8, 8)
    assert torch.equal(model(x)[0], loaded(x)[0])


def test_checkpoints_from_before_se_ratio_still_load(tmp_path):
    from chessml.model import load_checkpoint

    model = ChessNet(ModelConfig(blocks=2, channels=32))
    config = {k: v for k, v in model.config.to_dict().items() if k != "se_ratio"}
    torch.save({"config": config, "state_dict": model.state_dict()}, tmp_path / "old.pt")
    loaded, _ = load_checkpoint(tmp_path / "old.pt")
    assert loaded.config.se_ratio == 0


def test_split_holds_out_a_contiguous_tail():
    """Neighbouring positions come from one game; interleaving them leaks."""
    from chessml.data.dataset import split_dataset

    train_set, val_set = split_dataset(list(range(100)), 0.1)
    assert list(train_set) == list(range(90)) and list(val_set) == list(range(90, 100))
