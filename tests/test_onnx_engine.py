"""ONNX backend tests: same answers as torch, without importing torch.

The export is done once per session from a small randomly-initialised net,
so these run without needing a trained checkpoint on disk.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import chess
import numpy as np
import pytest
import torch

from chessml.encoding import INPUT_PLANES, encode_position
from chessml.engine import PolicyEngine
from chessml.model import ChessNet, ModelConfig, save_checkpoint

pytest.importorskip("onnxruntime", reason="ONNX backend is an optional extra")

SMALL = ModelConfig(blocks=2, channels=32)


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> tuple:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "tools"))
    from export_onnx import export

    torch.manual_seed(0)
    directory = tmp_path_factory.mktemp("onnx")
    checkpoint = directory / "small.pt"
    save_checkpoint(checkpoint, ChessNet(SMALL))
    onnx_path = export(checkpoint, directory / "small.onnx")
    return checkpoint, onnx_path


@pytest.fixture(scope="module")
def engines(exported):
    from chessml.onnx_engine import OnnxEngine

    checkpoint, onnx_path = exported
    return PolicyEngine.from_checkpoint(checkpoint), OnnxEngine(onnx_path)


def _sample_boards(count: int = 12) -> list[chess.Board]:
    rng = np.random.RandomState(0)
    boards, board = [], chess.Board()
    for _ in range(count):
        moves = list(board.legal_moves)
        if not moves:
            board = chess.Board()
            moves = list(board.legal_moves)
        board.push(moves[rng.randint(len(moves))])
        boards.append(board.copy())
    return boards


def test_matches_torch_on_policy_and_value(engines):
    torch_engine, onnx_engine = engines
    inputs = np.stack([encode_position(b) for b in _sample_boards()])

    torch_logits, torch_values = torch_engine.evaluate_batch(inputs)
    onnx_logits, onnx_values = onnx_engine.evaluate_batch(inputs)

    assert onnx_logits == pytest.approx(torch_logits, abs=1e-4)
    assert onnx_values == pytest.approx(torch_values, abs=1e-4)


def test_picks_the_same_moves_as_torch(engines):
    torch_engine, onnx_engine = engines
    for board in _sample_boards():
        if board.is_game_over():
            continue
        assert onnx_engine.choose(board).move == torch_engine.choose(board).move


def test_dynamic_batch_axis_accepts_any_size(engines):
    _, onnx_engine = engines
    for size in (1, 3, 17):
        inputs = np.zeros((size, INPUT_PLANES, 8, 8), dtype=np.float32)
        logits, values = onnx_engine.evaluate_batch(inputs)
        assert logits.shape[0] == size and values.shape == (size,)


def test_the_exported_graph_is_self_contained(exported):
    """The exporter can split weights into a sidecar .onnx.data, which
    loads fine in place and breaks the moment the .onnx is copied alone."""
    _, onnx_path = exported
    assert not onnx_path.with_suffix(".onnx.data").exists()
    assert onnx_path.stat().st_size > 100_000  # weights are actually inside


def test_search_runs_on_the_onnx_backend(engines):
    from chessml.search import SearchEngine

    _, onnx_engine = engines
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    result = SearchEngine(onnx_engine, widths=(64, 64), max_depth=2).search(board, budget_ms=5_000)

    assert result.move == board.parse_san("Qxf7#")


def test_onnx_path_never_imports_torch(exported):
    """The entire point of the split: `import torch` is ~2.5s, and the ONNX
    backend exists to not pay it. A stray import anywhere in the chain --
    base, search, onnx_engine, or the bots -- would silently undo that."""
    _, onnx_path = exported
    script = textwrap.dedent(f"""
        import sys
        from chessml.base import load_engine
        from chessml.search import SearchEngine
        import chessml.bot.screen  # the bot module must stay torch-free too
        engine = load_engine(r"{onnx_path}")
        SearchEngine(engine)
        print("torch" in sys.modules)
    """)

    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", "something in the ONNX path imports torch"
