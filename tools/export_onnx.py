"""Export a checkpoint to ONNX, for faster inference and startup.

    python tools/export_onnx.py checkpoints/latest.pt
    python tools/export_onnx.py checkpoints/latest.pt --out model.onnx --check

The graph gets a dynamic batch axis so one file serves both a single
position and search's batched frontier. `--check` verifies the exported
graph against the torch model on random positions before you trust it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from chessml.encoding import INPUT_PLANES  # noqa: E402
from chessml.model import load_checkpoint  # noqa: E402


def export(checkpoint: Path, out: Path, opset: int = 17) -> Path:
    model, _ = load_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    dummy = torch.zeros(1, INPUT_PLANES, 8, 8)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["position"],
        output_names=["policy", "value"],
        # One graph serves both search's batched frontier and the
        # single-position path. dynamic_shapes rather than dynamic_axes:
        # the latter is the legacy spelling and the exporter deprecates
        # converting it.
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        opset_version=opset,
        # The torch.export-based exporter, default since torch 2.9. The
        # legacy TorchScript path still works and warns; this model has no
        # control flow, so both produce the same graph.
        dynamo=True,
        # Keep the weights inside the .onnx. The exporter otherwise writes
        # a stub graph plus a sidecar .onnx.data, which loads fine here and
        # breaks silently the moment the .onnx is copied on its own.
        external_data=False,
        verbose=False,
    )
    return out


def check(checkpoint: Path, out: Path, samples: int = 8) -> float:
    """Largest absolute disagreement between torch and ONNX over random inputs."""
    import chess

    from chessml.encoding import encode_position
    from chessml.engine import PolicyEngine
    from chessml.onnx_engine import OnnxEngine

    boards, board = [], chess.Board()
    rng = np.random.RandomState(0)
    for _ in range(samples):
        moves = list(board.legal_moves)
        if not moves:
            board = chess.Board()
            moves = list(board.legal_moves)
        board.push(moves[rng.randint(len(moves))])
        boards.append(board.copy())

    inputs = np.stack([encode_position(b) for b in boards])
    torch_logits, torch_values = PolicyEngine.from_checkpoint(checkpoint).evaluate_batch(inputs)
    onnx_logits, onnx_values = OnnxEngine(out).evaluate_batch(inputs)
    return max(
        float(np.abs(torch_logits - onnx_logits).max()),
        float(np.abs(torch_values - onnx_values).max()),
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, help="defaults to the checkpoint path with a .onnx suffix")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--check", action="store_true", help="verify against the torch model")
    a = p.parse_args(argv)

    out = a.out or a.checkpoint.with_suffix(".onnx")
    export(a.checkpoint, out, opset=a.opset)
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({size_mb:.1f} MB)")

    if a.check:
        drift = check(a.checkpoint, out)
        print(f"max |torch - onnx| = {drift:.2e}")
        if drift > 1e-3:
            print("that is too much drift to trust -- not usable", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
