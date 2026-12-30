"""Quantize an exported net to int8, for more search per second on CPU.

    python tools/export_onnx.py checkpoints/latest.pt
    python tools/quantize_onnx.py checkpoints/latest.onnx data/evals

Activation ranges are calibrated on real positions from a shard directory.
Prints speed and how often the quantized net still prefers the same move;
whether the trade is worth it is a question for `chessml.match`.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from chessml.encoding import unpack_batch  # noqa: E402
from chessml.onnx_engine import OnnxEngine  # noqa: E402


def sample_positions(shard_dir: Path, count: int, seed: int = 0) -> np.ndarray:
    # The last shard: training holds out the tail for validation.
    with np.load(sorted(Path(shard_dir).glob("*.npz"))[-1]) as blob:
        rows = np.random.default_rng(seed).choice(len(blob["clock"]), count, replace=False)
        return unpack_batch(blob["packed"][rows], blob["clock"][rows])


# Policy (two) and value (one). They write the answer directly, so rounding
# there is never averaged away: leaving them in fp32 took top-move agreement
# from 88% to 95%, for a cost lost in the timing noise.
HEAD_CONVS = 3


def quantize(source: Path, out: Path, calibration: np.ndarray) -> Path:
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter(np.array_split(calibration, max(len(calibration) // 32, 1)))

        def get_next(self):
            batch = next(self.batches, None)
            return None if batch is None else {"position": batch}

    with tempfile.TemporaryDirectory() as scratch:
        prepared = Path(scratch) / "prepared.onnx"
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
        convs = [n.name for n in onnx.load(str(prepared)).graph.node if n.op_type == "Conv"]
        quantize_static(
            str(prepared),
            str(out),
            Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            # Only the convolutions: they are nearly all of the time, and the
            # small dense layers at the value output are the ones that suffer.
            op_types_to_quantize=["Conv"],
            nodes_to_exclude=convs[-HEAD_CONVS:],
        )
    return out


def ms_per_position(engine: OnnxEngine, inputs: np.ndarray, batch: int = 8, seconds: float = 2.0) -> float:
    engine.evaluate_batch(inputs[:batch])
    done, started = 0, time.perf_counter()
    while time.perf_counter() - started < seconds:
        engine.evaluate_batch(inputs[:batch])
        done += batch
    return (time.perf_counter() - started) * 1000.0 / done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("shard_dir", type=Path)
    p.add_argument("--out", type=Path, help="defaults to <model>.int8.onnx")
    p.add_argument("--threads", type=int, default=None)
    a = p.parse_args(argv)
    out = a.out or a.model.with_suffix(".int8.onnx")

    positions = sample_positions(a.shard_dir, 2560)
    calibration, held_out = positions[:1024], positions[1024:]
    quantize(a.model, out, calibration)

    before, after = OnnxEngine(a.model, threads=a.threads), OnnxEngine(out, threads=a.threads)
    policy_a, value_a = before.evaluate_batch(held_out)
    policy_b, value_b = after.evaluate_batch(held_out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"same top move: {(policy_a.argmax(1) == policy_b.argmax(1)).mean():.1%}")
    print(f"mean value drift: {np.abs(value_a - value_b).mean():.4f}")
    print(f"ms/position: {ms_per_position(before, held_out):.3f} -> {ms_per_position(after, held_out):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
