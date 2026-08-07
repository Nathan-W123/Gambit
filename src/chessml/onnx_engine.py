"""ONNX Runtime backend -- the same network, without torch at play time.

Two things this buys, both of which matter more than they sound:

**Startup.** `import torch` alone is ~2.5s of a ~3.3s cold start. ONNX
Runtime loads in a fraction of that, so the bot is ready to play almost
immediately.

**Evaluation cost, which is search depth.** Search spends its entire
budget on forward passes, so every millisecond saved per position is
directly more lookahead. See `tools/export_onnx.py` for producing the
graph and the README for the measured numbers.

The exported graph has a dynamic batch axis, so the same file serves both
the single-position path and search's batched frontier.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import NetEngine


class OnnxEngine(NetEngine):
    def __init__(self, path: Path | str, temperature: float = 0.0, threads: int | None = None):
        super().__init__(temperature=temperature)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._input = self.session.get_inputs()[0].name
        self._outputs = [o.name for o in self.session.get_outputs()]

    def _forward(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, values = self.session.run(self._outputs, {self._input: inputs})
        return logits, values.reshape(-1)
