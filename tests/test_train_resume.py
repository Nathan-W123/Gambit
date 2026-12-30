"""Which epoch a resumed run picks up on.

Worth its own test because getting it wrong is silent and expensive: the
run looks healthy while repeating an epoch already paid for, and only
fails hours later when the LR schedule overruns.
"""

from __future__ import annotations

from chessml.train import resume_epoch

STEPS = 9570  # what 4.9M positions at batch 512 works out to here


def test_a_completed_epoch_advances_to_the_next():
    """The live case: epoch 0 finished at exactly one epoch of steps, and
    the checkpoint stores epoch=0 because that is the epoch it was written
    during. Trusting that number would repeat the epoch just finished."""
    assert resume_epoch(STEPS, STEPS) == 1


def test_a_mid_epoch_checkpoint_resumes_within_its_epoch():
    assert resume_epoch(STEPS // 2, STEPS) == 0
    assert resume_epoch(STEPS + STEPS // 3, STEPS) == 1


def test_several_completed_epochs():
    assert resume_epoch(STEPS * 3, STEPS) == 3


def test_a_fresh_run_starts_at_zero():
    assert resume_epoch(0, STEPS) == 0


def test_no_steps_per_epoch_does_not_divide_by_zero():
    assert resume_epoch(500, 0) == 0


def test_resuming_mid_epoch_finishes_that_epoch_and_no_more(tmp_path):
    """It used to replay the whole epoch, overrun the LR schedule and crash."""
    import numpy as np
    import torch

    from chessml.encoding import POLICY_SIZE
    from chessml.train import main

    rng = np.random.default_rng(0)
    n = 100
    np.savez(
        tmp_path / "shard_00000.npz",
        packed=rng.integers(0, 256, (n, 136), dtype=np.uint8),
        clock=np.zeros(n, dtype=np.uint8),
        move=rng.integers(0, POLICY_SIZE, n).astype(np.int16),
        value=np.zeros(n, dtype=np.int8),
    )
    common = [str(tmp_path), "--epochs", "1", "--batch-size", "8", "--blocks", "1", "--channels", "8",
              "--device", "cpu", "--checkpoint-every", "0", "--out-dir", str(tmp_path / "out")]
    main(common)
    latest = tmp_path / "out" / "latest.pt"
    blob = torch.load(latest, weights_only=False)
    total = blob["step"]
    blob["step"] = 5  # as if interrupted part-way
    torch.save(blob, tmp_path / "mid.pt")

    main(common + ["--resume", str(tmp_path / "mid.pt")])

    assert torch.load(latest, weights_only=False)["step"] == total
