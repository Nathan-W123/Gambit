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
