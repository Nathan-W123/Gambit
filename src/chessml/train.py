"""Supervised training: predict the human move, and the eventual game result.

Loss is cross-entropy on the policy plus MSE on the value, weighted. Device is
picked at runtime (cuda / xpu / cpu) so the same script runs on a rented GPU and
on a laptop without edits.

Long CPU runs are the normal case here, so it checkpoints on a step interval
rather than only at epoch boundaries, and a ctrl-c saves before exiting. Resume
with --resume.

    python -m chessml.train data/shards --epochs 2 --batch-size 512
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

from .data.dataset import BatchLoader, ShardDataset, split_dataset
from .data.selfplay import (
    SelfPlayDataset,
    is_selfplay_dir,
    soft_cross_entropy,
    top1_agreement,
)
from .model import ChessNet, ModelConfig, save_checkpoint
from .perf import disable_power_throttling


def autocast(device: torch.device):
    """Mixed precision wherever it is a clear win.

    On CPU that means bf16 with AMX: measured on a 4-core Xeon, 6x128 trains
    at 1,515 positions/s against 551 in fp32. Without AMX, bf16 is emulated
    or barely accelerated, so it stays off.
    """
    if device.type == "cuda":
        return torch.autocast("cuda")
    amx = device.type == "cpu" and getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
    return torch.autocast("cpu", torch.bfloat16, enabled=amx)


def pick_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def resume_epoch(step: int, steps_per_epoch: int) -> int:
    """Which epoch a resumed run should start on, given how many steps it
    has already taken. Whole completed epochs are behind it."""
    if steps_per_epoch <= 0:
        return 0
    return step // steps_per_epoch


def steps_left_in_epoch(step: int, steps_per_epoch: int) -> int:
    """Batches still to run in the epoch that `step` falls in.

    Resuming mid-epoch must not start that epoch over: the learning-rate
    schedule has a fixed length and raises once it is overrun.
    """
    return steps_per_epoch - step % steps_per_epoch


def policy_loss(logits: torch.Tensor, target, selfplay: bool, label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy against either a single move or a search distribution."""
    if selfplay:
        idx, prob = target
        return soft_cross_entropy(logits, idx, prob)
    return F.cross_entropy(logits, target, label_smoothing=label_smoothing)


def evaluate(model: ChessNet, loader: BatchLoader, device: torch.device, max_batches: int = 0, selfplay: bool = False) -> dict:
    model.eval()
    totals = {"policy": 0.0, "value": 0.0, "top1": 0.0, "n": 0}
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            if selfplay:
                x, idx, prob, value = (t.to(device) for t in batch)
                target, size = (idx, prob), x.shape[0]
            else:
                x, move, value = (t.to(device) for t in batch)
                target, size = move, x.shape[0]

            with autocast(device):
                logits, pred = model(x.to(memory_format=torch.channels_last))
            logits, pred = logits.float(), pred.float()
            totals["policy"] += policy_loss(logits, target, selfplay).item() * size
            totals["value"] += F.mse_loss(pred, value, reduction="sum").item()
            totals["top1"] += (
                top1_agreement(logits, idx, prob).item() * size
                if selfplay
                else (logits.argmax(1) == move).sum().item()
            )
            totals["n"] += size
    n = max(totals["n"], 1)
    model.train()
    return {
        "policy_loss": totals["policy"] / n,
        "value_loss": totals["value"] / n,
        "top1": totals["top1"] / n,
    }


def train(args) -> None:
    device = pick_device(args.device)
    # Long runs live in a background window, which Windows throttles to
    # efficiency cores -- measured here as 48 pos/s against 274.
    throttling_off = disable_power_throttling()
    print(
        f"device: {device}"
        + ("  (power throttling disabled)" if throttling_off else ""),
        flush=True,
    )

    # Self-play shards carry a search distribution per position instead of
    # a single human move, which needs a different loss. Detected from the
    # directory rather than flagged, so the same command works for both.
    selfplay = is_selfplay_dir(args.shard_dir)
    dataset = SelfPlayDataset(args.shard_dir) if selfplay else ShardDataset(args.shard_dir)
    train_set, val_set = split_dataset(dataset, args.val_fraction)
    print(
        f"positions: {len(dataset):,} ({len(train_set):,} train / {len(val_set):,} val)"
        + ("  [self-play: soft policy targets]" if selfplay else ""),
        flush=True,
    )

    train_loader = BatchLoader(train_set, args.batch_size, shuffle=True, drop_last=True)
    val_loader = BatchLoader(val_set, args.batch_size)

    model = ChessNet(ModelConfig(blocks=args.blocks, channels=args.channels, se_ratio=args.se_ratio))
    model = model.to(device, memory_format=torch.channels_last)
    print(f"parameters: {model.param_count():,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.05
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    step, start_epoch = 0, 0

    if args.init_from:
        blob = torch.load(args.init_from, map_location=device, weights_only=False)
        if ModelConfig(**blob["config"]) != model.config:
            raise SystemExit(f"{args.init_from} is {blob['config']}, not {model.config.to_dict()}")
        model.load_state_dict(blob["state_dict"])
        print(f"starting from the weights in {args.init_from}", flush=True)

    if args.resume:
        blob = torch.load(args.resume, map_location=device, weights_only=False)
        if ModelConfig(**blob["config"]) != model.config:
            raise SystemExit(f"{args.resume} is {blob['config']}, not {model.config.to_dict()}")
        model.load_state_dict(blob["state_dict"])
        opt.load_state_dict(blob["optimizer"])
        step = blob.get("step", 0)

        # Derived from steps, not from the stored epoch number: a
        # checkpoint records the epoch it was written *during*, which does
        # not say whether that epoch finished. A completed epoch 0 stores
        # epoch=0, so trusting it would silently repeat the epoch just
        # done -- and overrun the LR schedule by a whole epoch's steps,
        # which OneCycleLR turns into a hard error.
        start_epoch = resume_epoch(step, len(train_loader))

        # OneCycleLR fixes its horizon at construction, so restoring its state
        # would pin the resumed run to the *old* total_steps and overrun the
        # moment you extend --epochs. Fast-forwarding the freshly built
        # schedule instead puts the LR at the right point of the new curve.
        with warnings.catch_warnings():
            # Fast-forwarding necessarily steps the schedule without stepping
            # the optimizer; the usual ordering warning does not apply.
            warnings.filterwarnings("ignore", message=r".*before `optimizer\.step\(\)`.*")
            for _ in range(min(step, sched.total_steps - 1)):
                sched.step()
        if start_epoch >= args.epochs:
            raise SystemExit(
                f"{args.resume} has already finished {start_epoch} epoch(s); "
                f"--epochs {args.epochs} leaves nothing to do. Raise --epochs."
            )
        print(
            f"resumed from {args.resume} at epoch {start_epoch}, step {step} "
            f"(lr {sched.get_last_lr()[0]:.2e}); training through epoch {args.epochs - 1}",
            flush=True,
        )

    def checkpoint(name: str, epoch: int, **extra) -> None:
        save_checkpoint(
            args.out_dir / name,
            model,
            epoch=epoch,
            step=step,
            optimizer=opt.state_dict(),
            **extra,
        )

    epoch = start_epoch
    try:
        for epoch in range(start_epoch, args.epochs):
            t0, seen = time.time(), 0
            for batch in itertools.islice(train_loader, steps_left_in_epoch(step, len(train_loader))):
                if selfplay:
                    x, idx, prob, value = (t.to(device, non_blocking=True) for t in batch)
                    target = (idx, prob)
                else:
                    x, move, value = (t.to(device, non_blocking=True) for t in batch)
                    target = move

                with autocast(device):
                    logits, pred = model(x.to(memory_format=torch.channels_last))
                # Losses in fp32: a 4672-way log-softmax is no place to round.
                p_loss = policy_loss(logits.float(), target, selfplay, args.label_smoothing)
                v_loss = F.mse_loss(pred.float(), value)
                loss = p_loss + args.value_weight * v_loss

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                seen += x.shape[0]

                if step % args.log_every == 0:
                    rate = seen / (time.time() - t0)
                    done = step / max(sched.total_steps, 1)
                    print(
                        f"epoch {epoch} step {step} ({done:.1%})  policy {p_loss.item():.3f}  "
                        f"value {v_loss.item():.3f}  {rate:,.0f} pos/s",
                        flush=True,
                    )

                if args.checkpoint_every and step % args.checkpoint_every == 0:
                    quick = evaluate(model, val_loader, device, max_batches=8, selfplay=selfplay)
                    checkpoint("latest.pt", epoch, metrics=quick)
                    print(
                        f"  checkpoint at step {step}: val top1 {quick['top1']:.1%}",
                        flush=True,
                    )

            metrics = evaluate(model, val_loader, device, selfplay=selfplay)
            print(
                f"[epoch {epoch}] val policy {metrics['policy_loss']:.3f}  "
                f"value {metrics['value_loss']:.3f}  top1 {metrics['top1']:.1%}",
                flush=True,
            )
            checkpoint(f"epoch_{epoch:02d}.pt", epoch, metrics=metrics)
            checkpoint("latest.pt", epoch, metrics=metrics)
    except KeyboardInterrupt:
        print("\ninterrupted -- saving before exit", flush=True)
        checkpoint("latest.pt", epoch)

    print(f"saved {args.out_dir / 'latest.pt'}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("shard_dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--resume", type=Path, default=None, help="checkpoint to continue from")
    p.add_argument("--init-from", type=Path, default=None,
                   help="start from this net's weights with a fresh optimizer and schedule, "
                        "e.g. to continue a finished run on new data")
    p.add_argument("--device", default="auto", help="auto | cuda | xpu | cpu")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--se-ratio", type=int, default=0,
                   help="squeeze-excitation reduction (8 is a good value); 0 disables")
    p.add_argument("--workers", type=int, default=0, help="ignored; batches are built in-process")
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=500, help="steps; 0 disables")
    train(p.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
