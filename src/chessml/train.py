"""Supervised training: predict the human move, and the eventual game result.

Loss is cross-entropy on the policy plus MSE on the value, weighted. Device is
picked at runtime (cuda / xpu / cpu) so the same script runs on a rented GPU and
on this laptop without edits.

    python -m chessml.train data/shards --epochs 2 --batch-size 512
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.dataset import ShardDataset, split_dataset
from .model import ChessNet, ModelConfig, save_checkpoint


def pick_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def evaluate(model: ChessNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    totals = {"policy": 0.0, "value": 0.0, "top1": 0.0, "n": 0}
    with torch.no_grad():
        for x, move, value in loader:
            x, move, value = x.to(device), move.to(device), value.to(device)
            logits, pred = model(x)
            n = x.shape[0]
            totals["policy"] += F.cross_entropy(logits, move, reduction="sum").item()
            totals["value"] += F.mse_loss(pred, value, reduction="sum").item()
            totals["top1"] += (logits.argmax(1) == move).sum().item()
            totals["n"] += n
    n = max(totals["n"], 1)
    model.train()
    return {
        "policy_loss": totals["policy"] / n,
        "value_loss": totals["value"] / n,
        "top1": totals["top1"] / n,
    }


def train(args) -> None:
    device = pick_device(args.device)
    print(f"device: {device}")

    dataset = ShardDataset(args.shard_dir)
    train_set, val_set = split_dataset(dataset, args.val_fraction)
    print(f"positions: {len(dataset):,} ({len(train_set):,} train / {len(val_set):,} val)")

    common = dict(num_workers=args.workers, pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, **common)

    model = ChessNet(ModelConfig(blocks=args.blocks, channels=args.channels)).to(device)
    print(f"parameters: {model.param_count():,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.05
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    for epoch in range(args.epochs):
        t0 = time.time()
        for x, move, value in train_loader:
            x = x.to(device, non_blocking=True)
            move = move.to(device, non_blocking=True)
            value = value.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, pred = model(x)
                p_loss = F.cross_entropy(logits, move, label_smoothing=args.label_smoothing)
                v_loss = F.mse_loss(pred, value)
                loss = p_loss + args.value_weight * v_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            if step % args.log_every == 0:
                rate = args.log_every * args.batch_size / (time.time() - t0)
                print(
                    f"epoch {epoch} step {step}  policy {p_loss.item():.3f}  "
                    f"value {v_loss.item():.3f}  {rate:,.0f} pos/s"
                )
                t0 = time.time()

        metrics = evaluate(model, val_loader, device)
        print(
            f"[epoch {epoch}] val policy {metrics['policy_loss']:.3f}  "
            f"value {metrics['value_loss']:.3f}  top1 {metrics['top1']:.1%}"
        )
        save_checkpoint(
            args.out_dir / f"epoch_{epoch:02d}.pt", model, epoch=epoch, metrics=metrics
        )

    save_checkpoint(args.out_dir / "latest.pt", model, epoch=args.epochs - 1)
    print(f"saved {args.out_dir / 'latest.pt'}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shard_dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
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
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=100)
    train(p.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
