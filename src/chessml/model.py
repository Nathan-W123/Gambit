"""Policy + value residual CNN.

Deliberately small. The target is a net that trains on a rented T4 in hours and
evaluates in single-digit milliseconds on a CPU, because the whole point is
bullet: a 1+1 game gives roughly 600ms per move and the net has to leave room
for everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import INPUT_PLANES, POLICY_SIZE


@dataclass
class ModelConfig:
    blocks: int = 6
    channels: int = 128
    value_hidden: int = 128
    # Squeeze-excitation reduction ratio; 0 leaves the blocks plain, which is
    # what checkpoints written before this field existed contain.
    se_ratio: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class SqueezeExcite(nn.Module):
    """Rescale and shift each channel from a whole-board summary.

    A 3x3 conv sees one square further per layer, so a small tower is slow
    to relate opposite corners. This gives every block a global view for
    very little compute. Scale *and* bias, as in Leela.
    """

    def __init__(self, channels: int, ratio: int):
        super().__init__()
        self.down = nn.Linear(channels, channels // ratio)
        self.up = nn.Linear(channels // ratio, 2 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        summary = self.up(F.relu(self.down(x.mean(dim=(2, 3)))))
        scale, bias = summary[:, :, None, None].chunk(2, dim=1)
        return x * torch.sigmoid(scale) + bias


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, se_ratio: int = 0):
        super().__init__()
        self.se = SqueezeExcite(channels, se_ratio) if se_ratio else None
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        return F.relu(x + out)


class ChessNet(nn.Module):
    """Returns (policy_logits, value) for a batch of encoded positions.

    policy_logits is (B, 4672) and unmasked -- illegal moves are the caller's
    problem, see `chessml.engine`. value is (B,) in [-1, 1], from the point of
    view of the side to move.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config.channels

        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_PLANES, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResidualBlock(c, self.config.se_ratio) for _ in range(self.config.blocks)])

        # The 73x8x8 output flattens to exactly the 4672 policy logits, because
        # chessml.encoding indexes moves plane-major. No dense layer needed --
        # one would add ~22M parameters here for nothing.
        self.policy_head = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 73, 1, bias=True),
        )

        self.value_conv = nn.Sequential(
            nn.Conv2d(c, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(8 * 64, self.config.value_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.config.value_hidden, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tower(self.stem(x))
        policy = self.policy_head(x).flatten(1)
        value = self.value_fc(self.value_conv(x).flatten(1)).squeeze(-1)
        return policy, value

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_checkpoint(path, model: ChessNet, **extra) -> None:
    torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, map_location="cpu") -> tuple[ChessNet, dict]:
    blob = torch.load(path, map_location=map_location, weights_only=False)
    model = ChessNet(ModelConfig(**blob["config"]))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob
