"""Step 03: the encoder block, where every token may look at every other token."""

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn


def load_step(folder: str) -> ModuleType:
    """Import model.py from another step.

    Folder names such as 02_attention start with a digit, so a normal import statement cannot name them.
    """
    name = f"tinygpt_{folder}"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent.parent / folder / "model.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


attention_step = load_step("02_attention")
AttentionConfig = attention_step.AttentionConfig
MultiHeadAttention = attention_step.MultiHeadAttention


@dataclass
class EncoderConfig:
    """Hyperparameters for one encoder block."""

    d_model: int = 128  # C: size of each token's vector
    n_head: int = 4  # H: number of heads
    ffn_multiplier: int = 4  # the feed-forward layer is this many times wider than d_model
    dropout: float = 0.1


class FeedForward(nn.Module):
    """Two linear layers with GELU between them, applied to each token separately."""

    def __init__(self, d_model: int, ffn_multiplier: int, dropout: float) -> None:
        super().__init__()
        self.expand = nn.Linear(d_model, ffn_multiplier * d_model)
        self.activation = nn.GELU()
        self.shrink = nn.Linear(ffn_multiplier * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process each token on its own. (B, S, C) -> (B, S, C)"""
        x = self.expand(x)  # (B, S, F)
        x = self.activation(x)  # (B, S, F)
        x = self.shrink(x)  # (B, S, C)
        return self.dropout(x)  # (B, S, C)


class EncoderBlock(nn.Module):
    """Pre-LayerNorm block: self-attention without a mask, then feed-forward."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = MultiHeadAttention(
            AttentionConfig(d_model=config.d_model, n_head=config.n_head, dropout=config.dropout)
        )
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config.d_model, config.ffn_multiplier, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix information between tokens, then process each one. (B, S, C) -> (B, S, C)"""
        x = x + self.attention(self.attention_norm(x))  # (B, S, C)
        x = x + self.ffn(self.ffn_norm(x))  # (B, S, C)
        return x


def self_test() -> None:
    """Check shapes, that information flows both ways, and that every weight gets a gradient."""
    torch.manual_seed(0)
    config = EncoderConfig()
    model = EncoderBlock(config).eval()

    B, S = 2, 8
    x = torch.randn(B, S, config.d_model)  # (B, S, C)
    out = model(x)  # (B, S, C)
    assert out.shape == x.shape

    # An encoder reads in both directions, so changing the last token must affect the first.
    changed = x.clone()
    changed[:, -1] = torch.randn(B, config.d_model)
    assert not torch.allclose(model(changed)[:, 0], out[:, 0], atol=1e-5)

    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())

    print("Step 03: encoder block")
    print(f"  input              (B, S, C)  {tuple(x.shape)}")
    print(f"  feed-forward size  F          {config.ffn_multiplier * config.d_model}")
    print(f"  output             (B, S, C)  {tuple(out.shape)}")
    print(f"  parameters                    {sum(p.numel() for p in model.parameters()):,}")
    print("  all checks passed")


if __name__ == "__main__":
    self_test()
