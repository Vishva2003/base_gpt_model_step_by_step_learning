"""Step 04: decoder blocks, where a token may only look at itself and earlier tokens."""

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
causal_mask = attention_step.causal_mask
FeedForward = load_step("03_encoder_block").FeedForward


@dataclass
class DecoderConfig:
    """Hyperparameters for one decoder block."""

    d_model: int = 128  # C: size of each token's vector
    n_head: int = 4  # H: number of heads
    ffn_multiplier: int = 4  # the feed-forward layer is this many times wider than d_model
    dropout: float = 0.1


class DecoderBlock(nn.Module):
    """GPT-style block: causal self-attention, then feed-forward. Used in step 06."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = MultiHeadAttention(
            AttentionConfig(d_model=config.d_model, n_head=config.n_head, dropout=config.dropout)
        )
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config.d_model, config.ffn_multiplier, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix in information from earlier tokens, then process each one. (B, T, C) -> (B, T, C)"""
        mask = causal_mask(x.size(1), x.device)  # (T, T)
        x = x + self.attention(self.attention_norm(x), mask=mask)  # (B, T, C)
        x = x + self.ffn(self.ffn_norm(x))  # (B, T, C)
        return x


class CrossAttentionDecoderBlock(nn.Module):
    """Decoder block that also reads the encoder's output. Used in step 05."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        attention_config = AttentionConfig(
            d_model=config.d_model, n_head=config.n_head, dropout=config.dropout
        )
        self.self_attention_norm = nn.LayerNorm(config.d_model)
        self.self_attention = MultiHeadAttention(attention_config)
        self.cross_attention_norm = nn.LayerNorm(config.d_model)
        self.cross_attention = MultiHeadAttention(attention_config)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config.d_model, config.ffn_multiplier, config.dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Look at earlier target tokens, then at the whole source, then process each token.

        x: (B, T, C)   memory: (B, S, C), the encoder's output
        Returns (B, T, C).
        """
        mask = causal_mask(x.size(1), x.device)  # (T, T)
        x = x + self.self_attention(self.self_attention_norm(x), mask=mask)  # (B, T, C)
        x = x + self.cross_attention(self.cross_attention_norm(x), context=memory)  # (B, T, C)
        x = x + self.ffn(self.ffn_norm(x))  # (B, T, C)
        return x


def self_test() -> None:
    """Check shapes, that neither block sees the future, and that cross-attention is used."""
    torch.manual_seed(0)
    config = DecoderConfig()
    gpt_block = DecoderBlock(config).eval()
    cross_block = CrossAttentionDecoderBlock(config).eval()

    B, T, S = 2, 8, 5
    x = torch.randn(B, T, config.d_model)  # (B, T, C)
    memory = torch.randn(B, S, config.d_model)  # (B, S, C)
    gpt_out = gpt_block(x)  # (B, T, C)
    cross_out = cross_block(x, memory)  # (B, T, C)
    assert gpt_out.shape == cross_out.shape == x.shape

    # Change only the last token. Earlier outputs must not move.
    changed = x.clone()
    changed[:, -1] = torch.randn(B, config.d_model)
    assert torch.allclose(gpt_block(changed)[:, :-1], gpt_out[:, :-1], atol=1e-5)
    assert torch.allclose(cross_block(changed, memory)[:, :-1], cross_out[:, :-1], atol=1e-5)

    # Every source token is visible, so changing the last one must affect the first target token.
    changed_memory = memory.clone()
    changed_memory[:, -1] = torch.randn(B, config.d_model)
    assert not torch.allclose(cross_block(x, changed_memory)[:, 0], cross_out[:, 0], atol=1e-5)

    print("Step 04: decoder blocks")
    print(f"  input                         (B, T, C)  {tuple(x.shape)}")
    print(f"  encoder output (memory)       (B, S, C)  {tuple(memory.shape)}")
    print(f"  DecoderBlock output           (B, T, C)  {tuple(gpt_out.shape)}")
    print(f"  CrossAttentionDecoderBlock    (B, T, C)  {tuple(cross_out.shape)}")
    print(f"  DecoderBlock parameters                  {sum(p.numel() for p in gpt_block.parameters()):,}")
    print(f"  CrossAttentionDecoderBlock parameters    {sum(p.numel() for p in cross_block.parameters()):,}")
    print("  all checks passed")


if __name__ == "__main__":
    self_test()
