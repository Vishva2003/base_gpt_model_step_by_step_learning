"""Step 01: turn token ids into vectors that also carry their position."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class EmbeddingConfig:
    """Hyperparameters for the embedding layer."""

    vocab_size: int = 65  # V: number of different tokens
    block_size: int = 128  # longest sequence the model accepts
    d_model: int = 128  # C: size of each token's vector
    dropout: float = 0.1
    position_base: float = 10000.0  # sets how slowly the slowest wave changes

    def __post_init__(self) -> None:
        if self.d_model % 2 != 0:
            raise ValueError("d_model must be even, because sine and cosine come in pairs")


class TokenEmbedding(nn.Module):
    """A table with one learned vector per token id."""

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__()
        self.scale = math.sqrt(config.d_model)
        self.table = nn.Embedding(config.vocab_size, config.d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Look up each id. (B, T) -> (B, T, C)"""
        return self.table(ids) * self.scale  # (B, T, C)


class SinusoidalPositionalEncoding(nn.Module):
    """Add a fixed pattern of sines and cosines that is different at every position."""

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__()
        positions = torch.arange(config.block_size, dtype=torch.float).unsqueeze(1)  # (block_size, 1)
        even_dims = torch.arange(0, config.d_model, 2, dtype=torch.float)  # (C/2,)
        angles = positions / config.position_base ** (even_dims / config.d_model)  # (block_size, C/2)

        # Stacking on the last dimension puts each sine beside its cosine.
        pairs = torch.stack([torch.sin(angles), torch.cos(angles)], dim=2)  # (block_size, C/2, 2)
        encoding = torch.flatten(pairs, start_dim=1)  # (block_size, C)

        # A buffer moves to the GPU with the model, but is not trained.
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the encoding of positions 0..T-1. (B, T, C) -> (B, T, C)"""
        T = x.size(1)
        if T > self.encoding.size(0):
            raise ValueError(f"sequence length {T} is longer than block_size {self.encoding.size(0)}")
        return x + self.encoding[:T]  # (B, T, C) + (T, C) -> (B, T, C)


class Embeddings(nn.Module):
    """Token embedding, then positional encoding, then dropout."""

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__()
        self.token = TokenEmbedding(config)
        self.position = SinusoidalPositionalEncoding(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Turn token ids into model inputs. (B, T) -> (B, T, C)"""
        x = self.token(ids)  # (B, T, C)
        x = self.position(x)  # (B, T, C)
        return self.dropout(x)  # (B, T, C)


def self_test() -> None:
    """Check shapes and behaviour on a small fixed input."""
    torch.manual_seed(0)
    config = EmbeddingConfig()
    model = Embeddings(config).eval()

    B, T = 2, 8
    ids = torch.randint(config.vocab_size, (B, T))  # (B, T)
    x = model(ids)  # (B, T, C)
    assert x.shape == (B, T, config.d_model)

    # Position 0 has angle 0 everywhere, so it must read sin, cos, sin, cos = 0, 1, 0, 1.
    first = model.position.encoding[0]  # (C,)
    assert torch.equal(first[0::2], torch.zeros(config.d_model // 2))
    assert torch.equal(first[1::2], torch.ones(config.d_model // 2))

    # The same token must get a different vector at each position.
    repeated = model(torch.zeros(1, T, dtype=torch.long))[0]  # (T, C)
    assert not torch.allclose(repeated[0], repeated[1])

    print("Step 01: embeddings")
    print(f"  ids        (B, T)     {tuple(ids.shape)}")
    print(f"  output     (B, T, C)  {tuple(x.shape)}")
    print(f"  parameters            {sum(p.numel() for p in model.parameters()):,}")
    print("  all checks passed")


if __name__ == "__main__":
    self_test()
