"""Step 02: scaled dot-product attention and multi-head attention."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AttentionConfig:
    """Hyperparameters for multi-head attention."""

    d_model: int = 128  # C: size of each token's vector
    n_head: int = 4  # H: number of heads
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")


def causal_mask(T: int, device: torch.device | None = None) -> torch.Tensor:
    """Return a (T, T) mask that is True where a token may look: itself and earlier tokens."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))  # (T, T)


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax(q k^T / sqrt(D)) v, hiding every place where mask is False.

    q: (..., T, D)   k and v: (..., S, D)   mask: broadcastable to (..., T, S)
    Returns the output (..., T, D) and the attention weights (..., T, S).
    """
    D = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (..., T, S)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # (..., T, S)
    weights = F.softmax(scores, dim=-1)  # (..., T, S), each row sums to 1
    return weights @ v, weights  # (..., T, D), (..., T, S)


class MultiHeadAttention(nn.Module):
    """Several attentions side by side, each working on its own slice of the vector.

    One class covers the three uses in a transformer:
      encoder self-attention   attention(x)
      decoder self-attention   attention(x, mask=causal_mask(T))
      cross-attention          attention(x, context=encoder_output)
    """

    def __init__(self, config: AttentionConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head  # D
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        self.output = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Cut each vector into H pieces and put the heads first. (B, T, C) -> (B, H, T, D)"""
        B, T, _ = x.shape
        x = x.view(B, T, self.n_head, self.head_dim)  # (B, T, H, D)
        return x.transpose(1, 2)  # (B, H, T, D)

    def join_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Undo split_heads. (B, H, T, D) -> (B, T, C)"""
        B, H, T, D = x.shape
        x = x.transpose(1, 2)  # (B, T, H, D): without this swap, reshape would mix tokens
        return x.reshape(B, T, H * D)  # (B, T, C)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Let each token of x collect information from context, or from x itself if context is None.

        x: (B, T, C)   context: (B, S, C)   mask: (T, S), True where looking is allowed
        Returns (B, T, C).
        """
        if context is None:
            context = x  # self-attention, so S = T
        q = self.split_heads(self.query(x))  # (B, H, T, D)
        k = self.split_heads(self.key(context))  # (B, H, S, D)
        v = self.split_heads(self.value(context))  # (B, H, S, D)

        out, _ = scaled_dot_product_attention(q, k, v, mask)  # (B, H, T, D)
        out = self.join_heads(out)  # (B, T, C)
        return self.dropout(self.output(out))  # (B, T, C)


def self_test() -> None:
    """Check shapes, the causal mask, and agreement with PyTorch's own attention."""
    torch.manual_seed(0)
    config = AttentionConfig()
    model = MultiHeadAttention(config).eval()

    B, T, S = 2, 8, 5
    x = torch.randn(B, T, config.d_model)  # (B, T, C)
    context = torch.randn(B, S, config.d_model)  # (B, S, C)
    mask = causal_mask(T)  # (T, T)

    encoder_out = model(x)  # (B, T, C)
    causal_out = model(x, mask=mask)  # (B, T, C)
    cross_out = model(x, context=context)  # (B, T, C)
    assert encoder_out.shape == causal_out.shape == cross_out.shape == x.shape

    # Our attention must match PyTorch's built-in version.
    q, k, v = (torch.randn(B, config.n_head, T, model.head_dim) for _ in range(3))
    ours, weights = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, config.n_head, T))

    # Joining must exactly undo splitting.
    assert torch.equal(model.join_heads(model.split_heads(x)), x)

    # Change only the last token. With the causal mask, earlier outputs must not move.
    changed = x.clone()
    changed[:, -1] = torch.randn(B, config.d_model)
    assert torch.allclose(model(changed, mask=mask)[:, :-1], causal_out[:, :-1], atol=1e-5)
    # Without the mask, they should move.
    assert not torch.allclose(model(changed)[:, :-1], encoder_out[:, :-1], atol=1e-5)

    print("Step 02: multi-head attention")
    print(f"  x                       (B, T, C)     {tuple(x.shape)}")
    print(f"  q, k, v in each head    (B, H, T, D)  {tuple(q.shape)}")
    print(f"  self-attention output   (B, T, C)     {tuple(causal_out.shape)}")
    print(f"  context                 (B, S, C)     {tuple(context.shape)}")
    print(f"  cross-attention output  (B, T, C)     {tuple(cross_out.shape)}")
    print(f"  parameters                            {sum(p.numel() for p in model.parameters()):,}")
    print("  all checks passed")


if __name__ == "__main__":
    self_test()
