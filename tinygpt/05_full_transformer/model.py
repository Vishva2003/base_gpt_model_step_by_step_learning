"""Step 05: the full encoder-decoder transformer, for tasks such as translation."""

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


embedding_step = load_step("01_embeddings")
encoder_step = load_step("03_encoder_block")
decoder_step = load_step("04_decoder_block")


@dataclass
class TransformerConfig:
    """Hyperparameters for the encoder-decoder model."""

    source_vocab_size: int = 100  # Vs: number of different source tokens
    target_vocab_size: int = 80  # Vt: number of different target tokens
    block_size: int = 128  # longest source or target sequence
    d_model: int = 128  # C: size of each token's vector
    n_head: int = 4  # H: number of heads
    n_layer: int = 2  # number of encoder blocks, and also of decoder blocks
    ffn_multiplier: int = 4
    dropout: float = 0.1
    init_std: float = 0.02  # spread of the random starting weights


def make_embeddings(config: TransformerConfig, vocab_size: int) -> nn.Module:
    """Build a step 01 embedding layer for one vocabulary."""
    return embedding_step.Embeddings(
        embedding_step.EmbeddingConfig(
            vocab_size=vocab_size,
            block_size=config.block_size,
            d_model=config.d_model,
            dropout=config.dropout,
        )
    )


class Encoder(nn.Module):
    """Read the whole source sequence, in both directions."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        block_config = encoder_step.EncoderConfig(
            config.d_model, config.n_head, config.ffn_multiplier, config.dropout
        )
        self.embeddings = make_embeddings(config, config.source_vocab_size)
        self.blocks = nn.ModuleList([encoder_step.EncoderBlock(block_config) for _ in range(config.n_layer)])
        self.final_norm = nn.LayerNorm(config.d_model)

    def forward(self, source_ids: torch.Tensor) -> torch.Tensor:
        """Turn source ids into memory for the decoder. (B, S) -> (B, S, C)"""
        x = self.embeddings(source_ids)  # (B, S, C)
        for block in self.blocks:
            x = block(x)  # (B, S, C)
        return self.final_norm(x)  # (B, S, C)


class Decoder(nn.Module):
    """Read the target so far, and the encoder's memory, to predict the next target token."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        block_config = decoder_step.DecoderConfig(
            config.d_model, config.n_head, config.ffn_multiplier, config.dropout
        )
        self.embeddings = make_embeddings(config, config.target_vocab_size)
        self.blocks = nn.ModuleList(
            [decoder_step.CrossAttentionDecoderBlock(block_config) for _ in range(config.n_layer)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.target_vocab_size, bias=False)
        self.lm_head.weight = self.embeddings.token.table.weight  # weight tying: one shared table

    def forward(self, target_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Score every possible next token. (B, T), (B, S, C) -> (B, T, Vt)"""
        x = self.embeddings(target_ids)  # (B, T, C)
        for block in self.blocks:
            x = block(x, memory)  # (B, T, C)
        x = self.final_norm(x)  # (B, T, C)
        return self.lm_head(x)  # (B, T, Vt)


class Transformer(nn.Module):
    """Encoder and decoder joined by cross-attention.

    Every sequence in a batch must have the same length, because there is no padding mask.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Start linear and embedding weights small and random, and biases at zero."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, source_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Encode the source, then decode the target. (B, S), (B, T) -> (B, T, Vt)"""
        memory = self.encoder(source_ids)  # (B, S, C)
        return self.decoder(target_ids, memory)  # (B, T, Vt)


def self_test() -> None:
    """Check shapes, weight tying, and what each output position is able to see."""
    torch.manual_seed(0)
    config = TransformerConfig()
    model = Transformer(config).eval()

    B, S, T = 2, 10, 7
    source_ids = torch.randint(config.source_vocab_size, (B, S))  # (B, S)
    target_ids = torch.randint(config.target_vocab_size, (B, T))  # (B, T)
    memory = model.encoder(source_ids)  # (B, S, C)
    logits = model(source_ids, target_ids)  # (B, T, Vt)
    assert memory.shape == (B, S, config.d_model)
    assert logits.shape == (B, T, config.target_vocab_size)
    assert model.decoder.lm_head.weight is model.decoder.embeddings.token.table.weight

    # Changing the last target token must not affect earlier predictions.
    changed_target = target_ids.clone()
    changed_target[:, -1] = (target_ids[:, -1] + 1) % config.target_vocab_size
    assert torch.allclose(model(source_ids, changed_target)[:, :-1], logits[:, :-1], atol=1e-5)

    # Changing the last source token must affect even the first prediction.
    changed_source = source_ids.clone()
    changed_source[:, -1] = (source_ids[:, -1] + 1) % config.source_vocab_size
    assert not torch.allclose(model(changed_source, target_ids)[:, 0], logits[:, 0], atol=1e-5)

    print("Step 05: full transformer (encoder + decoder)")
    print(f"  source ids           (B, S)      {tuple(source_ids.shape)}")
    print(f"  encoder output       (B, S, C)   {tuple(memory.shape)}")
    print(f"  target ids           (B, T)      {tuple(target_ids.shape)}")
    print(f"  logits               (B, T, Vt)  {tuple(logits.shape)}")
    print(f"  encoder parameters               {sum(p.numel() for p in model.encoder.parameters()):,}")
    print(f"  decoder parameters               {sum(p.numel() for p in model.decoder.parameters()):,}")
    print(f"  total parameters                 {sum(p.numel() for p in model.parameters()):,}")
    print("  all checks passed")


if __name__ == "__main__":
    self_test()
