"""Step 06: TinyGPT, a decoder-only language model that predicts the next token."""

import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn
import torch.nn.functional as F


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
decoder_step = load_step("04_decoder_block")


@dataclass
class TinyGPTConfig:
    """Hyperparameters for the model."""

    vocab_size: int = 65  # V: number of different tokens
    block_size: int = 128  # longest sequence the model can read at once
    d_model: int = 128  # C: size of each token's vector
    n_head: int = 4  # H: number of heads
    n_layer: int = 4  # number of decoder blocks
    ffn_multiplier: int = 4
    dropout: float = 0.1
    init_std: float = 0.02  # spread of the random starting weights


@dataclass
class DemoConfig:
    """Settings for the short training demo in the self-test."""

    text: str = "the cat sat on the mat. the dog lay on the rug. "
    prompt: str = "the cat"
    block_size: int = 32
    d_model: int = 64
    n_layer: int = 2
    batch_size: int = 16
    steps: int = 150
    learning_rate: float = 3e-3


class TinyGPT(nn.Module):
    """Embeddings, a stack of decoder blocks, a final LayerNorm, and a tied output layer."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = embedding_step.Embeddings(
            embedding_step.EmbeddingConfig(
                vocab_size=config.vocab_size,
                block_size=config.block_size,
                d_model=config.d_model,
                dropout=config.dropout,
            )
        )
        block_config = decoder_step.DecoderConfig(
            config.d_model, config.n_head, config.ffn_multiplier, config.dropout
        )
        self.blocks = nn.ModuleList([decoder_step.DecoderBlock(block_config) for _ in range(config.n_layer)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embeddings.token.table.weight  # weight tying: one shared table
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Start linear and embedding weights small and random, and biases at zero."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score every possible next token, and measure the error if targets are given.

        ids: (B, T)   targets: (B, T), the ids moved along by one
        Returns logits (B, T, V) and the average loss, or None without targets.
        """
        x = self.embeddings(ids)  # (B, T, C)
        for block in self.blocks:
            x = block(x)  # (B, T, C)
        x = self.final_norm(x)  # (B, T, C)
        logits = self.lm_head(x)  # (B, T, V)

        loss = None
        if targets is not None:
            # cross_entropy wants one row per prediction: (B*T, V) and (B*T,)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(
        self, ids: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None
    ) -> torch.Tensor:
        """Add tokens one at a time. (B, T) -> (B, T + max_new_tokens)

        Call model.eval() first, so that dropout is off.
        temperature: below 1 is safer, above 1 is more varied. top_k: only choose from the k best tokens.
        """
        if temperature <= 0:
            raise ValueError("temperature must be above 0; use top_k=1 to always pick the best token")
        for _ in range(max_new_tokens):
            recent_ids = ids[:, -self.config.block_size :]  # (B, at most block_size)
            logits, _ = self(recent_ids)  # (B, T, V)
            logits = logits[:, -1] / temperature  # (B, V): only the last position predicts something new
            if top_k is not None:
                best, _ = torch.topk(logits, min(top_k, logits.size(-1)))  # (B, k)
                logits = logits.masked_fill(logits < best[:, [-1]], float("-inf"))  # (B, V)
            probabilities = F.softmax(logits, dim=-1)  # (B, V)
            next_id = torch.multinomial(probabilities, num_samples=1)  # (B, 1)
            ids = torch.cat([ids, next_id], dim=1)  # (B, T + 1)
        return ids


def training_demo(demo: DemoConfig) -> tuple[float, float, str]:
    """Memorise a short text, to show that the model can learn. Returns first loss, last loss, sample."""
    characters = sorted(set(demo.text))
    char_to_id = {character: i for i, character in enumerate(characters)}
    data = torch.tensor([char_to_id[character] for character in demo.text * 4])  # (N,)

    model = TinyGPT(
        TinyGPTConfig(
            vocab_size=len(characters),
            block_size=demo.block_size,
            d_model=demo.d_model,
            n_layer=demo.n_layer,
            dropout=0.0,  # memorising is the goal here
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=demo.learning_rate)
    losses = []
    for _ in range(demo.steps):
        starts = torch.randint(len(data) - demo.block_size, (demo.batch_size,)).tolist()
        inputs = torch.stack([data[s : s + demo.block_size] for s in starts])  # (B, T)
        targets = torch.stack([data[s + 1 : s + demo.block_size + 1] for s in starts])  # (B, T)
        _, loss = model(inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    prompt = torch.tensor([[char_to_id[character] for character in demo.prompt]])  # (1, T)
    output = model.generate(prompt, max_new_tokens=len(demo.text) - len(demo.prompt), top_k=1)[0]
    return losses[0], losses[-1], "".join(characters[i] for i in output.tolist())


def self_test() -> None:
    """Check shapes, causality and generation, then run the short training demo."""
    torch.manual_seed(0)
    config = TinyGPTConfig()
    model = TinyGPT(config).eval()

    B, T, new_tokens = 2, 16, 5
    ids = torch.randint(config.vocab_size, (B, T))  # (B, T)
    targets = torch.randint(config.vocab_size, (B, T))  # (B, T)
    logits, loss = model(ids, targets)  # (B, T, V), one number
    assert logits.shape == (B, T, config.vocab_size)
    assert model.lm_head.weight is model.embeddings.token.table.weight

    # An untrained model should guess about evenly, which gives a loss near ln(V).
    even_guess = math.log(config.vocab_size)
    assert abs(loss.item() - even_guess) < 0.5

    # Changing the last token must not affect earlier predictions.
    changed = ids.clone()
    changed[:, -1] = (ids[:, -1] + 1) % config.vocab_size
    assert torch.allclose(model(changed)[0][:, :-1], logits[:, :-1], atol=1e-5)

    # Generation must keep the prompt, and must work past block_size.
    generated = model.generate(ids, new_tokens)  # (B, T + new_tokens)
    assert generated.shape == (B, T + new_tokens) and torch.equal(generated[:, :T], ids)
    full = torch.randint(config.vocab_size, (1, config.block_size))
    assert model.generate(full, new_tokens).shape == (1, config.block_size + new_tokens)

    demo = DemoConfig()
    first_loss, last_loss, sample = training_demo(demo)
    assert last_loss < 0.3, f"the model did not learn: loss {last_loss:.2f}"

    print("Step 06: TinyGPT (decoder only)")
    print(f"  ids            (B, T)      {tuple(ids.shape)}")
    print(f"  logits         (B, T, V)   {tuple(logits.shape)}")
    print(f"  generated ids  (B, T + n)  {tuple(generated.shape)}")
    print(f"  parameters                 {sum(p.numel() for p in model.parameters()):,}")
    print(f"  untrained loss             {loss.item():.2f} (an even guess gives {even_guess:.2f})")
    print(f"  training demo              loss {first_loss:.2f} -> {last_loss:.2f} in {demo.steps} steps")
    print(f"  prompt         {demo.prompt!r}")
    print(f"  sample         {sample!r}")
    print("  all checks passed")


if __name__ == "__main__":
    self_test()
