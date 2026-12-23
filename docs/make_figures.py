"""Redraws every image in docs/images. Run: python docs/make_figures.py
Needs numpy and matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent / "images"
INK, MUTED, LINE = "#191919", "#666666", "#c8c8c8"
BLUE, ORANGE = "#257de0", "#f47230"
TOKEN_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TOKENS = ["the", "cat", "sat", "down"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#efefef", "#257de0"])
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": LINE, "axes.titlesize": 12, "axes.titleweight": "bold"})


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", face="#ffffff", edge=LINE, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=face, ec=edge,
                                lw=1.6, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center", weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.15, sub, ha="center", va="center", size=9.5, color=MUTED)


def arrow(ax, a, b, colour=MUTED, style="-|>", **kw):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle=style, color=colour, lw=1.5, shrinkA=0, shrinkB=0, **kw))


def gpt_map():
    fig, ax = canvas(11, 8.2)
    have, todo = dict(face="#e3effd", edge=BLUE), dict(dashed=True, edge="#8a8a8a")
    ax.text(2.2, 7.95, "The whole model", ha="center", size=14, weight="bold")
    rows = [("Text", '"the cat sat down"', {}), ("Tokenizer", "text to integer ids", todo),
            ("Token embedding", "id to vector of size d_model", todo),
            ("Add positional encoding", "tells the model the order", have),
            ("Transformer block × N", "opened up on the right", todo),
            ("Final layer norm + linear", "one score per possible token", todo),
            ("Next-token probabilities", "softmax, then pick one", todo)]
    ys = [6.95 - i * 1.07 for i in range(len(rows))]
    for y, (t, s, st) in zip(ys, rows):
        box(ax, 0.4, y, 3.6, 0.75, t, s, **st)
    for y in ys[:-1]:
        arrow(ax, (2.2, y), (2.2, y - 0.32))
    # block detail
    ax.add_patch(FancyBboxPatch((5.4, 0.55), 5.2, 7.1, boxstyle="round,pad=0,rounding_size=0.15", fc="#fafafa", ec=LINE))
    ax.text(8, 7.95, "Inside one transformer block", ha="center", size=14, weight="bold")
    by = ys[4]
    ax.plot([4.0, 5.4], [by + 0.75, 7.5], color=LINE, lw=1)
    ax.plot([4.0, 5.4], [by, 0.7], color=LINE, lw=1)
    items = [(6.05, "Layer norm", "keeps values in a steady range", todo),
             (4.95, "Masked multi-head attention", "tokens look at earlier tokens", have),
             (3.0, "Layer norm", "", todo), (1.9, "Feed-forward network", "each token thinks alone", todo)]
    for y, t, s, st in items:
        box(ax, 6.3, y, 3.4, 0.75, t, s, **st)
    cx = 8.0
    for y in (4.25, 1.2):
        ax.add_patch(plt.Circle((cx, y), 0.2, fc="white", ec=INK, lw=1.4))
        ax.text(cx, y - 0.01, "+", ha="center", va="center", size=14)
    for a, b in [(7.45, 6.8), (6.05, 5.7), (4.95, 4.45), (4.05, 3.75), (3.0, 2.65), (1.9, 1.4), (1.0, 0.65)]:
        arrow(ax, (cx, a), (cx, b))
    for top, plus in ((7.15, 4.25), (3.9, 1.2)):
        ax.plot([cx, 10.05, 10.05], [top, top, plus], color=ORANGE, lw=1.8)
        arrow(ax, (10.05, plus), (cx + 0.2, plus), ORANGE)
    ax.text(10.18, 5.7, "residual: skip around", rotation=270, va="center", size=9.5, color=MUTED)
    ax.text(10.18, 2.55, "residual: skip around", rotation=270, va="center", size=9.5, color=MUTED)
    box(ax, 0.4, -0.35, 0.4, 0.25, "", **have); ax.text(0.95, -0.23, "also explored in the notebooks", va="center", size=10)
    box(ax, 3.4, -0.35, 0.4, 0.25, "", **todo); ax.text(3.95, -0.23, "only in tinygpt/", va="center", size=10)
    ax.set_ylim(-0.5, 8.3)
    save(fig, "01-gpt-map.png")


def attention_steps():
    rng = np.random.default_rng(3)
    q, k = rng.normal(size=(4, 8)), rng.normal(size=(4, 8))
    raw = q @ k.T
    scaled = raw / np.sqrt(8)
    masked = np.where(np.tril(np.ones((4, 4))) == 1, scaled, -np.inf)
    att = softmax(masked)
    print("scaled\n", scaled.round(2), "\nweights\n", att.round(2))
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.1))
    titles = ["1. Scores: q · k", "2. Divide by √d_k", "3. Hide the future", "4. Softmax: weights"]
    for n, (ax, m, t) in enumerate(zip(axes, (raw, scaled, masked, att), titles)):
        lim = np.abs(raw).max()
        ax.imshow(np.where(np.isinf(m), np.nan, m), cmap=SEQ if n == 3 else DIV,
                  vmin=0 if n == 3 else -lim, vmax=1 if n == 3 else lim)
        for i in range(4):
            for j in range(4):
                hidden = np.isinf(masked[i, j]) and n >= 2
                strong = (m[i, j] > 0.6) if n == 3 else (not np.isinf(m[i, j]) and abs(m[i, j]) > 0.6 * lim)
                ax.text(j, i, ("−∞" if n == 2 else "0") if hidden else f"{m[i, j]:.2f}".replace("-", "−"),
                        ha="center", va="center", color=MUTED if hidden else "white" if strong else INK)
        ax.set_title(t, pad=10)
        ax.set_xticks(range(4), TOKENS); ax.set_yticks(range(4), TOKENS)
        ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("token being looked at")
    axes[0].set_ylabel("token doing the looking")
    axes[3].text(3.65, 1.5, "each row adds up to 1", rotation=270, va="center", size=10, color=MUTED)
    fig.tight_layout(w_pad=2)
    save(fig, "02-attention-steps.png")


def why_scale():
    rng = np.random.default_rng(0)
    dims = [2, 4, 8, 16, 32, 64, 128, 256, 512]
    raw, sc = [], []
    for d in dims:
        s = np.einsum("bd,bkd->bk", rng.normal(size=(2000, d)), rng.normal(size=(2000, 8, d)))
        raw.append(softmax(s).max(-1).mean()); sc.append(softmax(s / np.sqrt(d)).max(-1).mean())
    print("largest weight", dict(zip(dims, zip(np.round(raw, 2), np.round(sc, 2)))))
    fig, ax = plt.subplots(figsize=(8, 4))
    for y, c, lab in ((raw, ORANGE, "without scaling"), (sc, BLUE, "divided by √d_k")):
        ax.plot(dims, y, color=c, lw=2, marker="o", ms=6)
        ax.text(570, y[-1], f"{lab}: {y[-1]:.2f}", va="center")
    ax.axhline(1 / 8, color=MUTED, lw=1, ls=":"); ax.text(2, 0.14, "perfectly even attention (1/8)", size=9.5, color=MUTED)
    ax.set_xscale("log", base=2); ax.set_xticks(dims, dims); ax.set_ylim(0, 1)
    ax.set_xlabel("d_k (size of each query and key)"); ax.set_ylabel("average largest weight")
    ax.set_title("Without scaling, one token grabs nearly all the attention", loc="left", pad=12)
    ax.grid(axis="y", color="#ececec"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "03-why-scale.png")


def multi_head_shapes():
    fig, ax = canvas(13.4, 4.4)
    top = [("x", "[1, 4, 512]"), ("one linear layer", "[1, 4, 1536]"), ("split into 8 heads", "[1, 4, 8, 192]"),
           ("swap heads and tokens", "[1, 8, 4, 192]")]
    bottom = [("q, k, v", "each [1, 8, 4, 64]"), ("attention in each head", "[1, 8, 4, 64]"),
              ("swap back", "[1, 4, 8, 64]"), ("join heads", "[1, 4, 512]"), ("final linear", "[1, 4, 512]")]
    for i, (t, s) in enumerate(top):
        box(ax, 0.2 + i * 3.3, 3.2, 2.9, 0.85, t, s)
        if i: arrow(ax, (i * 3.3 - 0.2, 3.62), (0.2 + i * 3.3, 3.62))
    for i, (t, s) in enumerate(bottom):
        hot = i == 2
        box(ax, 0.2 + i * 2.65, 1.2, 2.3, 0.85, t, s, face="#fdeade" if hot else "#ffffff", edge=ORANGE if hot else LINE)
        if i: arrow(ax, (0.2 + i * 2.65 - 0.35, 1.62), (0.2 + i * 2.65, 1.62))
    ax.plot([11.55, 11.55, 1.35], [3.2, 2.62, 2.62], color=MUTED, lw=1.5); arrow(ax, (1.35, 2.62), (1.35, 2.05))
    ax.text(6.4, 2.72, "chunk the last dimension into 3", ha="center", size=10, color=MUTED)
    ax.text(6.65, 0.78, "this step is missing from the notebook", ha="center", size=10)
    ax.text(0.2, 0.2, "Shapes read [batch, tokens, features], or [batch, heads, tokens, features] once the heads are split and swapped.",
            size=10, color=MUTED)
    save(fig, "04-multi-head-shapes.png")


def join_heads():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    lab = np.array([[(h, t) for t in range(4)] for h in range(8)])
    wrong, right = lab.reshape(4, 8, 2), lab.transpose(1, 0, 2).reshape(4, 8, 2)
    for ax, g, t in zip(axes, (wrong, right), ("✗  reshape only: tokens are mixed", "✓  swap back, then reshape: tokens stay whole")):
        for r in range(4):
            for c in range(8):
                h, tok = g[r, c]
                ax.add_patch(FancyBboxPatch((c + .04, 3 - r + .06), .92, .86, boxstyle="round,pad=0,rounding_size=0.06",
                                            fc=TOKEN_COLOURS[tok], ec="none", alpha=.5))
                ax.text(c + .5, 3 - r + .6, TOKENS[tok], ha="center", va="center", size=10.5, weight="bold")
                ax.text(c + .5, 3 - r + .28, f"head {h + 1}", ha="center", va="center", size=8.5)
            ax.text(-.12, 3 - r + .5, f"output for\n“{TOKENS[r]}”", ha="right", va="center", size=9.5, color=MUTED)
        ax.set(xlim=(-1.2, 8), ylim=(-.1, 4.1)); ax.axis("off"); ax.set_title(t, pad=8)
    fig.tight_layout(w_pad=1)
    save(fig, "05-join-heads.png")


def positional():
    n, d = 50, 32
    a = np.arange(n)[:, None] / 10000 ** (np.arange(0, d, 2) / d)
    block, inter = np.concatenate([np.sin(a), np.cos(a)], 1), np.stack([np.sin(a), np.cos(a)], 2).reshape(n, d)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout="constrained")
    for ax, m, t in zip(axes, (block, inter), ("stack(dim=1): all sines, then all cosines", "stack(dim=2): sine and cosine alternate")):
        im = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_title(t, pad=10); ax.set_xlabel("dimension i"); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
    axes[0].set_ylabel("position in the sentence")
    cb = fig.colorbar(im, ax=axes, ticks=[-1, 0, 1], shrink=.8, label="value"); cb.outline.set_visible(False)
    save(fig, "06-positional-encoding.png")


HAVE, PLAIN = dict(face="#e3effd", edge=BLUE), {}
WARM = dict(face="#fdeade", edge=ORANGE)


def embeddings_flow():
    fig, ax = canvas(13.6, 2.3)
    rows = [("ids", "(B, T)", PLAIN), ("look up in table", "(B, T, C)", HAVE), ("multiply by √C", "(B, T, C)", PLAIN),
            ("add position", "(B, T, C)", WARM), ("dropout", "(B, T, C)", PLAIN)]
    for i, (t, s, st) in enumerate(rows):
        x = 0.2 + i * 2.7
        box(ax, x, 1.1, 2.3, 0.85, t, s, **st)
        if i:
            arrow(ax, (x - 0.4, 1.52), (x, 1.52))
    ax.text(4.05, 0.72, "V × C learned numbers", ha="center", size=10, color=MUTED)
    ax.text(9.45, 0.72, "fixed sines and cosines", ha="center", size=10, color=MUTED)
    save(fig, "07-embeddings.png")


def attention_masks():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
    src = ["le", "chat", "s'assit"]
    kinds = [("Encoder self-attention", np.ones((4, 4)), TOKENS, "every token sees every token"),
             ("Decoder self-attention", np.tril(np.ones((4, 4))), TOKENS, "only itself and earlier tokens"),
             ("Cross-attention", np.ones((4, 3)), src, "target tokens see the whole source")]
    for ax, (title, m, cols, note) in zip(axes, kinds):
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                on = m[i, j] == 1
                ax.add_patch(plt.Rectangle((j + .04, i + .04), .92, .92, fc="#9dc8f7" if on else "#f3f3f3"))
                ax.text(j + .5, i + .5, "✓" if on else "−∞", ha="center", va="center", color=INK if on else MUTED)
        pad = (4 - len(cols)) / 2  # centre the narrower cross-attention grid
        ax.set(xlim=(-pad, len(cols) + pad), ylim=(4, 0), aspect="equal")
        ax.set_xticks(np.arange(len(cols)) + .5, cols); ax.set_yticks(np.arange(4) + .5, TOKENS)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, pad=10); ax.set_xlabel(note)
    axes[0].set_ylabel("token doing the looking")
    fig.tight_layout(w_pad=2)
    save(fig, "08-attention-masks.png")


def draw_block(ax, x0, top, parts, shape, w=3.4):
    """Draw pre-norm sublayers downwards. parts: (title, subtitle, style, side input label or None)."""
    cx, side = x0 + w / 2, x0 + w + 0.45
    ax.text(cx, top + 0.12, f"x  {shape}", ha="center", size=10, color=MUTED)
    y = top
    for title, sub, style, extra in parts:
        ax.plot([cx, side, side], [y - 0.2, y - 0.2, y - 2.65], color=ORANGE, lw=1.8)
        arrow(ax, (cx, y), (cx, y - 0.45))
        box(ax, x0, y - 0.95, w, 0.5, "LayerNorm")
        arrow(ax, (cx, y - 0.95), (cx, y - 1.25))
        box(ax, x0, y - 2.05, w, 0.8, title, sub, **style)
        arrow(ax, (cx, y - 2.05), (cx, y - 2.45))
        ax.add_patch(plt.Circle((cx, y - 2.65), 0.2, fc="white", ec=INK, lw=1.4))
        ax.text(cx, y - 2.66, "+", ha="center", va="center", size=14)
        arrow(ax, (side, y - 2.65), (cx + 0.2, y - 2.65), ORANGE)
        if extra:
            ax.text(x0 - 1.0, y - 1.65, extra, ha="center", va="center", size=10, color=MUTED)
            arrow(ax, (x0 - 0.45, y - 1.65), (x0, y - 1.65))
        y -= 2.85
    arrow(ax, (cx, y), (cx, y - 0.4))
    ax.text(cx, y - 0.62, f"output  {shape}", ha="center", size=10, color=MUTED)


FFN = ("Feed-forward", "C → F → C, with GELU", PLAIN, None)


def encoder_block():
    fig, ax = canvas(5, 7.2)
    draw_block(ax, 0.4, 6.7, [("Multi-head self-attention", "no mask: looks both ways", HAVE, None), FFN], "(B, S, C)")
    save(fig, "09-encoder-block.png")


def decoder_blocks():
    fig, ax = canvas(12, 10.6)
    causal = ("Causal self-attention", "looks at earlier tokens only", HAVE, None)
    ax.text(2.1, 10.3, "DecoderBlock (step 06)", ha="center", size=13, weight="bold")
    draw_block(ax, 0.4, 9.6, [causal, FFN], "(B, T, C)")
    ax.text(9.2, 10.3, "CrossAttentionDecoderBlock (step 05)", ha="center", size=13, weight="bold")
    draw_block(ax, 7.5, 9.6, [causal, ("Cross-attention", "q from x, k and v from memory", WARM, "memory\n(B, S, C)"), FFN],
               "(B, T, C)")
    save(fig, "10-decoder-blocks.png")


def column(ax, x, top, rows, w=3.6):
    y = top
    for i, (t, s, st) in enumerate(rows):
        box(ax, x, y - 0.75, w, 0.75, t, s, **st)
        if i < len(rows) - 1:
            arrow(ax, (x + w / 2, y - 0.75), (x + w / 2, y - 1.1))
        y -= 1.1


def full_transformer():
    fig, ax = canvas(10, 6.6)
    ax.text(2.2, 6.3, "Encoder", ha="center", size=13, weight="bold")
    ax.text(7.8, 6.3, "Decoder", ha="center", size=13, weight="bold")
    column(ax, 0.4, 6.0, [("Source ids", "(B, S)", PLAIN), ("Embeddings", "(B, S, C)", PLAIN),
                          ("Encoder block × N", "(B, S, C)", HAVE), ("LayerNorm: memory", "(B, S, C)", PLAIN)])
    column(ax, 6.0, 6.0, [("Target ids", "(B, T)", PLAIN), ("Embeddings", "(B, T, C)", PLAIN),
                          ("Decoder block × N", "with cross-attention (B, T, C)", WARM), ("LayerNorm", "(B, T, C)", PLAIN),
                          ("Linear, tied to embeddings", "logits (B, T, Vt)", PLAIN)])
    ax.plot([4.0, 5.0, 5.0], [2.325, 2.325, 3.425], color=ORANGE, lw=1.8)
    arrow(ax, (5.0, 3.425), (6.0, 3.425), ORANGE)
    ax.text(2.2, 1.65, "read by every decoder block", ha="center", size=10, color=MUTED)
    save(fig, "11-full-transformer.png")


def tinygpt():
    fig, ax = canvas(9.6, 7.6)
    column(ax, 0.4, 7.3, [("Token ids", "(B, T)", PLAIN), ("Embeddings", "(B, T, C)", PLAIN),
                          ("Decoder block × N", "(B, T, C)", HAVE), ("LayerNorm", "(B, T, C)", PLAIN),
                          ("Linear, tied to embeddings", "logits (B, T, V)", PLAIN)])
    ax.text(7.2, 7.05, "Generating, one token at a time", ha="center", size=12, weight="bold")
    side = [("Take the last position", "(B, V)", 2.15), ("Temperature, top-k, softmax", "(B, V)", 3.45),
            ("Sample one id", "(B, 1)", 4.75)]
    for t, s, y in side:
        box(ax, 5.6, y, 3.2, 0.8, t, s, **WARM)
    arrow(ax, (4.0, 2.525), (5.6, 2.525))
    arrow(ax, (7.2, 2.95), (7.2, 3.45)); arrow(ax, (7.2, 4.25), (7.2, 4.75))
    ax.plot([7.2, 7.2], [5.55, 6.3], color=ORANGE, lw=1.8)
    ax.plot([7.2, 4.7, 4.7], [6.3, 6.3, 6.925], color=ORANGE, lw=1.8)
    arrow(ax, (4.7, 6.925), (4.0, 6.925), ORANGE)
    ax.text(7.35, 5.95, "add to the end, repeat", va="center", size=10, color=MUTED)
    ax.set_ylim(1.9, 7.5)
    save(fig, "12-tinygpt.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (gpt_map, attention_steps, why_scale, multi_head_shapes, join_heads, positional,
              embeddings_flow, attention_masks, encoder_block, decoder_blocks, full_transformer, tinygpt):
        f()
