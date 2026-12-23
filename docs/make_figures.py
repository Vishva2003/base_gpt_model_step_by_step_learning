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
    box(ax, 0.4, -0.35, 0.4, 0.25, "", **have); ax.text(0.95, -0.23, "started in a notebook", va="center", size=10)
    box(ax, 3.4, -0.35, 0.4, 0.25, "", **todo); ax.text(3.95, -0.23, "still to build", va="center", size=10)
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
    ax.text(6.65, 0.78, "missing from the first version of the notebook", ha="center", size=10)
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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (gpt_map, attention_steps, why_scale, multi_head_shapes, join_heads, positional):
        f()
