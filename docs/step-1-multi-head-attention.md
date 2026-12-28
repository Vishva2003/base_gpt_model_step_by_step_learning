# Practice: fix the original attention notebooks

This is an optional exercise where you write the code. The finished versions are in [`tinygpt/02_attention`](../tinygpt/02_attention/model.py) and [`tinygpt/01_embeddings`](../tinygpt/01_embeddings/model.py), and the notebooks now explain them too, so avoid opening those until you have tried.

**Start from the original notebooks,** which still contain the mistakes: [`Multihead_attention.ipynb`](https://github.com/Vishva2003/base_gpt_model_step_by_step_learning/blob/e16a8a393e5990788f84de6334863d2b8151aba8/Multihead_attention.ipynb), [`positional_encoding.ipynb`](https://github.com/Vishva2003/base_gpt_model_step_by_step_learning/blob/e16a8a393e5990788f84de6334863d2b8151aba8/positional_encoding.ipynb) and [`self_attention_machanism.ipynb`](https://github.com/Vishva2003/base_gpt_model_step_by_step_learning/blob/e16a8a393e5990788f84de6334863d2b8151aba8/self_attention_machanism.ipynb). Download them into a separate folder, so that they do not replace the new ones.

Each task explains the goal and gives you a check to run. Try it before you open the hints.

By the end you will have:

- multi-head attention that never leaks future tokens
- your own `MultiHeadAttention` class
- positional encoding that matches the formula and is added to its input

Background: [Lecture 4](../README.md#lecture-4-many-heads) and [Lecture 2](../README.md#lecture-2-giving-the-model-a-sense-of-order) of the README.

## Task 1: see the leak for yourself

Work in the original `Multihead_attention.ipynb`. Run every cell, then add this one at the end:

```python
labels = torch.arange(seq_length).reshape(1, 1, seq_length, 1)
labels = labels.expand(batch_size, num_head, seq_length, head_dim)   # same shape as the attention output
joined = labels.reshape(batch_size, seq_length, num_head * head_dim)

for t in range(seq_length):
    print(f"output row {t} contains tokens", joined[0, t].unique().tolist())
```

Every number in `labels` is the index of the token it belongs to. The cell joins the heads the same way your notebook does.

**Before you run it, predict:** what should row 0 contain, and what will it contain?

<details>
<summary>What you should see</summary>

Every row prints `[0, 1, 2, 3]`. Row 0 should contain only token 0. The [diagram in the README](../README.md#why-the-swap-back-matters) shows why.
</details>

## Task 2: fix the join

Change how `value` is joined so that row 0 holds only token 0, row 1 only token 1, and so on. Try it on `labels` first, then make the same change to `value`.

<details>
<summary>Hint 1</summary>

The shape is `[batch, heads, tokens, head_dim]`. For `reshape` to join a token's heads, which two dimensions must sit next to each other at the end?
</details>

<details>
<summary>Hint 2</summary>

You already did this swap once, in the opposite direction, with `permute(0, 2, 1, 3)`. Swapping the same two dimensions again undoes it.
</details>

<details>
<summary>Answer</summary>

```python
value = value.permute(0, 2, 1, 3).reshape(batch_size, seq_length, num_head * head_dim)
```

If you use `.view()` in place of `.reshape()`, PyTorch raises an error after `permute`, because the numbers are no longer in one continuous run in memory. `.reshape()` copies them when it needs to.
</details>

## Task 3: remove the hidden global

Your `multihead_attention(q, k, v, mask)` function uses `d_k`, which is defined in a different cell. If you later call it with another head size, it will silently use the old value. Make the function work out `d_k` from its own inputs. The `scaled_values` function in the original NumPy notebook has the same problem.

<details>
<summary>Hint</summary>

You already wrote the line you need, in the cell that first computes `scaled`. It belongs inside the function.
</details>

## Task 4: write the class

Put the pieces into one module. Start from this outline:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        # 1. Check that d_model divides evenly by num_heads
        # 2. Store num_heads and head_dim
        # 3. Create the qkv layer and the final linear layer

    def forward(self, x):
        batch, tokens, d_model = x.shape
        # 1. Make q, k and v, and split them into heads
        # 2. Build the causal mask for this number of tokens
        # 3. Run attention
        # 4. Swap back, join, and apply the final linear layer
        # Return a tensor of shape [batch, tokens, d_model]
```

Three questions to think about as you write:

1. Why must the layers be created in `__init__` and not in `forward`?
2. Why read `batch` and `tokens` from `x.shape` when the notebook has them as fixed variables?
3. The mask only needs the shape `[tokens, tokens]`. How can it still be added to scores of shape `[batch, heads, tokens, tokens]`?

<details>
<summary>Answers to the questions</summary>

1. Layers hold the learned weights. If `forward` created them, you would get new random weights on every call and nothing would be learned.
2. The batch size and sequence length change between training and generating. Only `d_model` and the number of heads are fixed.
3. Broadcasting. PyTorch lines shapes up from the right and repeats the mask over the missing batch and head dimensions.
</details>

<details>
<summary>Hint for the mask</summary>

```python
mask = torch.triu(torch.full((tokens, tokens), float("-inf"), device=x.device), diagonal=1)
```

`device=x.device` keeps the mask on the same device as the input, so the class also works on a GPU.
</details>

### Check it

```python
torch.manual_seed(0)
mha = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(2, 4, 512)
out = mha(x)

assert out.shape == x.shape, "the output must have the same shape as the input"

# Change only the last token. Earlier outputs must not move.
changed = x.clone()
changed[:, -1] = torch.randn(2, 512)
diff = (mha(changed) - out).abs().amax(dim=(0, 2))
print("largest change per position:", diff.tolist())
assert diff[:-1].max() < 1e-5, "an earlier token can see the future"
assert diff[-1] > 1e-5, "the last token should react to its own change"

# A different batch size and length must work too.
assert mha(torch.randn(3, 7, 512)).shape == (3, 7, 512)
print("all checks passed")
```

The middle check is the important one, because it tests the property a GPT depends on: **the past must not depend on the future.** With the original join it fails, even though every shape is right. The self-tests in `tinygpt/` use the same idea on the full model.

## Task 5: finish positional encoding

Work in the original `positional_encoding.ipynb`.

1. **Fix the order.** Make sine and cosine alternate: `sin, cos, sin, cos, …`.
2. **Use the input.** `forward` currently returns only the encoding. Make it accept `x` with shape `[batch, tokens, d_model]` and return `x` plus the encoding for the first `tokens` positions.
3. **Compute it once.** The encoding never changes, so build it in `__init__` and save it with `self.register_buffer("pe", ...)`. A buffer moves to the GPU with the model, but the optimizer does not train it.
4. **Correct the notes.** The markdown says "for even pos" and "for odd pos". It should say even and odd **dimension** `i`. The odd exponent also needs brackets: `(i-1)/d_model`.

<details>
<summary>Hint for the order</summary>

`even_PE` and `odd_PE` are both `[positions, d_model/2]`. Stacking on `dim=1` gives `[positions, 2, d_model/2]`, so flattening reads a whole row of sines first. Which `dim` puts each sine right beside its cosine?
</details>

<details>
<summary>Answer for the order</summary>

```python
stacked = torch.stack([even_PE, odd_PE], dim=2)   # [positions, d_model/2, 2]
PE = torch.flatten(stacked, start_dim=1)          # [positions, d_model]
```
</details>

### Check it

```python
pos_enc = PositionalEncoding(max_seq_length=10, d_model=6)
pe = pos_enc(torch.zeros(1, 10, 6))[0]     # adding to zeros leaves only the encoding

assert torch.allclose(pe[0], torch.tensor([0., 1., 0., 1., 0., 1.]))
assert torch.allclose(pe[1], torch.tensor([0.8415, 0.5403, 0.0464, 0.9989, 0.0022, 1.0000]), atol=1e-4)
assert pos_enc(torch.zeros(2, 4, 6)).shape == (2, 4, 6), "shorter inputs must work"
assert len(list(pos_enc.parameters())) == 0, "the encoding should not be trainable"
print("all checks passed")
```

## When you are done

Compare your class with the one in `tinygpt/02_attention/model.py`. Then try to explain these in your own words:

- Why does the wrong join raise no error?
- Why does the mask use `-inf` and not `0`?
- What would go wrong during training if the model could see future tokens?
