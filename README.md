# base_gpt_model_step_by_step_learning

Building a small GPT from scratch in PyTorch, one piece at a time, to understand what every part does. Each piece starts as a notebook with small tensors you can print and check.

**Start here:** read [the whole model](#the-whole-model), then work through [step 1](docs/step-1-multi-head-attention.md).

- [Set up](#set-up)
- [Progress](#progress)
- [The whole model](#the-whole-model)
- [Part 1: self-attention](#part-1-self-attention)
- [Part 2: multi-head attention](#part-2-multi-head-attention)
- [Part 3: positional encoding](#part-3-positional-encoding)
- [Part 4: the transformer block](#part-4-the-transformer-block)
- [Part 5: the full GPT](#part-5-the-full-gpt)
- [Part 6: training and generating text](#part-6-training-and-generating-text)
- [Design choices](#design-choices)

## Set up

```bash
git clone https://github.com/Vishva2003/base_gpt_model_step_by_step_learning.git
cd base_gpt_model_step_by_step_learning
pip install numpy torch jupyter
jupyter notebook
```

Open the notebooks in this order: `self_attention_machanism.ipynb`, `Multihead_attention.ipynb`, `positional_encoding.ipynb`. The notebooks so far run on an ordinary CPU.

## Progress

| Step | What gets built | Status |
|---|---|---|
| 1 | Correct, reusable multi-head attention and positional encoding | Notebooks started, [two fixes to make](docs/step-1-multi-head-attention.md) |
| 2 | Transformer block | Not started |
| 3 | Full GPT model | Not started |
| 4 | Training and text generation | Not started |

## The whole model

A GPT does one job: **given some tokens, predict the next one.** To write a paragraph, it predicts one token, adds it to the input, and repeats. A token is a small piece of text. It could be a word, part of a word, or a single character. The examples here use whole words because they are easier to follow.

![Map of the whole GPT model, with one transformer block opened up](docs/images/01-gpt-map.png)

Follow the left side from top to bottom:

1. **Tokenizer.** Turns text into integer ids, because a network works on numbers.
2. **Token embedding.** Swaps each id for a vector of `d_model` learned numbers. This vector is the model's working description of the token.
3. **Positional encoding.** Adds information about where each token sits.
4. **Transformer blocks.** Each block lets tokens share information, then processes each token separately. Stacking blocks builds up richer descriptions.
5. **Final layer norm and linear layer.** Turn each token's vector into one score for every token in the vocabulary.
6. **Softmax.** Turns those scores into probabilities.

The main tensor has the shape `[batch, tokens, d_model]`, and every block returns the same shape it received. That is why blocks can be stacked.

## Part 1: self-attention

Notebook: [`self_attention_machanism.ipynb`](self_attention_machanism.ipynb)

### The problem it solves

Take "the cat sat down". On its own, the vector for "sat" says nothing about *who* sat. Self-attention lets "sat" collect information from the other tokens, so its new vector can mean "sat, and it was the cat".

### Queries, keys and values

Each token produces three vectors:

| Vector | The question it answers |
|---|---|
| Query, `q` | What am I looking for? |
| Key, `k` | What do I have to offer? |
| Value, `v` | What do I hand over if you pick me? |

Think of a library. Your query is what you want to know, the keys are the titles on the spines, and the values are what is inside the books. You compare your query with every title, then read most from the books that match best.

In a real model, `q`, `k` and `v` come from the token's vector through learned linear layers. The NumPy notebook uses random numbers in their place so you can focus on the arithmetic.

### The formula

$$\text{attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \text{mask}\right)V$$

### What happens, step by step

![Four grids showing scores, scaled scores, masked scores and attention weights](docs/images/02-attention-steps.png)

These are real results of the formula, using random `q` and `k` vectors with `d_k = 8`. The model is untrained, so the pattern has no meaning yet. Look at how each grid turns into the next.

**1. Scores: `q @ k.T`.** Every query is compared with every key using a dot product. The larger the result, the better the match. Four tokens give a 4 × 4 grid: each row is the token doing the looking, and each column is the token being looked at.

**2. Divide by √d_k.** This keeps the scores at a sensible size. If `q` and `k` contain independent random values with variance 1, their dot product has variance `d_k`, so scores grow as vectors get longer. Dividing by `√d_k` brings the variance back to about 1.

It matters because softmax turns large scores into a near winner-takes-all result:

![Line chart: without scaling the largest attention weight rises to 0.95, with scaling it stays at 0.36](docs/images/03-why-scale.png)

Each point averages 2,000 random queries, each looking at 8 random keys. When one weight is close to 1 and the rest are close to 0, the gradients through softmax almost vanish and the model learns very slowly.

**3. Hide the future.** A GPT learns by predicting the next token. If "cat" could look at "sat" during training, it would simply copy the answer. So every score to the right of the diagonal becomes `-inf`.

Why `-inf` and not `0`? Softmax computes `exp(score)`, and `exp(0) = 1`, so a score of 0 would still get attention. `exp(-inf) = 0`, so the hidden tokens get exactly none.

**4. Softmax.** Each row becomes positive weights that add up to 1. In the grid, "cat" puts 0.68 of its attention on "the" and 0.32 on itself. "the" is first, so it can only look at itself. (Rows may be off by 0.01 because the numbers shown are rounded.)

**5. Multiply by the values.** Each token's new vector is a weighted average of the values:

```text
new vector for "cat" = 0.68 × value("the") + 0.32 × value("cat")
```

A useful check: the first token can only look at itself, so the first row of `new_v` must equal the first row of `v`. You can see that in the notebook output.

## Part 2: multi-head attention

Notebook: [`Multihead_attention.ipynb`](Multihead_attention.ipynb)

### Why use several heads

One attention grid gives each token only one way to spread its attention. But "sat" may want to know who sat, where they sat, and when. Multi-head attention runs several smaller attentions side by side, each with its own `q`, `k` and `v`. Nobody assigns jobs to the heads. Any specialisation comes from training.

The heads share the width. With `d_model = 512` and 8 heads, each head works with 512 / 8 = 64 numbers, so the total cost is close to that of one full-width head.

### Following the shapes

Most mistakes here are shape mistakes, so trace this with the notebook open:

![Flow of tensor shapes through multi-head attention](docs/images/04-multi-head-shapes.png)

- **One linear layer, three times as wide.** `512 → 1536` makes `q`, `k` and `v` in one go, which is the same as three separate `512 → 512` layers.
- **Split into heads.** The 1536 numbers become 8 groups of 192.
- **Swap heads and tokens.** `matmul` works on the last two dimensions and treats the others as batches. With `[batch, heads, tokens, features]`, one call runs all 8 heads at once.
- **Chunk.** Each group of 192 splits into `q`, `k` and `v` of 64 each.
- **Attention.** Exactly Part 1, in every head.
- **Swap back, then join.** Put tokens before heads again, then glue each token's 8 pieces into 512 numbers.
- **Final linear layer.** Until now the heads have not exchanged anything. This layer mixes their findings.

### Why the swap back matters

`reshape` does not know what your dimensions mean. It reads numbers in memory order and cuts them into new rows. After attention, memory holds all of head 1's tokens, then all of head 2's, and so on. Reshape at that point and each output row gets pieces of every token:

![Joining heads without swapping back mixes tokens; swapping back first keeps them whole](docs/images/05-join-heads.png)

The shape is `[1, 4, 512]` in both cases, so **there is no error message**. But on the left, the output for "the" contains pieces of "down", a token it should never see. The mask did its job, and then the reshape undid it.

The notebook currently does the version on the left. Fixing it is the main task of [step 1](docs/step-1-multi-head-attention.md).

## Part 3: positional encoding

Notebook: [`positional_encoding.ipynb`](positional_encoding.ipynb)

### The problem it solves

Attention compares contents and has no built-in sense of position. Without a mask, shuffling the input tokens would just shuffle the outputs in the same way. "The dog bit the man" and "the man bit the dog" would give each word the same vector. The causal mask gives a weak hint about order, but the model needs a clear one. So we add a different pattern of numbers to each position.

### The formula

For position `pos` and an even dimension index `i`:

$$PE_{(pos,\ i)} = \sin\left(\frac{pos}{10000^{i/d_{model}}}\right) \qquad PE_{(pos,\ i+1)} = \cos\left(\frac{pos}{10000^{i/d_{model}}}\right)$$

"Even" and "odd" refer to the **dimension** `i`, not the position. Every position uses both sine and cosine.

### How to read it

Think of a clock. The second hand moves fast, the hour hand moves slowly, and together they pin down the time. Here, low dimensions change quickly from one position to the next and high dimensions change slowly. Together they give each position its own pattern.

![Two heatmaps comparing the current sine and cosine order with the original order](docs/images/06-positional-encoding.png)

Each row is the vector for one position. The notebook produces the layout on the left. The original Transformer paper alternates them, as on the right. Both hold the same numbers in a different column order, so the left one can still work. Matching the formula makes your results easier to compare with other code.

The encoding is **added** to the token embedding, `x = x + PE`, so the shape stays `[batch, tokens, d_model]`.

## Part 4: the transformer block

*To be built in step 2.* The right side of the [map](#the-whole-model) shows one block. In code it comes down to two lines:

```python
x = x + attention(norm1(x))
x = x + feed_forward(norm2(x))
```

- **Attention** is where tokens share information.
- **Feed-forward network** is two linear layers with a non-linear function between them, applied to each token separately. It usually widens the vector to 4 × `d_model` and then shrinks it back. Attention gathers information, and this part works on it.
- **Layer norm** rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift. This keeps values steady through many layers.
- **Residual connections** are the `x +` parts. Each layer adds a change to its input and does not replace it. Gradients also get a direct route back to the early layers, which makes deep stacks trainable.

## Part 5: the full GPT

*To be built in step 3.* This connects everything on the left side of the map:

```text
ids               [batch, tokens]
token embedding   [batch, tokens, d_model]
+ position        [batch, tokens, d_model]
N blocks          [batch, tokens, d_model]
final norm        [batch, tokens, d_model]
linear layer      [batch, tokens, vocab_size]
```

The final scores are called **logits**. There is one row for each input position, and each row predicts the token that comes *after* that position. One sequence of 128 tokens therefore gives 128 training examples.

## Part 6: training and generating text

*To be built in step 4.*

**Training.** The target is the input moved along by one:

```text
input    the   cat   sat
target   cat   sat   down
```

1. Run a batch through the model to get logits.
2. Measure the error with cross-entropy: `-log(probability given to the correct token)`.
3. Call `loss.backward()` to find how each weight affected the error.
4. Let the optimizer move each weight a little.
5. Repeat.

There is a handy check before training. An untrained model should guess about evenly, so the first loss should be near `ln(vocab_size)`. With 65 characters, that is about 4.17. A very different number usually points to a bug.

**Generating.** Feed in a prompt, take the logits for the last position, turn them into probabilities, pick a token, add it to the input, and repeat. A **temperature** divides the logits first: below 1 makes the text safer and more repetitive, and above 1 makes it more varied and more error-prone.

## Design choices

These are the proposed choices for the steps still to come. All can be changed later.

| Choice | Why | What it costs |
|---|---|---|
| Character-level tokenizer | A few lines of code and a tiny vocabulary | Must learn spelling, and sequences are longer |
| Tiny Shakespeare dataset | About 1 MB, so experiments are quick | Text sounds like Shakespeare and often makes little sense |
| Layer norm *before* each layer | Easier to train, and used by GPT-2 | Differs from the original 2017 Transformer diagram |
| Sine and cosine positions | Already in your notebook, with nothing to learn | GPT-2 uses learned positions, a good experiment for later |
| 4 blocks, 4 heads, `d_model = 128`, 128-token context | About 0.8 million parameters, small enough to experiment with | Far too small for general knowledge or conversation |

## Images

All images are drawn by [`docs/make_figures.py`](docs/make_figures.py). To redraw them, run `pip install matplotlib`, then `python docs/make_figures.py`.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), the original Transformer paper
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), the GPT-2 paper

## License

[MIT](LICENSE)
