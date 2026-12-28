# TinyGPT: a GPT from first principles

This repository builds a small GPT in PyTorch, one component at a time, until it can learn a text and write it back. This README is written as a course of eight short lectures. Each one takes a single design move, asks what problem forced it, works through the mathematics, and points to the code that does it.

> **How to read this.** Do not accept anything here on authority, including mine. Every claim about the code can be checked by running it. When a lecture asks a question, try to answer before you read on.

**You need:** basic Python, matrix multiplication, and a rough idea of what a gradient is. You do not need a GPU.

## Contents

- [Quick start](#quick-start), with [the notebooks](#the-notebooks)
- [The question behind the whole course](#the-question-behind-the-whole-course)
- [Architecture](#architecture): goals, components, data flow, interfaces
- **The lectures**
  1. [From text to vectors](#lecture-1-from-text-to-vectors)
  2. [Giving the model a sense of order](#lecture-2-giving-the-model-a-sense-of-order)
  3. [Attention](#lecture-3-attention)
  4. [Many heads](#lecture-4-many-heads)
  5. [The block](#lecture-5-the-block)
  6. [The complete GPT](#lecture-6-the-complete-gpt)
  7. [Learning](#lecture-7-learning)
  8. [Writing](#lecture-8-writing)
- [The laboratory: break it and see](#the-laboratory-break-it-and-see)
- [Design review](#design-review): cost, trade-offs, failure modes, limits
- [Tutorial questions](#tutorial-questions)
- [Working on this repository](#working-on-this-repository)
- [Further reading](#further-reading)

## Quick start

You need Python 3.10 or newer.

```bash
git clone https://github.com/Vishva2003/base_gpt_model_step_by_step_learning.git
cd base_gpt_model_step_by_step_learning
pip install torch numpy
cd tinygpt/06_tinygpt_complete
python model.py
```

In a few seconds, on an ordinary CPU, the model checks itself, learns two sentences and writes them back:

```text
  parameters                 801,664
  untrained loss             4.12 (an even guess gives 4.17)
  training demo              loss 2.86 -> 0.08 in 150 steps
  prompt         'the cat'
  sample         'the cat sat on the mat. the dog lay on the rug. '
  all checks passed
```

Your losses may differ slightly. By the end of Lecture 8 you should be able to explain every line of that output.

### The notebooks

Each notebook builds one part in small steps, and ends with a check and a few exercises. Each one runs on its own, on an ordinary CPU, in well under a minute.

| | Notebook | What you build |
|---|---|---|
| 1 | [Token embeddings](token_embeddings.ipynb) | Text into vectors |
| 2 | [Positional encoding](positional_encoding.ipynb) | A pattern that tells the model the order |
| 3 | [Self-attention](self_attention_machanism.ipynb) | Attention by hand, in NumPy |
| 4 | [Multi-head attention](Multihead_attention.ipynb) | Several attentions side by side |
| 5 | [The encoder block](encoder_block.ipynb) | Feed-forward network, LayerNorm and residual connections |
| 6 | [The decoder block](decoder_block.ipynb) | The mask, and cross-attention |
| 7 | [The full transformer](full_transformer.ipynb) (optional) | A model that learns to write words backwards |
| 8 | [The complete TinyGPT](tinygpt_complete.ipynb) | A GPT that you train and let write |

To open them, run `pip install torch numpy matplotlib jupyter`, then `jupyter notebook`.

### Choose your route

| If you want to | Read |
|---|---|
| Understand GPT as quickly as possible | Lectures 1 to 8, with steps 01, 02, 04 and 06 open beside you |
| Understand the original encoder-decoder design as well | The same, plus steps [03](tinygpt/03_encoder_block/README.md) and [05](tinygpt/05_full_transformer/README.md) |
| See how the system fits together | [Architecture](#architecture), then the [design review](#design-review) |
| Learn by running small cells, in simple English | The [eight notebooks](#the-notebooks), in order |
| Practise by writing code | The [attention exercise](docs/step-1-multi-head-attention.md), which has hints and checks |

## The question behind the whole course

A GPT answers one question, over and over: **given these tokens, what comes next?**

A *token* is a small piece of text. It may be a word, part of a word, or a single character. The model does not output a token. It outputs a probability for every token it knows, one is chosen, and the question is asked again with that token added to the end.

Everything that follows exists because of a difficulty in answering that question:

| The difficulty | The move | Lecture |
|---|---|---|
| Networks work on numbers, not text | Token embeddings | 1 |
| Attention cannot see word order | Positional encoding | 2 |
| A word's meaning depends on other words | Self-attention | 3 |
| During training, the answer is visible in the input | The causal mask | 3 |
| Words relate in several ways at once | Multiple heads | 4 |
| Collecting information is not the same as processing it | Feed-forward network | 5 |
| Deep stacks are hard to train | Residual connections and LayerNorm | 5 |
| Vectors must become a prediction | Tied output layer | 6 |
| The model starts out knowing nothing | Cross-entropy and gradient descent | 7 |
| One prediction is not a sentence | The generation loop | 8 |

## Architecture

We begin with the map, as an engineer would, and visit each place on it afterwards.

### Goals and non-goals

| | |
|---|---|
| **It must** | predict the next token, learn from text, generate text, and never let a prediction depend on a later token |
| **It should** | be readable in an afternoon, run on a CPU, and let every part be tested alone |
| **It deliberately does not** | compete with real language models, include a general tokenizer, load datasets, or optimise for speed |

When clarity and speed disagree in this code, clarity wins. Most of the decisions below follow from that.

### Components

Each step is one folder with one `model.py`, its own README and its own self-test. An arrow means "is used by".

```mermaid
flowchart LR
    S1["01 Embeddings"]
    S2["02 Attention"]
    S3["03 Encoder block"]
    S4["04 Decoder blocks"]
    S5["05 Full transformer"]
    S6["06 TinyGPT"]
    S1 --> S5
    S1 --> S6
    S2 --> S3
    S2 --> S4
    S3 -- "FeedForward only" --> S4
    S3 --> S5
    S4 -- "CrossAttentionDecoderBlock" --> S5
    S4 -- "DecoderBlock" --> S6
```

Two things are worth noticing. Attention is written once and used in three different ways. And TinyGPT does not depend on the encoder itself: it only borrows, through step 04, the feed-forward layer that happens to be defined in step 03.

| Step | Responsibility | Parameters at default settings |
|---|---|---|
| [01 Embeddings](tinygpt/01_embeddings/README.md) | Ids to vectors that carry position | 8,320 |
| [02 Attention](tinygpt/02_attention/README.md) | Lets tokens exchange information | 66,048 |
| [03 Encoder block](tinygpt/03_encoder_block/README.md) | A block that reads in both directions | 198,272 |
| [04 Decoder blocks](tinygpt/04_decoder_block/README.md) | A block that sees only the past, and one that also reads an encoder | 198,272 and 264,576 |
| [05 Full transformer](tinygpt/05_full_transformer/README.md) | Encoder and decoder together, as for translation | 949,248 |
| [06 TinyGPT](tinygpt/06_tinygpt_complete/README.md) | The complete GPT, with training demo and generation | 801,664 |

### Data flow

![Map of the whole GPT model, with one transformer block opened up](docs/images/01-gpt-map.png)

The same journey in shapes, using the default configuration. If you learn one table in this course, learn this one.

| Stage | Shape | With `B = 1`, `T = 4` | What a row now means |
|---|---|---|---|
| Token ids | `(B, T)` | `(1, 4)` | an index into the vocabulary |
| Embeddings plus position | `(B, T, C)` | `(1, 4, 128)` | this token, at this place |
| After each of 4 blocks | `(B, T, C)` | `(1, 4, 128)` | this token, in the light of those before it |
| Final LayerNorm | `(B, T, C)` | `(1, 4, 128)` | the same, on a steady scale |
| Logits | `(B, T, V)` | `(1, 4, 65)` | a score for every possible next token |

The symbols are used throughout the code:

| Symbol | Meaning | Default in step 06 |
|---|---|---|
| `B` | sequences in a batch | set by the input |
| `T` | tokens in each sequence | set by the input, at most 128 |
| `V` | vocabulary size | 65 |
| `C` | width of each token's vector, `d_model` | 128 |
| `H` | number of heads | 4 |
| `D` | width of each head, `C / H` | 32 |
| `N` | number of blocks | 4 |

A block returns exactly the shape it receives. That one property is why you can stack 4 of them, or 40, without changing anything else.

### Interfaces

| Call | Takes | Returns |
|---|---|---|
| `TinyGPT(config)` | a `TinyGPTConfig` | an untrained model |
| `model(ids)` | ids `(B, T)` | logits `(B, T, V)`, and `None` for the loss |
| `model(ids, targets)` | ids and targets, both `(B, T)` | logits `(B, T, V)`, and the average loss |
| `model.generate(ids, max_new_tokens, temperature, top_k)` | ids `(B, T)` | ids `(B, T + max_new_tokens)` |

All settings live in dataclasses, so there are no unexplained numbers inside the layers.

---

## Lecture 1: From text to vectors

*Code: [step 01](tinygpt/01_embeddings/README.md) · Notebook: [`token_embeddings.ipynb`](token_embeddings.ipynb)*

**The problem.** A network multiplies and adds. The word "cat" cannot be multiplied.

**The first move** is to number the tokens. The training demo in step 06 does this with characters: it lists every distinct character in its text and uses the position in that list as the id.

Why not simply feed those ids to the network? Because ids are labels, not quantities. If "cat" is 7 and "dog" is 14, the network would be told that a dog is twice a cat.

**The second move** is to give each id its own vector of `C` numbers, kept as one row of a table `E` with shape `(V, C)`. Looking up a token means reading a row. The rows start random, and training moves them until tokens used in similar ways have useful vectors.

**The third move** is easy to miss: the vector is multiplied by $\sqrt{C}$. The table starts with a standard deviation of 0.02, which is tiny. After scaling by $\sqrt{128} \approx 11.3$ it is about 0.23. The position pattern we are about to add has a typical size of 0.71, so without the scaling the token's identity would be almost drowned out at the start of training.

![Ids are looked up, scaled, combined with position, and passed through dropout](docs/images/07-embeddings.png)

**What we have now:** `(B, T, C)`. Each token has a vector, but the vector for "cat" is the same wherever "cat" appears.

## Lecture 2: Giving the model a sense of order

*Code: [step 01](tinygpt/01_embeddings/README.md) · Notebook: [`positional_encoding.ipynb`](positional_encoding.ipynb)*

**The problem.** "The dog bit the man" and "the man bit the dog" contain the same words. Attention, which we meet next, compares contents and has no built-in notion of place. Without a mask, shuffling its input only shuffles its output in the same way.

**The move.** Add a different, fixed pattern to each position. For position `pos` and every even dimension `i`:

$$PE_{(pos,\ i)} = \sin\left(\frac{pos}{10000^{i/C}}\right) \qquad PE_{(pos,\ i+1)} = \cos\left(\frac{pos}{10000^{i/C}}\right)$$

"Even" refers to the *dimension*, not the position. Every position uses both sine and cosine.

**How to picture it.** Think of a clock. The second hand moves quickly, the hour hand slowly, and together they identify the moment. Low dimensions are the second hand and high dimensions are the hour hand.

![Two heatmaps comparing the notebook's sine and cosine order with the original order](docs/images/06-positional-encoding.png)

Each row above is the pattern for one position. Stacking on the wrong dimension puts all sines first, as on the left. The notebook shows this first try and then the fix. Step 01 alternates sine and cosine, as in the original paper and on the right. They hold the same numbers in a different order, so either can work, but matching the paper makes results easier to compare.

**Why add it and not attach it to the end?** Attaching would make every vector wider, and every later layer more expensive. Adding keeps the shape at `(B, T, C)`, and the model learns to tell the two signals apart.

**A subtlety.** The causal mask in Lecture 3 also gives away something about order, because the third token can see exactly three tokens. So is positional encoding really necessary? Hold that question until [the laboratory](#the-laboratory-break-it-and-see). The answer may surprise you.

## Lecture 3: Attention

*Code: [step 02](tinygpt/02_attention/README.md) · Notebook: [`self_attention_machanism.ipynb`](self_attention_machanism.ipynb)*

**The problem.** In "the cat sat", the vector for "sat" says nothing about *who* sat. It needs information that lives in another token's vector.

**The move.** Let every token ask a question of every other token, and take a weighted mixture of their answers. Each token's vector is passed through three learned linear layers:

| Vector | Role | In a library |
|---|---|---|
| Query `q` | What am I looking for? | the question you bring |
| Key `k` | What do I have to offer? | the title on the spine |
| Value `v` | What do I hand over? | what is inside the book |

Why separate the key from the value? Because what makes a book easy to find is not the same as what makes it worth reading.

The whole mechanism is one line:

$$\text{attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{D}} + M\right)V$$

### On the blackboard

Let us do it by hand, with three tokens and vectors of only two numbers (`D = 2`). I have chosen the numbers to be easy.

| Token | `q` | `k` | `v` |
|---|---|---|---|
| the | (1, 0) | (1, 0) | (10, 0) |
| cat | (0, 1) | (0, 2) | (0, 10) |
| sat | (1, 1) | (1, 1) | (5, 5) |

**Step 1. Score.** Take the dot product of each query with each key. A larger number means a better match.

```text
            the    cat    sat
the          1      0      1
cat          0      2      1
sat          1      2      2
```

**Step 2. Scale.** Divide by $\sqrt{D} = \sqrt{2} \approx 1.414$.

```text
            the    cat    sat
the        0.707  0.000  0.707
cat        0.000  1.414  0.707
sat        0.707  1.414  1.414
```

**Step 3. Mask.** Hide everything to the right of the diagonal. Those tokens are in the future.

```text
            the    cat    sat
the        0.707   -inf   -inf
cat        0.000  1.414   -inf
sat        0.707  1.414  1.414
```

**Step 4. Softmax.** Exponentiate each row, then divide by its sum. For "cat": $e^0 = 1$ and $e^{1.414} = 4.113$, so the weights are $1/5.113$ and $4.113/5.113$.

```text
            the    cat    sat
the        1.000  0.000  0.000
cat        0.196  0.804  0.000
sat        0.198  0.401  0.401
```

**Step 5. Mix the values.** For "cat": $0.196 \times (10, 0) + 0.804 \times (0, 10) = (1.96,\ 8.04)$. The new vector for "cat" is mostly itself, with a little of "the" mixed in.

That is attention. Everything else is the same calculation with more numbers.

### Why divide by √D?

If `q` and `k` hold independent random values with variance 1, their dot product has variance `D`. Longer vectors therefore give larger scores, and softmax turns large scores into a near winner-takes-all result. Its gradients then almost vanish, and learning stalls. Dividing by $\sqrt{D}$ brings the variance back to about 1.

![Line chart: without scaling the largest attention weight rises to 0.95, with scaling it stays at 0.36](docs/images/03-why-scale.png)

### Why hide the future?

During training, the model reads the whole sentence at once and must predict every next token. If "cat" could look at "sat", it could copy the answer instead of learning to predict it. When it came to write for real, there would be nothing to copy.

### Why −∞ and not 0?

Because the mask is applied *before* softmax, and $e^0 = 1$. A score of zero would still receive attention. Only $e^{-\infty} = 0$ removes a token completely.

> **The invariant.** *A prediction must never depend on a later token.* This is the most important sentence in the architecture. Steps 02, 04, 05 and 06 all test it in the same way: change the last token, and require every earlier output to stay the same.

## Lecture 4: Many heads

*Code: [step 02](tinygpt/02_attention/README.md) · Notebook: [`Multihead_attention.ipynb`](Multihead_attention.ipynb)*

**The problem.** One set of weights gives "sat" only one way to divide its attention. It may want to know who sat, and where, and when.

**The move.** Run several smaller attentions side by side. With `C = 128` and `H = 4`, each head works on `D = 32` numbers. Nobody assigns jobs to the heads. Any specialisation comes from training.

This costs almost nothing extra, because the heads *share* the width and do not multiply it. The parameter count, $4 \times (128 \times 128 + 128) = 66{,}048$, does not contain `H` at all.

| Move in the code | Shape | Reason |
|---|---|---|
| Linear layers make `q`, `k`, `v` | `(B, T, C)` | each role gets its own view of the token |
| `split_heads`: view | `(B, T, H, D)` | cut each vector into `H` pieces |
| `split_heads`: transpose | `(B, H, T, D)` | matrix multiplication uses the last two dimensions, so heads must stand aside with the batch |
| Attention | `(B, H, T, D)` | Lecture 3, in every head at once |
| `join_heads`: transpose back | `(B, T, H, D)` | bring each token's pieces together again |
| `join_heads`: reshape | `(B, T, C)` | glue the pieces into one vector |
| Output layer | `(B, T, C)` | until now the heads have not spoken to each other, and this mixes their findings |

The notebook does the same with `C = 512`, 8 heads, and one wide layer that makes `q`, `k` and `v` together:

![Flow of tensor shapes through multi-head attention](docs/images/04-multi-head-shapes.png)

### Why the swap back matters

This deserves your full attention, because the mistake produces **no error message**.

`reshape` does not know what your dimensions mean. It reads numbers in order and cuts them into new rows. After attention, that order is all of head 1's tokens, then all of head 2's. Reshape at that moment and each output row receives pieces of every token:

![Joining heads without swapping back mixes tokens; swapping back first keeps them whole](docs/images/05-join-heads.png)

The shape is correct in both cases. But on the left, the output for "the" contains pieces of "down", a token it must never see. The mask did its job, and one careless line undid it.

The notebook shows both versions, first the mistake and then the fix, and step 02 uses the one on the right. To find and mend the mistake yourself, try the [attention exercise](docs/step-1-multi-head-attention.md) before you open the notebook. The wider lesson: **a correct shape is not proof of a correct calculation.** That is why the self-tests check behaviour as well as shapes.

## Lecture 5: The block

*Code: [step 04](tinygpt/04_decoder_block/README.md), and [step 03](tinygpt/03_encoder_block/README.md) for the feed-forward network · Notebooks: [`encoder_block.ipynb`](encoder_block.ipynb), [`decoder_block.ipynb`](decoder_block.ipynb)*

**The problem.** Attention only *gathers*. Something must work on what was gathered, and we want to repeat the cycle many times without training falling apart.

**The move.** In outline, a block is two lines:

```python
x = x + attention(norm1(x))      # tokens talk to each other
x = x + feed_forward(norm2(x))   # each token thinks alone
```

Each of the four ideas in those lines has a reason to be there.

**1. The feed-forward network** widens each vector from 128 to 512, applies GELU, and shrinks it back. The non-linear function matters: two linear layers with nothing between them collapse into one. In this model it holds 131,712 of a block's 198,272 parameters, about two thirds. Attention gets the fame, but most of the weights are here.

**2. The residual connection** is the `x +`. A layer does not replace its input, it proposes a *change* to it. The gradient also gets a direct route back to the earliest layers.

**3. LayerNorm** rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift. Values then stay in a steady range however many blocks you stack.

**4. Normalising *before* each layer** (Pre-LayerNorm) leaves the main path as pure addition from bottom to top. The original 2017 design normalised after each addition, which tends to be harder to train when the stack is deep. GPT-2 also normalises first.

### One attention, three uses

![Which tokens can be seen in encoder, decoder and cross-attention](docs/images/08-attention-masks.png)

| Use | Who may be seen | Where |
|---|---|---|
| Encoder self-attention | everyone | step 03 |
| Decoder self-attention | itself and the past | step 04, and TinyGPT |
| Cross-attention | everyone in *another* sequence | steps 04 and 05 |

The arithmetic never changes. What separates a model that reads from a model that writes is which tokens may be seen. The two kinds of block have exactly the same number of parameters, because a mask has nothing to learn.

## Lecture 6: The complete GPT

*Code: [step 06](tinygpt/06_tinygpt_complete/README.md) · Notebook: [`tinygpt_complete.ipynb`](tinygpt_complete.ipynb)*

Now we assemble. The heart of `TinyGPT.forward` is short enough to quote:

```python
x = self.embeddings(ids)      # (B, T, C)
for block in self.blocks:
    x = block(x)              # (B, T, C)
x = self.final_norm(x)        # (B, T, C)
logits = self.lm_head(x)      # (B, T, V)
```

**Why one more LayerNorm at the end?** Each block normalises its *inputs*. Nothing has normalised the output of the last one.

**What does the output layer do?** It compares the final vector with a vector for each token in the vocabulary. A strong match gives a high score, called a **logit**.

**Why does it share the embedding table?** The table answers "what vector stands for this token?" The output layer asks "which token does this vector stand for?" They are two directions of one dictionary, so we keep one copy. This is **weight tying**, and here it saves $65 \times 128 = 8{,}320$ parameters. That is small for us, but with a vocabulary of 50,000 tokens it would be 6.4 million.

**Where are all the parameters?**

| Part | Parameters | Share |
|---|---|---|
| Embedding table, shared with the output layer | 8,320 | 1.0% |
| Four decoder blocks | 793,088 | 98.9% |
| Final LayerNorm | 256 | under 0.1% |
| **Total** | **801,664** | |

## Lecture 7: Learning

*Code: `training_demo` in [step 06](tinygpt/06_tinygpt_complete/model.py) · Notebook: [`tinygpt_complete.ipynb`](tinygpt_complete.ipynb), from step 3*

**The problem.** The model we have built is full of random numbers. It has a shape but no knowledge.

**The move.** Show it text and ask it to predict what comes next. The target is the input moved along by one, so ordinary text supplies its own answers:

```text
input    the   cat   sat
target   cat   sat   down
```

Every position is a separate question, so one sequence of 128 tokens gives 128 training examples. The causal mask is what makes this honest.

**Measuring error.** Cross-entropy is the average of $-\log(p)$, where $p$ is the probability given to the correct token. Certain and right costs 0. Certain and wrong costs a great deal.

Each training step has four moves:

1. **Forward:** compute logits and loss for a batch.
2. **Clear:** `optimizer.zero_grad()`, because PyTorch adds new gradients to old ones.
3. **Backward:** `loss.backward()` finds how each weight affected the error.
4. **Update:** `optimizer.step()` moves each weight a little to reduce it.

**A check worth keeping for life.** Before any training, a model should guess about evenly, so its loss should be near $\ln(V)$. With 65 tokens that is 4.17, and we measured 4.12. The demo has only 17 different characters, so it begins near $\ln(17) = 2.83$. If your first loss is far from this, look for a bug before you train.

> **What the demo proves, and what it does not.** A loss of 0.08 shows that the forward pass, loss, gradients and generation work together. It does *not* show that the model understands English. It has memorised 48 characters. To claim more, you would need a larger text and a separate validation set.

## Lecture 8: Writing

*Code: `TinyGPT.generate` in [step 06](tinygpt/06_tinygpt_complete/model.py) · Notebook: [`tinygpt_complete.ipynb`](tinygpt_complete.ipynb), from step 5*

The model gives probabilities for one token. To write, we ask, choose, append, and ask again.

![TinyGPT on the left, and the generation loop on the right](docs/images/12-tinygpt.png)

| Move | Reason |
|---|---|
| Keep only the last `block_size` ids | the model cannot read more than 128 |
| Take the logits at the last position | earlier positions predict tokens we already have |
| Divide by `temperature` | below 1 favours likely tokens, above 1 gives more variety |
| Keep only the `top_k` best, if set | removes the long tail of poor choices |
| Softmax, then sample one id | turns scores into a choice |
| Append it and repeat | the model reads its own writing |

`top_k=1` always takes the best token, so the result is repeatable. The demo uses it. A temperature of 0 would mean dividing by zero, so the code refuses it with a clear message.

Notice the asymmetry. Training handles all positions in **one** pass, because the answers are known. Generation needs **one pass per token**, because each depends on the last.

---

## The laboratory: break it and see

A component is understood when you know what happens without it. We removed three parts, one at a time, and ran the training demo with seeds 0, 1 and 2. Nothing else was changed.

| Removed | Final loss | What it wrote after "the cat" (seed 0) |
|---|---|---|
| Nothing | 0.06 to 0.08 | `the cat sat on the mat. the dog lay on the rug. ` |
| Causal mask | 0.10 to 0.37 | `the cat sat t t t t t the t. lat lay on on on on` |
| Residual connections | 2.45 to 2.46 | `the cat` followed only by spaces |
| Positional encoding | 0.06 to 0.08 | `the cat sat on the mat. the dog lay on the rug. ` |

**Without the mask,** the loss falls a long way, from about 2.9, and looks like success. The writing is broken for all three seeds. The model learned to rely on tokens that do not exist when it writes. *A falling loss is not proof of a working model.*

**Without residual connections,** the model barely learns, even with only two blocks. It settles on the most common character, the space.

**Without positional encoding, nothing went wrong.** Here is the answer to the question from Lecture 2. On this task the causal mask leaks enough about order for the model to manage. Does that make positional encoding useless? No. It means that memorising 48 characters is too easy a test to show its value. An experiment can only answer the question it is able to ask, and a good scientist reports the result that did not fit the story.

<details>
<summary><b>Repeat the experiments yourself</b></summary>

Make one of these edits, then run the command below. Before the next one, undo it with `git restore :/tinygpt`, which discards every uncommitted change in that folder.

| Experiment | Edit |
|---|---|
| No mask | In `DecoderBlock.forward` in step 04, change `mask=mask` to `mask=None` |
| No residuals | In the same method, delete `x + ` from both lines |
| No positions | In `SinusoidalPositionalEncoding.forward` in step 01, change the last line to `return x` |

From `tinygpt/06_tinygpt_complete`:

```bash
python -c "import torch; from model import *; torch.manual_seed(0); print(training_demo(DemoConfig()))"
```

It prints the first loss, the last loss and the sample. Now run `python model.py` with the mask removed: it stops with an `AssertionError`, because the self-test guards the invariant from Lecture 3.
</details>

## Design review

A design is a set of choices, and every choice costs something. An engineer should be able to state both sides.

### Decisions and trade-offs

| Decision | What it gives | What it costs | When to revisit it |
|---|---|---|---|
| Decoder-only model | One simple stack for predicting text | No separate reader for a source text, which step 05 has | Translation and similar tasks |
| Pre-LayerNorm | Easier training of deep stacks | Needs a final LayerNorm, and differs from the 2017 diagram | Rarely |
| Sine and cosine positions | Nothing to learn, easy to inspect | GPT-2 learns its positions, so results differ | When comparing with GPT-2 |
| Tied output layer | Saves `V × C` parameters | One table must serve two purposes | If the two uses begin to conflict |
| Attention written by hand | Every step can be read | Slower than PyTorch's built-in version, which the tests compare against | Before any serious training |
| Mask built inside the block | A caller cannot forget it | Rebuilt in every block on every pass | If profiling shows it matters |
| Dropout after layers, not on attention weights | Simpler code | GPT-2 uses both | When training on real data |
| Earlier steps loaded by file path | Folders keep readable names such as `02_attention` | A short `load_step` function is repeated in steps 03 to 06 | If this becomes an installable package |

### What it costs to run

Count one multiply-and-add as one operation. For one block and one sequence:

| Part | Operations | At `T = C = 128` |
|---|---|---|
| Four linear layers in attention | $4TC^2$ | 8.4 million |
| Scores, and mixing the values | $2T^2C$ | 4.2 million |
| Feed-forward network | $8TC^2$ | 16.8 million |

With four blocks and the output layer, a full pass takes about 118.5 million operations.

Look at the $T^2$. At this size it accounts for only 14% of the work. Set $2T^2C$ equal to $12TC^2$ and you find that it takes over when $T = 6C$, which is 768 tokens here. **This is why long contexts are expensive:** doubling the length quadruples that term. The attention weights grow in the same way, at $H \times T^2$ numbers per block.

The weights themselves need about 3.2 MB as 32-bit floats.

### What can go wrong

| Failure | What you see | Protection |
|---|---|---|
| Sequence longer than `block_size` | `ValueError` naming both lengths | Checked in step 01. `generate` trims its input. |
| `d_model` not divisible by `n_head` | `ValueError` when the model is built | Checked in step 02 |
| Token id outside the vocabulary | `IndexError` from PyTorch | None in this code, so check your tokenizer |
| Future tokens leak | **Nothing.** The loss may even look good. | Self-tests in steps 02, 04, 05 and 06 |
| Heads joined in the wrong order | **Nothing.** The shapes are right. | Step 02 checks that joining undoes splitting |
| `model.eval()` forgotten before generating | Results are noisier, with no error | None, so remember to call it |

The silent failures are the dangerous ones, and they are where the tests are concentrated.

### Known limits, and what to build next

In the order I would tackle them:

1. **A real training script**, with a tokenizer for your file, a validation split and saved checkpoints. At present only the small demo trains.
2. **A key-value cache.** `generate` recomputes every earlier token for each new one. Saving the keys and values would avoid most of that work.
3. **PyTorch's built-in attention**, once you trust your own version.
4. **A padding mask**, so that sequences of different lengths can share a batch.
5. **Learned or rotary positions**, as an experiment on a text long enough to show a difference.

## Tutorial questions

Come to the tutorial with answers, not only with questions.

1. In the blackboard example, the first row of weights is always `1, 0, 0`. Why does this not depend on the numbers chosen?
2. If you double the number of heads and keep `C` fixed, what happens to the parameter count? And to the size of each head?
3. The decoder block and encoder block have the same number of parameters. What, then, makes a GPT a GPT?
4. Someone reports a first loss of 9.0 with a vocabulary of 65. What does that tell you, before you have read any of their code?
5. From `tinygpt/06_tinygpt_complete`, train on a new text with two different seeds:

   ```bash
   python -c "import torch; from model import *; demo = DemoConfig(text='to be, or not to be, that is the question. ', prompt='to be'); [print(seed, torch.manual_seed(seed) and training_demo(demo)) for seed in (0, 5)]"
   ```

   On our machine both runs finish with a loss of 0.06. Seed 0 writes the line correctly, and seed 5 writes `to be, that is the question. to be, or not `. Why can two equally good models disagree?

<details>
<summary><b>Suggested answers</b></summary>

1. The first token can see only itself. Softmax over a single remaining score is always 1.
2. The parameter count does not change, because the linear layers are still `C × C`. Each head becomes half as wide.
3. The mask. It restricts each token to the past, so the model can be used to write.
4. An even guess would give 4.17, so the model is confidently wrong before learning anything. Suspect the starting weights or the output scale.
5. "to be," occurs twice in the text, followed once by " or" and once by " that". Given only the prompt, both continuations are correct, so tiny differences decide between them. The ambiguity is in the question, not in the model. With the longer prompt `to be, or not`, seed 5 gets it right too.
</details>

## Working on this repository

```text
.
├── README.md                          this course
├── tinygpt/                           the model, in six steps
│   ├── CLAUDE.md                      project rules
│   └── 01_embeddings/ … 06_tinygpt_complete/
│       ├── model.py                   code and self-test
│       └── README.md                  exact shapes and equations
├── docs/
│   ├── step-1-multi-head-attention.md a guided exercise
│   ├── make_figures.py                draws every image
│   └── images/
└── *.ipynb                            eight notebooks, listed under Quick start
```

**Run every self-test**, from the repository root:

```bash
for step in tinygpt/0*/; do (cd "$step" && python model.py) || break; done
```

**Check the notebooks** after a change: `jupyter nbconvert --to notebook --execute --inplace *.ipynb`. It stops at the first check that fails, and it saves the new outputs.

**Redraw the images:** `pip install matplotlib`, then `python docs/make_figures.py`.

**Before you change a step,** read [`tinygpt/CLAUDE.md`](tinygpt/CLAUDE.md). In short: use PyTorch only, comment every shape, keep settings in the config, make the self-test pass, and update that step's README in the same change.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017), the original Transformer. Compare its Figure 1 with step 05.
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019), the GPT-2 paper. Its short section on the model lists the changes you met in Lecture 5.

## License

[MIT](LICENSE)
