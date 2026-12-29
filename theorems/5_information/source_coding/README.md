# Shannon's source coding theorem

<!-- top -->
[Information theory](../../../README.md#information-theory) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**How small can a file get? Its entropy, and not one bit less on average.**

## Statement

Let $`X`$ take finitely many values with probabilities $`p(x) > 0`$, and entropy $`H(X) = - \sum_x p(x) \log_2 p(x)`$. A binary **prefix code** gives each $`x`$ a word of length $`\ell(x)`$, such that no word is the beginning of another. For every prefix code,

```math
\mathbb{E}[\ell(X)] \ge H(X)
```

and there is a prefix code with $`\mathbb{E}[\ell(X)] < H(X) + 1`$.

## Proof

**Kraft's inequality.** For any prefix code, $`\sum_x 2^{-\ell(x)} \le 1`$. To see it, flip a fair coin again and again. The first flips spell the word of $`x`$ with probability $`2^{-\ell(x)}`$. No word begins another, so these events cannot happen together, and their probabilities add up to at most 1.

**Lower bound.** Let $`c = \sum_x 2^{-\ell(x)} \le 1`$ and $`q(x) = 2^{-\ell(x)} / c`$, which is a probability distribution. Then $`\ell(x) = - \log_2 q(x) - \log_2 c`$, and

```math
\mathbb{E}[\ell(X)] - H(X) = \sum_x p(x) \log_2 \frac{p(x)}{q(x)} - \log_2 c \ge 0
```

because the first term is a KL divergence, never negative by [Gibbs' inequality](../gibbs_inequality), and $`\log_2 c \le 0`$.

**A good code.** If $`X`$ has at least two values, take $`\ell(x) = \lceil - \log_2 p(x) \rceil`$. Then $`\sum_x 2^{-\ell(x)} \le \sum_x p(x) = 1`$. Such lengths can always be realized: treat the words from the shortest to the longest, each time taking a free node of the binary tree at depth $`\ell(x)`$. A node is always free, since the words already placed use a fraction $`\sum 2^{-\ell} < 1`$ of that level. Finally $`\ell(x) < - \log_2 p(x) + 1`$, and taking the average gives the upper bound. If $`X`$ has a single value, the empty word is enough. ∎

![Shannon's source coding theorem](figure.svg)

*Coding flips one by one costs a full bit each. Coding four at a time gets close to the entropy.*

## Code

<!-- code -->
```python
import heapq

import numpy as np


def entropy(p):
    return -np.sum(p * np.log2(p))


def huffman_lengths(p):
    """Merge the two rarest groups again and again. Each merge adds one bit to their symbols."""
    heap = [(weight, i, [i]) for i, weight in enumerate(p)]
    lengths = np.zeros(len(p), int)
    heapq.heapify(heap)
    while len(heap) > 1:
        (w1, _, a), (w2, i, b) = heapq.heappop(heap), heapq.heappop(heap)
        lengths[a + b] += 1
        heapq.heappush(heap, (w1 + w2, i, a + b))
    return lengths


def check(rng):
    waste = []
    for _ in range(2000):
        p = rng.dirichlet(np.full(rng.integers(2, 30), 0.5)) + 1e-9
        p /= p.sum()
        lengths = huffman_lengths(p)
        assert np.sum(2.0**-lengths) <= 1 + 1e-12  # Kraft
        waste.append(p @ lengths - entropy(p))
    assert min(waste) >= -1e-12 and max(waste) < 1
    return f"2,000 sources: Huffman wastes between {min(waste):.3f} and {max(waste):.3f} bit"


def breaks(rng):
    """The code a=0, b=1, c=01 is shorter than the entropy, because it cannot be decoded."""
    code, p = {"a": "0", "b": "1", "c": "01"}, np.full(3, 1 / 3)
    average = p @ [len(word) for word in code.values()]
    assert average < entropy(p) and code["a"] + code["b"] == code["c"]
    return f"without the prefix rule: {average:.2f} < {entropy(p):.2f} bits, but '01' means both 'ab' and 'c'"
```
<!-- /code -->

## Where it breaks

The rule that makes decoding possible is essential. With the words 0, 1 and 01, the average length beats the entropy, but nobody can tell "ab" from "c". Note also that the entropy depends on the **model** $`p`$: a better model of the text gives a smaller file. For small alphabets, up to one bit per symbol is wasted, unless you code several symbols together.

## Where AI uses it

- **Language models are compressors.** Their loss, in bits per token, is the file size reached by an ideal coder that uses their predictions.
- **Perplexity** is $`2`$ to the power of this number of bits.
- **Quantized weights** are sometimes stored with Huffman codes, since some values are much more common.

<!-- bottom -->
---

**The proof uses:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)

**Check it yourself:** `python prove.py source_coding` · [theorem.py](theorem.py)

**Next theorem:** [Why attention divides by √d](../../6_deep_learning/attention_scaling/README.md)
<!-- /bottom -->
