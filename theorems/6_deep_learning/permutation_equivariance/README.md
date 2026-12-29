# Self-attention ignores word order

<!-- top -->
[Deep learning](../../../README.md#deep-learning) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**For attention alone, "the dog bites the man" and "the man bites the dog" are the same bag of words.**

## Statement

Let the rows of $`X \in \mathbb{R}^{n \times d}`$ be the tokens, and let

```math
A(X) = \mathrm{softmax}\left( \frac{X W_Q W_K^\top X^\top}{\sqrt{d_k}} \right) X W_V
```

with the softmax applied to each row. For every permutation matrix $`P`$,

```math
A(PX) = P A(X)
```

Shuffling the tokens shuffles the outputs in the same way, and changes nothing else.

## Proof

Let $`M(X) = X W_Q W_K^\top X^\top / \sqrt{d_k}`$. Then $`M(PX) = P M(X) P^\top`$: the same shuffle is applied to the rows and to the columns.

**Softmax follows.** Each entry of the row softmax is $`e^{M_{ij}} / \sum_l e^{M_{il}}`$. Shuffling the rows shuffles the results. Shuffling the columns moves the entries and leaves the sum of each row unchanged. So

```math
\mathrm{softmax}(P M P^\top) = P \, \mathrm{softmax}(M) \, P^\top
```

**The shuffles cancel.** A permutation matrix satisfies $`P^\top P = I`$, so

```math
A(PX) = P \, \mathrm{softmax}(M(X)) \, P^\top P X W_V = P \, \mathrm{softmax}(M(X)) \, X W_V = P A(X)
```

∎

**The whole network.** Layers applied to each token separately, residual connections and layer normalization also commute with $`P`$. So a Transformer without positions and without a mask has the same property. If the outputs are then averaged, the result does not depend on the order at all.

![Self-attention ignores word order](figure.svg)

*Order has no effect at all at strength zero. It becomes visible as soon as positions are added.*

## Code

<!-- code -->
```python
import numpy as np


def attention(X, weights, causal=False):
    Q, K, V = (X @ W for W in weights)
    scores = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        scores = np.where(np.tri(len(X)) == 1, scores, -np.inf)
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True) @ V


def order_effect(rng, causal=False, positions=0.0, repeats=200):
    """Largest difference between 'shuffle then attend' and 'attend then shuffle'."""
    worst, P = 0, positions * rng.normal(size=(8, 16))
    for _ in range(repeats):
        X, weights, order = rng.normal(size=(8, 16)), rng.normal(size=(3, 16, 16)) / 4, rng.permutation(8)
        before = attention(X[order] + P, weights, causal)
        after = attention(X + P, weights, causal)[order]
        worst = max(worst, np.abs(before - after).max())
    return worst


def check(rng):
    worst = order_effect(rng)
    assert worst < 1e-12
    return f"200 shuffled sentences: the outputs are only shuffled, up to {worst:.0e}"


def breaks(rng):
    mask, positions = order_effect(rng, causal=True), order_effect(rng, positions=1.0)
    assert mask > 0.1 and positions > 0.1
    return f"order becomes visible with a causal mask ({mask:.1f}) or with positions ({positions:.1f})"
```
<!-- /code -->

## Where it breaks

This "defect" is easy to break, and that is the goal.

- **Position information** added to the tokens, or to the attention scores, makes order visible.
- **A causal mask** breaks the symmetry too: each token sees only the previous ones. So a language model with a mask can learn something about order even without position vectors.

## Where AI uses it

- **Position encodings** (sinusoidal, learned, rotary) exist because of this theorem.
- **Sets, point clouds and molecules** have no natural order. There, the property is exactly what we want.
- **Graph networks** are designed around the same symmetry.

<!-- bottom -->
---

**Check it yourself:** `python prove.py permutation_equivariance` · [theorem.py](theorem.py)

**Next theorem:** [ReLU networks fit any continuous curve](../../6_deep_learning/relu_approximation/README.md)
<!-- /bottom -->
