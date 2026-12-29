# The data processing inequality

<!-- top -->
[Information theory](../../../README.md#information-theory) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**You can lose information by processing data. You can never create it.**

## Statement

Let $`X \to Y \to Z`$ be a Markov chain of variables with finitely many values: given $`Y`$, the variable $`Z`$ does not depend on $`X`$. Then

```math
I(X; Z) \le I(X; Y)
```

where $`I(X; Y) = \mathrm{KL}\big( p(x, y) \,\|\, p(x) p(y) \big)`$ is the mutual information. In particular $`I(X; f(Y)) \le I(X; Y)`$ for every function $`f`$. Equality holds if and only if $`X`$ and $`Y`$ are independent given $`Z`$.

## Proof

**The chain rule.** Multiplying and dividing inside the logarithm gives two ways to split the same quantity:

```math
I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y) = I(X; Z) + I(X; Y \mid Z)
```

where $`I(X; Z \mid Y)`$ is the average, over the values $`y`$, of the mutual information of $`X`$ and $`Z`$ given $`Y = y`$.

**Two facts.** Given $`Y`$, the variables $`X`$ and $`Z`$ are independent, so $`I(X; Z \mid Y) = 0`$. And $`I(X; Y \mid Z) \ge 0`$, because it is an average of KL divergences, never negative by [Gibbs' inequality](../gibbs_inequality).

**Conclusion.**

```math
I(X; Y) = I(X; Z) + I(X; Y \mid Z) \ge I(X; Z)
```

Equality means $`I(X; Y \mid Z) = 0`$, that is, $`X`$ and $`Y`$ are independent given $`Z`$. ∎

![The data processing inequality](figure.svg)

*A bit copied again and again with a few errors slowly fades. No later step can bring it back.*

## Code

<!-- code -->
```python
import numpy as np


def mutual_information(joint):
    """I(X; Y) in bits, from the table joint[x, y]."""
    independent = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    seen = joint > 0
    return np.sum(joint[seen] * np.log2(joint[seen] / independent[seen]))


def check(rng):
    lost = []
    for _ in range(5000):
        joint = rng.dirichlet(np.full(20, 0.3)).reshape(4, 5)  # X and Y
        channel = rng.dirichlet(np.full(6, 0.3), size=5)  # Z given Y
        lost.append(mutual_information(joint) - mutual_information(joint @ channel))
    assert min(lost) >= -1e-12
    return f"5,000 chains X → Y → Z: never a gain, {np.mean(lost):.2f} bit lost on average"


def breaks(rng):
    """The theorem holds, the intuition breaks: processing can make information usable."""
    x = rng.choice([-1.0, 1.0], size=(4000, 2))
    label = x[:, 0] * x[:, 1]  # XOR

    def explained(features):
        """Share of the label's variance explained by the best linear model."""
        A = np.column_stack([features, np.ones(len(features))])
        return 1 - np.var(label - A @ np.linalg.lstsq(A, label, rcond=None)[0]) / np.var(label)

    raw, processed = explained(x), explained(x[:, :1] * x[:, 1:])
    assert raw < 0.01 and processed > 0.999
    return f"information is not usefulness: a linear model explains {raw:.0%}, then {processed:.0%} after one product"
```
<!-- /code -->

## Where it breaks

The theorem is safe, but the intuition "processing never helps" is **wrong**. It counts information, not how easy it is to use. With two random signs and their product as the label, a linear regression on the raw data explains nothing. After one multiplication, it explains everything. An encrypted message also contains all its information, and that does not help you read it. The Markov condition matters too: if $`Z`$ can look at a new source about $`X`$, it can gain.

## Where AI uses it

- **Deep layers** cannot know more about the input than earlier layers do, for a network without extra inputs. They make it easier to use.
- **Lossy steps are final:** what a tokenizer, a resize or a quantization destroys, no model can recover from its output alone.
- **Privacy:** differential privacy has the same property. Processing a private result cannot make it less private.

<!-- bottom -->
---

**The proof uses:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)

**Check it yourself:** `python prove.py data_processing` · [theorem.py](theorem.py)

**Next theorem:** [The evidence lower bound (ELBO)](../../5_information/elbo/README.md)
<!-- /bottom -->
