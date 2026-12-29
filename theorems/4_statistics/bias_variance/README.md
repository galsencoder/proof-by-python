# The bias–variance decomposition

<!-- top -->
[Statistics](../../../README.md#statistics) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**A model can be wrong in two ways: always the same mistake, or a different one each time.**

## Statement

Let $`y = f(x) + e`$, where the noise $`e`$ has mean 0 and variance $`\sigma^2`$. Let $`\hat{f}`$ be a model trained on random data, independent of $`e`$, with finite variance at $`x`$. At any fixed point $`x`$,

```math
\mathbb{E}\big[ (y - \hat{f}(x))^2 \big] = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{\big( f(x) - \mathbb{E}[\hat{f}(x)] \big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}\big[ (\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2 \big]}_{\text{variance}}
```

## Proof

Let $`m = \mathbb{E}[\hat{f}(x)]`$ be the average prediction over all training sets. Split the error in three:

```math
y - \hat{f}(x) = e + \big( f(x) - m \big) + \big( m - \hat{f}(x) \big)
```

The first part is random with mean 0, the second is a constant, the third is random with mean 0. Square and take the expectation. All the cross terms vanish:

- $`e`$ times the constant: the mean of $`e`$ is 0.
- The third part times the constant: its mean is 0.
- $`e`$ times the third part: they are independent, both with mean 0.

Only the three squares remain. ∎

![The bias–variance decomposition](figure.svg)

*Bias falls, variance rises, and the test error has its best point in between.*

## Code

<!-- code -->
```python
import numpy as np


NOISE = 0.3
X = np.linspace(-1, 1, 20)


def truth(x):
    return np.sin(3 * x)


def study(degree, rng, repeats=4000):
    """Fit many polynomials on fresh noise. Returns bias², variance, test error, training error."""
    fit = np.vander(X, degree + 1) @ np.linalg.pinv(np.vander(X, degree + 1))
    y = truth(X) + NOISE * rng.normal(size=(repeats, 20))
    predictions = y @ fit.T
    fresh = truth(X) + NOISE * rng.normal(size=(repeats, 20))
    bias2 = np.mean((predictions.mean(axis=0) - truth(X)) ** 2)
    return bias2, np.mean(predictions.var(axis=0)), np.mean((fresh - predictions) ** 2), np.mean((y - predictions) ** 2)


def check(rng):
    for degree in range(10):
        bias2, variance, test, _ = study(degree, rng)
        assert abs(NOISE**2 + bias2 + variance - test) < 0.01 * test + 0.002
    return f"10 models: noise + bias² + variance = test error (degree 9: {test:.3f})"


def breaks(rng):
    bias2, variance, _, train = study(9, rng)
    assert train < NOISE**2 < NOISE**2 + bias2 + variance
    return f"on the training points the error is {train:.3f}, below the noise {NOISE**2:.3f}"
```
<!-- /code -->

## Where it breaks

The new noise must be **independent of the model**. On the training points it is not: the model has seen that noise and partly learned it, so the training error can fall below $`\sigma^2`$, which looks impossible. The formula is also specific to the squared error. And it does not say that variance always grows with model size: very large networks often show the opposite, a phenomenon called double descent.

## Where AI uses it

- **Diagnosis:** a high training error suggests bias, a large gap between training and test suggests variance.
- **Ensembles and bagging** average several models to reduce variance, and leave the bias almost unchanged.
- **Regularization** accepts some bias to remove more variance. The [James–Stein estimator](../james_stein) shows how surprising this can be.

<!-- bottom -->
---

**Check it yourself:** `python prove.py bias_variance` · [theorem.py](theorem.py)

**Next theorem:** [Conformal prediction](../../4_statistics/conformal_prediction/README.md)
<!-- /bottom -->
