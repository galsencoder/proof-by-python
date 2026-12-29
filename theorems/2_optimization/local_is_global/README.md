# Convex: every local minimum is global

<!-- top -->
[Calculus and optimization](../../../README.md#calculus-and-optimization) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**If the bowl has only one bottom, any downhill path is a good path.**

## Statement

Let $`f`$ be convex on a convex set $`C`$: for all $`x, y \in C`$ and $`t \in [0, 1]`$,

```math
f\big((1 - t) x + t y\big) \le (1 - t) f(x) + t f(y)
```

If $`x`$ is a local minimum of $`f`$ on $`C`$, then $`x`$ is a global minimum.

## Proof

Suppose $`x`$ is not a global minimum. Then some $`y \in C`$ has $`f(y) < f(x)`$. For every $`t \in (0, 1]`$, convexity gives

```math
f\big(x + t (y - x)\big) \le (1 - t) f(x) + t f(y) < f(x)
```

As $`t \to 0`$, the points $`x + t(y - x)`$ come as close to $`x`$ as we want, and each one is strictly lower. So $`x`$ is not a local minimum. This is the contrapositive of the claim. ∎

**For differentiable functions**, a point of an open set with zero gradient is enough: a convex function lies above its tangents, so $`f(y) \ge f(x) + \nabla f(x)^\top (y - x) = f(x)`$.

![Convex: every local minimum is global](figure.svg)

*On the convex curve there is one place to stop. On the other, the start decides.*

## Code

<!-- code -->
```python
import numpy as np


def descend(gradient, x, step, steps):
    for _ in range(steps):
        x = x - step * gradient(x)
    return x


def check(rng):
    """Logistic regression with a small penalty: 20 random starts, one answer."""
    X, y = rng.normal(size=(80, 3)), rng.choice([-1.0, 1.0], size=80)
    loss = lambda w: np.mean(np.logaddexp(0, -y * (X @ w))) + 0.05 * w @ w
    gradient = lambda w: -X.T @ (y / (1 + np.exp(y * (X @ w)))) / 80 + 0.1 * w
    ends = [loss(descend(gradient, rng.normal(size=3) * 10, 1.0, 500)) for _ in range(20)]
    assert np.ptp(ends) < 1e-12
    return f"20 random starts reach the same loss, up to {np.ptp(ends):.0e}"


def breaks(rng):
    f = lambda x: (x**2 - 1) ** 2 + 0.3 * x
    gradient = lambda x: 4 * x * (x**2 - 1) + 0.3
    left, right = descend(gradient, -2.0, 0.01, 5000), descend(gradient, 2.0, 0.01, 5000)
    assert f(right) - f(left) > 0.5
    return f"not convex: two starts end at {f(left):.2f} and {f(right):.2f}"
```
<!-- /code -->

## Where it breaks

Without convexity, descent can stop in a valley that is not the deepest. The theorem also promises less than it seems: a minimum may **not exist** ($`e^x`$ has none), and there may be **many** global minima, all with the same value.

## Where AI uses it

- **Linear and logistic regression, support vector machines:** the starting point does not matter for the final loss.
- **Deep networks are not convex.** That they still train well is not explained by this theorem. It is an active research question.

<!-- bottom -->
---

**Used by:** [Gradient descent converges in 1/k](../../2_optimization/gradient_descent_rate/README.md)

**Check it yourself:** `python prove.py local_is_global` · [theorem.py](theorem.py)

**Next theorem:** [Gradient descent converges in 1/k](../../2_optimization/gradient_descent_rate/README.md)
<!-- /bottom -->
