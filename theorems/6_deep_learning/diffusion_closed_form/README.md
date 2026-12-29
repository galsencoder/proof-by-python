# Diffusion: jump to any noise level

<!-- top -->
[Deep learning](../../../README.md#deep-learning) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**A thousand tiny steps of noise collapse into a single multiplication and a single addition.**

## Statement

Let $`0 < \beta_t < 1`$ and $`x_0 \in \mathbb{R}^d`$. Define $`x_t = \sqrt{1 - \beta_t} \, x_{t-1} + \sqrt{\beta_t} \, \varepsilon_t`$ with independent $`\varepsilon_t \sim \mathcal{N}(0, I)`$. Let $`\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)`$. Then, for every $`t \ge 1`$,

```math
x_t = \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
```

## Proof

By induction on $`t`$. For $`t = 1`$, $`\bar{\alpha}_1 = 1 - \beta_1`$, and the claim is the definition.

Suppose it is true at $`t - 1`$, with a noise $`\varepsilon`$ built from $`\varepsilon_1, \dots, \varepsilon_{t-1}`$ only, so independent of $`\varepsilon_t`$. Then

```math
x_t = \sqrt{(1 - \beta_t) \bar{\alpha}_{t-1}} \, x_0 + \sqrt{(1 - \beta_t)(1 - \bar{\alpha}_{t-1})} \, \varepsilon + \sqrt{\beta_t} \, \varepsilon_t
```

The coefficient of $`x_0`$ is $`\sqrt{\bar{\alpha}_t}`$. The other two terms are independent centered Gaussian vectors, so their sum is Gaussian, and the variances add up:

```math
(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t) \bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t
```

So this sum is $`\sqrt{1 - \bar{\alpha}_t}`$ times a standard Gaussian vector. ∎

![Diffusion: jump to any noise level](figure.svg)

*The image fades while the noise takes over. The squares of the two weights always add up to 1.*

## Code

<!-- code -->
```python
import numpy as np


def schedule(steps=1000):
    """The linear schedule of the original DDPM paper. Returns β and ᾱ."""
    beta = np.linspace(1e-4, 0.02, steps)
    return beta, np.cumprod(1 - beta)


def check(rng):
    beta, alpha_bar = schedule()
    x0 = 1.7
    x = np.full(50000, x0)
    for t in range(1000):
        x = np.sqrt(1 - beta[t]) * x + np.sqrt(beta[t]) * rng.normal(size=x.shape)
        if t + 1 in (100, 300, 1000):
            assert abs(x.mean() - np.sqrt(alpha_bar[t]) * x0) < 0.02
            assert abs(x.var() - (1 - alpha_bar[t])) < 0.03
    return f"1,000 small steps = 1 jump; share of the image left at the end: {np.sqrt(alpha_bar[-1]):.4f}"


def breaks(rng):
    """Keep the same β but stop too early: the end is not pure noise, and sampling starts wrong."""
    left = np.sqrt(np.cumprod(1 - np.linspace(1e-4, 0.02, 100))[-1])
    assert left > 0.5
    return f"100 steps instead of 1,000: {left:.0%} of the image is still there"
```
<!-- /code -->

## Where it breaks

- **Reaching pure noise is not automatic.** With the same $`\beta`$ range but 100 steps instead of 1,000, more than half of the image's amplitude is left. The model then starts generating from a kind of noise it never saw in training.
- **Gaussian noise is essential.** With another distribution, the sum of two noises usually has a different shape, and the formula in one jump is lost.
- **One direction only.** Going back from noise to image has no such formula. This is what the network learns.

## Where AI uses it

- **Training diffusion models:** choose a random $`t`$, make $`x_t`$ in one jump, and ask the network to predict the noise. Without this formula, each example would need up to a thousand steps.
- **Choosing a schedule** means choosing the curve $`\bar{\alpha}_t`$.
- **Flow matching** uses the same idea with a different mix of data and noise.

<!-- bottom -->
---

**Check it yourself:** `python prove.py diffusion_closed_form` · [theorem.py](theorem.py)

**Next theorem:** [He initialization](../../6_deep_learning/he_initialization/README.md)
<!-- /bottom -->
