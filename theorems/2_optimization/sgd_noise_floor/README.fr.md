# La SGD s'arrête à un plancher de bruit

<!-- top -->
[Calcul et optimisation](../../../README.fr.md#calcul-et-optimisation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Un taux d'apprentissage constant mène près du minimum, jamais dedans. Divisez-le par deux, et le plancher est divisé par deux.**

## Énoncé

Soit $`f`$ une fonction $`\mu`$-fortement convexe, de gradient $`L`$-lipschitzien, minimale en $`x^\star`$. À chaque étape, on voit un gradient aléatoire $`g_k`$ juste en moyenne, $`\mathbb{E}[g_k \mid x_k] = \nabla f(x_k)`$, de variance $`\mathbb{E}[\lVert g_k - \nabla f(x_k) \rVert^2 \mid x_k] \le \sigma^2`$. Pour un pas constant $`0 < \eta \le 1/L`$,

```math
\mathbb{E} \lVert x_k - x^\star \rVert^2 \le (1 - \eta \mu)^k \lVert x_0 - x^\star \rVert^2 + \frac{\eta \sigma^2}{\mu}
```

## Démonstration

On note $`d_k = \lVert x_k - x^\star \rVert^2`$. On développe une étape et on prend la moyenne sur le bruit de $`g_k`$ :

```math
\mathbb{E}[d_{k+1} \mid x_k] \le d_k - 2 \eta \nabla f(x_k)^\top (x_k - x^\star) + \eta^2 \lVert \nabla f(x_k) \rVert^2 + \eta^2 \sigma^2
```

Soit $`\Delta = f(x_k) - f(x^\star) \ge 0`$. Il nous faut deux faits.

- La forte convexité : $`\nabla f(x_k)^\top (x_k - x^\star) \ge \Delta + \frac{\mu}{2} d_k`$.
- Une étape de pas $`1/L`$ ne descend pas sous le minimum : $`f(x^\star) \le f(x_k) - \frac{1}{2L} \lVert \nabla f(x_k) \rVert^2`$, donc $`\lVert \nabla f(x_k) \rVert^2 \le 2 L \Delta`$. C'est le début de la [preuve précédente](../gradient_descent_rate/README.fr.md).

On remplace :

```math
\mathbb{E}[d_{k+1} \mid x_k] \le (1 - \eta \mu) d_k - 2 \eta (1 - \eta L) \Delta + \eta^2 \sigma^2 \le (1 - \eta \mu) d_k + \eta^2 \sigma^2
```

car $`\eta L \le 1`$. On répète de $`0`$ à $`k`$. Les termes de bruit forment une somme géométrique, au plus égale à $`\eta^2 \sigma^2 / (\eta \mu) = \eta \sigma^2 / \mu`$. ∎

![La SGD s'arrête à un plancher de bruit](figure.svg)

*Un grand pas arrive plus tôt mais s'arrête plus haut. Un petit pas est plus lent et finit plus bas.*

## Code

<!-- code -->
```python
import numpy as np


CURVATURES = np.array([1.0, 2.0, 5.0, 10.0])  # so μ = 1 and L = 10


def distances(step, noise, runs, steps, rng, bias=0.0):
    """Average squared distance to the minimum, over many independent runs."""
    x, out = np.full((runs, 4), 3.0), []
    for _ in range(steps):
        gradient = CURVATURES * x + bias + noise / 2 * rng.normal(size=x.shape)  # E‖noise‖² = noise²
        x = x - step * gradient
        out.append(np.mean(np.sum(x**2, axis=1)))
    return np.array(out)


def bound(step, noise, steps):
    return (1 - step) ** np.arange(1, steps + 1) * 36 + step * noise**2


def check(rng):
    for step in (0.1, 0.03, 0.01):
        measured = distances(step, 2.0, 2000, 500, rng)
        assert np.all(measured <= 1.05 * bound(step, 2.0, 500))
    return f"3 step sizes under the bound; at step 0.01 the floor is {measured[-50:].mean():.3f}"


def breaks(rng):
    measured = distances(0.01, 2.0, 2000, 2000, rng, bias=1.0)[-1]
    limit = bound(0.01, 2.0, 2000)[-1]
    assert measured > 10 * limit
    return f"biased gradients: stuck at {measured:.2f}, far above the bound {limit:.2f}"
```
<!-- /code -->

## Où ça casse

Le gradient doit être juste **en moyenne**. Si chaque gradient porte la même petite erreur, la SGD converge vers le mauvais point, et réduire le pas n'y change rien. Cela peut venir de données mal mélangées, d'un gradient tronqué ou compressé sans précaution.

## Où l'IA s'en sert

- **Baisse du taux d'apprentissage :** la chute soudaine de la perte après une baisse, c'est le plancher qui descend.
- **Taille des lots :** un lot $`B`$ fois plus grand divise $`\sigma^2`$ par $`B`$. Pour le plancher, c'est comme diviser le pas par $`B`$.
- **La moyenne des poids** au fil de l'entraînement réduit aussi ce bruit.

<!-- bottom -->
---

**La preuve utilise :** [La descente de gradient converge en 1/k](../../2_optimization/gradient_descent_rate/README.fr.md)

**Vérifiez vous-même :** `python prove.py sgd_noise_floor` · [theorem.py](theorem.py)

**Théorème suivant :** [La limite du pas, 2 / λmax](../../2_optimization/step_size_limit/README.fr.md)
<!-- /bottom -->
