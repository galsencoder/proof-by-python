# La descente de gradient converge en 1/k

<!-- top -->
[Calcul et optimisation](../../../README.fr.md#calcul-et-optimisation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Sur une fonction convexe et lisse, dix fois plus d'étapes garantissent une borne d'erreur dix fois plus petite.**

## Énoncé

Soit $`f : \mathbb{R}^n \to \mathbb{R}`$ convexe et dérivable, de gradient $`L`$-lipschitzien, et $`x^\star`$ un point où elle est minimale. La descente de gradient $`x_{k+1} = x_k - \frac{1}{L} \nabla f(x_k)`$ vérifie, pour tout $`k \ge 1`$,

```math
f(x_k) - f(x^\star) \le \frac{L \lVert x_0 - x^\star \rVert^2}{2k}
```

## Démonstration

On note $`g = \nabla f(x)`$ et $`x^+ = x - g / L`$.

**Chaque étape descend.** Une fonction de gradient $`L`$-lipschitzien est sous une parabole : $`f(y) \le f(x) + g^\top (y - x) + \frac{L}{2} \lVert y - x \rVert^2`$. Avec $`y = x^+`$,

```math
f(x^+) \le f(x) - \frac{1}{2L} \lVert g \rVert^2
```

**Chaque étape se rapproche.** Par convexité ([une fonction convexe est au-dessus de ses tangentes](../local_is_global/README.fr.md)), $`f(x) \le f(x^\star) + g^\top (x - x^\star)`$. On combine les deux, puis on complète le carré :

```math
f(x^+) - f(x^\star) \le g^\top (x - x^\star) - \frac{1}{2L} \lVert g \rVert^2 = \frac{L}{2} \Big( \lVert x - x^\star \rVert^2 - \lVert x^+ - x^\star \rVert^2 \Big)
```

**On additionne.** Sur les $`k`$ premières étapes, les termes de droite s'annulent deux à deux et il reste au plus $`\frac{L}{2} \lVert x_0 - x^\star \rVert^2`$. Comme $`f(x_i)`$ n'augmente jamais, la somme de gauche vaut au moins $`k \, (f(x_k) - f(x^\star))`$. On divise par $`k`$. ∎

![La descente de gradient converge en 1/k](figure.svg)

*Les deux axes sont logarithmiques. La borne est une droite, et la descente reste en dessous.*

## Code

<!-- code -->
```python
import numpy as np


def errors(curvatures, x, steps):
    """f(x) = half the sum of curvature × x², whose minimum is 0. Step size 1/L."""
    L, values = curvatures.max(), []
    for _ in range(steps):
        x = x - curvatures * x / L
        values.append(0.5 * np.sum(curvatures * x**2))
    return np.array(values)


def check(rng):
    k, tightest = np.arange(1, 1001), 0
    for _ in range(50):
        curvatures, x = 10 ** rng.uniform(-5, 1, size=20), rng.normal(size=20)
        bound = curvatures.max() * np.sum(x**2) / (2 * k)
        ratio = errors(curvatures, x, 1000) / bound
        assert ratio.max() <= 1
        tightest = max(tightest, ratio.max())
    return f"50 problems × 1,000 steps, all under the bound (at most {tightest:.0%} of it)"


def breaks(rng):
    x = 0.3  # f(x) = |x| has slope ±1 everywhere except at 0
    for _ in range(1001):
        x = x - 1.0 * np.sign(x)
    assert abs(x) > 0.29
    return f"not smooth: on |x| with step 1, still at {x:.1f} after 1,001 steps"
```
<!-- /code -->

## Où ça casse

La régularité est indispensable. Sur $`f(x) = |x|`$, la pente ne diminue jamais : un pas constant saute par-dessus le minimum sans fin. Pour ces fonctions, le pas doit diminuer, et la garantie tombe à $`1/\sqrt{k}`$.

## Où l'IA s'en sert

- **Une référence pour tous les optimiseurs.** La méthode de Nesterov passe de $`1/k`$ à $`1/k^2`$ sur les mêmes problèmes, et aucune méthode qui n'utilise que des gradients ne fait fondamentalement mieux dans le pire cas.
- **Le pas** $`1/L`$ : c'est de là que vient le conseil « baisser le taux d'apprentissage quand la courbure est forte ». Voir [la limite du pas](../step_size_limit/README.fr.md).

<!-- bottom -->
---

**La preuve utilise :** [Convexe : tout minimum local est global](../../2_optimization/local_is_global/README.fr.md)

**Utilisé par :** [La SGD s'arrête à un plancher de bruit](../../2_optimization/sgd_noise_floor/README.fr.md)

**Vérifiez vous-même :** `python prove.py gradient_descent_rate` · [theorem.py](theorem.py)

**Théorème suivant :** [La SGD s'arrête à un plancher de bruit](../../2_optimization/sgd_noise_floor/README.fr.md)
<!-- /bottom -->
