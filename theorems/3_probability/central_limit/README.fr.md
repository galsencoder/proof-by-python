# Le théorème central limite

<!-- top -->
[Probabilités](../../../README.fr.md#probabilités) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Additionnez beaucoup de petits effets indépendants, et la courbe en cloche apparaît, quel que soit le départ.**

## Énoncé

Soit $`X_1, X_2, \dots`$ des variables indépendantes et de même loi, de moyenne $`\mu`$ et de variance finie $`\sigma^2 > 0`$. Alors, en loi,

```math
\sqrt{n} \; \frac{\bar{X}_n - \mu}{\sigma} \longrightarrow \mathcal{N}(0, 1)
```

## Démonstration

Soit $`Y_i = (X_i - \mu) / \sigma`$, de moyenne 0 et de variance 1, et $`\phi(t) = \mathbb{E}[e^{itY_1}]`$ sa fonction caractéristique.

**Près de zéro.** Comme $`Y_1`$ a un moment d'ordre deux fini, $`\phi`$ a un développement limité à l'ordre deux :

```math
\phi(t) = 1 + i t \, \mathbb{E}[Y_1] - \frac{t^2}{2} \mathbb{E}[Y_1^2] + o(t^2) = 1 - \frac{t^2}{2} + o(t^2)
```

**La somme.** La moyenne normalisée est $`Z_n = \frac{1}{\sqrt{n}} \sum_{i=1}^n Y_i`$. Par indépendance, sa fonction caractéristique est un produit. Pour chaque $`t`$ fixé,

```math
\mathbb{E}[e^{itZ_n}] = \phi\left( \frac{t}{\sqrt{n}} \right)^n = \left( 1 - \frac{t^2}{2n} + o\left( \frac{1}{n} \right) \right)^n \longrightarrow e^{-t^2/2}
```

Cette limite est la fonction caractéristique de $`\mathcal{N}(0, 1)`$. D'après le théorème de continuité de Lévy, admis ici, la convergence des fonctions caractéristiques donne la convergence en loi. ∎

![Le théorème central limite](figure.svg)

*Un seul tirage exponentiel est très asymétrique. La moyenne de dix est déjà proche de la cloche.*

## Code

<!-- code -->
```python
import math

import numpy as np


def bell(x):
    """Cumulative distribution of the standard Gaussian."""
    return np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])


def distance_to_bell(n, rng, repeats=20000):
    """Largest gap between the law of the normalized average and the Gaussian."""
    z = np.sort((rng.gamma(n, size=repeats) - n) / math.sqrt(n))  # a sum of n exponentials is a gamma
    return np.abs(np.arange(1, repeats + 1) / repeats - bell(z)).max()


def check(rng):
    gaps = [distance_to_bell(n, rng) for n in (1, 10, 100, 1000)]
    assert gaps[0] > 0.1 and gaps[-1] < 0.015
    return "distance to the bell: " + " → ".join(f"{g:.3f}" for g in gaps)


def breaks(rng):
    """Pareto with exponent 1.5: finite mean (3), infinite variance."""
    def spread(n):
        z = math.sqrt(n) * ((1 + rng.pareto(1.5, size=(1000, n))).mean(axis=1) - 3)
        return np.subtract(*np.percentile(z, [75, 25]))

    small, large = spread(100), spread(10000)
    assert large > 1.6 * small
    return f"infinite variance: the spread should settle, it grows from {small:.1f} to {large:.1f}"
```
<!-- /code -->

## Où ça casse

La variance doit être **finie**. Pour une loi de Pareto d'exposant 1,5, la moyenne normalisée ne se stabilise jamais : sa dispersion grandit avec $`n`$. De plus, le théorème décrit le centre de la distribution. Il dit peu de chose des événements très rares à $`n`$ fixé.

## Où l'IA s'en sert

- **Les barres d'erreur :** le « ± 1,96 erreur standard » d'un test vient d'ici. Indiquez-le toujours.
- **Les couches larges :** un neurone qui additionne beaucoup d'entrées indépendantes est presque gaussien à l'initialisation.
- **Le bruit des gradients** est souvent supposé gaussien pour cette raison. Plusieurs études observent des valeurs extrêmes plus fréquentes, et ce modèle échoue alors.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py central_limit` · [theorem.py](theorem.py)

**Théorème suivant :** [L'inégalité de Hoeffding](../../3_probability/hoeffding/README.fr.md)
<!-- /bottom -->
