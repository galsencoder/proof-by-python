# La loi des grands nombres

<!-- top -->
[Probabilités](../../../README.fr.md#probabilités) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Avec assez d'échantillons, la moyenne trouve la vérité. Sauf si les valeurs extrêmes pèsent trop lourd.**

## Énoncé

Soit $`X_1, X_2, \dots`$ des variables indépendantes, de même moyenne $`\mu`$ et de même variance finie $`\sigma^2`$, et $`\bar{X}_n`$ la moyenne des $`n`$ premières. Pour tout $`\varepsilon > 0`$,

```math
\mathbb{P}\big( |\bar{X}_n - \mu| \ge \varepsilon \big) \le \frac{\sigma^2}{n \varepsilon^2} \longrightarrow 0
```

## Démonstration

**Markov.** Si $`Y \ge 0`$ et $`c > 0`$, alors $`Y \ge c \, \mathbf{1}_{Y \ge c}`$. En prenant l'espérance, $`\mathbb{P}(Y \ge c) \le \mathbb{E}[Y] / c`$.

**La variance de la moyenne.** Les variables sont indépendantes, donc les variances s'ajoutent :

```math
\mathbb{E}\big[ (\bar{X}_n - \mu)^2 \big] = \frac{1}{n^2} \sum_{i=1}^n \sigma^2 = \frac{\sigma^2}{n}
```

**Bienaymé-Tchebychev.** On applique Markov à $`Y = (\bar{X}_n - \mu)^2`$ avec $`c = \varepsilon^2`$. ∎

C'est la loi faible, avec une vitesse simple. Si seule la moyenne est finie, le résultat reste vrai, mais la preuve est plus longue.

![La loi des grands nombres](figure.svg)

*Les moyennes noires se stabilisent. Les orange, tirées d'une loi de Cauchy, continuent de sauter.*

## Code

<!-- code -->
```python
import numpy as np


def miss_rate(draw, mean, n, eps, repeats=4000):
    """How often the average of n draws is at least eps away from the mean."""
    return np.mean(np.abs(draw(size=(repeats, n)).mean(axis=1) - mean) >= eps)


def check(rng):
    eps, rates = 0.2, []
    for n in (25, 100, 400, 1600):
        rate = miss_rate(rng.exponential, 1.0, n, eps)  # mean 1, variance 1
        assert rate <= 1 / (n * eps**2)
        rates.append(rate)
    assert rates[-1] == 0
    return "chance to miss by 0.2: " + " → ".join(f"{r:.1%}" for r in rates)


def breaks(rng):
    few = miss_rate(rng.standard_cauchy, 0.0, 10, 1.0)
    many = miss_rate(rng.standard_cauchy, 0.0, 2000, 1.0)
    assert abs(few - 0.5) < 0.05 and abs(many - 0.5) < 0.05
    return f"Cauchy: misses {few:.0%} of the time with 10 draws, {many:.0%} with 2,000"
```
<!-- /code -->

## Où ça casse

La loi de Cauchy ressemble à une cloche mais n'a **pas de moyenne**. La moyenne de $`n`$ tirages de Cauchy suit exactement la même loi qu'un seul tirage : ajouter des données n'apporte rien. L'indépendance compte aussi. Un million de copies d'une même mesure restent une seule mesure.

## Où l'IA s'en sert

- **Les gradients par lots** estiment le gradient sur toutes les données.
- **La précision sur un jeu de test** est une moyenne : plus le jeu est grand, plus elle est fiable.
- **Les méthodes de Monte-Carlo** remplacent une intégrale par une moyenne. À variance fixée, l'erreur diminue comme $`1/\sqrt{n}`$, quelle que soit la dimension.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py law_of_large_numbers` · [theorem.py](theorem.py)

**Théorème suivant :** [La décomposition biais–variance](../../4_statistics/bias_variance/README.fr.md)
<!-- /bottom -->
