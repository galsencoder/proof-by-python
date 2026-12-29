# La borne de Cramér–Rao

<!-- top -->
[Statistiques](../../../README.fr.md#statistiques) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Les données portent une quantité limitée d'information, et aucune formule sans biais n'en tirera davantage.**

## Énoncé

Soit $`X_1, \dots, X_n`$ des variables indépendantes de densité $`p_\theta`$, où $`\theta`$ est un paramètre réel. **L'information de Fisher** est

```math
I(\theta) = \mathbb{E}_\theta\left[ \left( \frac{\partial}{\partial \theta} \log p_\theta(X) \right)^2 \right]
```

On suppose $`0 < I(\theta) < \infty`$, et que l'on peut échanger les dérivées en $`\theta`$ avec les intégrales ci-dessous. Alors tout estimateur sans biais $`T(X_1, \dots, X_n)`$ de $`\theta`$ vérifie

```math
\mathrm{Var}_\theta(T) \ge \frac{1}{n \, I(\theta)}
```

## Démonstration

Soit $`p_\theta(x) = \prod_i p_\theta(x_i)`$ la densité de $`x = (x_1, \dots, x_n)`$, et $`S = \partial_\theta \log p_\theta(x)`$ le **score**. On remarque que $`\partial_\theta p_\theta = S \, p_\theta`$.

**Le score est de moyenne nulle.** On dérive $`\int p_\theta(x) \, dx = 1`$ et on obtient $`\mathbb{E}[S] = \int S p_\theta \, dx = 0`$. Le score est une somme de $`n`$ termes indépendants de moyenne nulle, donc $`\mathrm{Var}(S) = n I(\theta)`$.

**Sa covariance avec** $`T`$ **vaut 1.** On dérive $`\int T(x) p_\theta(x) \, dx = \theta`$ et on obtient $`\mathbb{E}[T S] = 1`$. Comme $`\mathbb{E}[S] = 0`$, c'est $`\mathrm{Cov}(T, S)`$.

**Cauchy–Schwarz.**

```math
1 = \mathrm{Cov}(T, S)^2 \le \mathrm{Var}(T) \, \mathrm{Var}(S) = \mathrm{Var}(T) \, n I(\theta)
```

On divise par $`n I(\theta)`$. ∎

![La borne de Cramér–Rao](figure.svg)

*Pour des données gaussiennes, la moyenne est exactement sur la borne. La médiane gaspille environ un tiers des données.*

## Code

<!-- code -->
```python
import numpy as np


def check(rng):
    """Mean of a Gaussian with variance 1: the Fisher information is 1, so the bound is 1/n."""
    n, x = 101, rng.normal(size=(40000, 101))
    mean, median, trimmed = (n * v.var() for v in (x.mean(1), np.median(x, 1), np.sort(x, 1)[:, 10:-10].mean(1)))
    assert abs(mean - 1) < 0.03 and median > 1.4 and trimmed > 1.02
    return f"variance ÷ bound: mean {mean:.2f}, trimmed mean {trimmed:.2f}, median {median:.2f}"


def breaks(rng):
    """Uniform on [0, θ]: the support moves with θ, and the proof falls apart."""
    n, theta = 100, 1.0
    estimate = (n + 1) / n * rng.uniform(0, theta, size=(40000, n)).max(axis=1)
    false_bound = theta**2 / n
    assert abs(estimate.mean() - theta) < 1e-3 and estimate.var() < false_bound / 50
    return f"uniform on [0, θ]: unbiased, and {false_bound / estimate.var():.0f} times below the 'bound'"
```
<!-- /code -->

## Où ça casse

L'échange de la dérivée et de l'intégrale n'est pas un détail. Pour la loi uniforme sur $`[0, \theta]`$, l'intervalle lui-même dépend de $`\theta`$, et la preuve échoue. Le maximum, bien ajusté, est sans biais et de variance $`\theta^2 / (n(n+2))`$, très en dessous de ce que la formule permettrait. La borne ne dit rien non plus des estimateurs **biaisés**, qui peuvent être plus précis.

## Où l'IA s'en sert

- **Le maximum de vraisemblance** atteint cette borne quand $`n`$ est grand, sous des conditions de régularité.
- **Le gradient naturel :** l'information de Fisher mesure combien un petit changement des poids modifie les prédictions du modèle, et sert à ajuster les mises à jour.
- **Les plans d'expérience :** on choisit les mesures qui portent le plus d'information.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py cramer_rao` · [theorem.py](theorem.py)

**Théorème suivant :** [Le théorème de Gauss–Markov](../../4_statistics/gauss_markov/README.fr.md)
<!-- /bottom -->
