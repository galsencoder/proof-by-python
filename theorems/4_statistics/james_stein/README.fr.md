# Le paradoxe de James–Stein

<!-- top -->
[Statistiques](../../../README.fr.md#statistiques) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Pour estimer le prix du riz, la hauteur d'une tour et la vitesse d'une voiture, on gagne à mélanger les trois.**

## Énoncé

Soit $`X \sim \mathcal{N}(\theta, I_d)`$ avec $`d \ge 3`$ et $`\theta`$ inconnu. On pose

```math
\delta(X) = \left( 1 - \frac{d - 2}{\lVert X \rVert^2} \right) X
```

Alors, pour **tout** $`\theta \in \mathbb{R}^d`$,

```math
\mathbb{E} \lVert \delta(X) - \theta \rVert^2 < \mathbb{E} \lVert X - \theta \rVert^2 = d
```

## Démonstration

**Le lemme de Stein.** Si $`X_i \sim \mathcal{N}(\theta_i, 1)`$ et si $`h`$ est assez régulière, une intégration par parties contre la densité gaussienne donne

```math
\mathbb{E}[(X_i - \theta_i) h(X)] = \mathbb{E}[\partial_i h(X)]
```

**On développe l'erreur.** Soit $`c = d - 2`$. Alors

```math
\mathbb{E} \lVert \delta(X) - \theta \rVert^2 = d - 2c \; \mathbb{E}\left[ \sum_i (X_i - \theta_i) \frac{X_i}{\lVert X \rVert^2} \right] + c^2 \; \mathbb{E}\left[ \frac{1}{\lVert X \rVert^2} \right]
```

**On applique le lemme** avec $`h(X) = X_i / \lVert X \rVert^2`$ :

```math
\sum_i \partial_i \left( \frac{X_i}{\lVert X \rVert^2} \right) = \sum_i \left( \frac{1}{\lVert X \rVert^2} - \frac{2 X_i^2}{\lVert X \rVert^4} \right) = \frac{d - 2}{\lVert X \rVert^2}
```

**On rassemble**, avec $`c = d - 2`$ :

```math
\mathbb{E} \lVert \delta(X) - \theta \rVert^2 = d - (d - 2)^2 \; \mathbb{E}\left[ \frac{1}{\lVert X \rVert^2} \right] < d
```

Pour $`d \ge 3`$, la dernière espérance est finie et positive, et la singularité en 0 est assez douce pour appliquer le lemme. ∎

![Le paradoxe de James–Stein](figure.svg)

*James–Stein reste sous la ligne pointillée quelle que soit la vraie valeur. Avec plus de moyennes, le gain grandit.*

## Code

<!-- code -->
```python
import numpy as np


def james_stein(x):
    d = x.shape[-1]
    return (1 - (d - 2) / np.sum(x**2, axis=-1, keepdims=True)) * x


def risks(theta, rng, repeats=200000):
    """Mean squared errors, per coordinate: the obvious estimator, then James–Stein."""
    x = theta + rng.normal(size=(repeats, len(theta)))
    return np.mean((x - theta) ** 2, axis=0), np.mean((james_stein(x) - theta) ** 2, axis=0)


def check(rng):
    results = []
    for size in (0.0, 1.0, 3.0, 10.0):
        obvious, stein = risks(np.full(10, size) / np.sqrt(10), rng)
        assert stein.sum() < obvious.sum()
        results.append(stein.sum())
    return "total error in dimension 10, obvious = 10, James–Stein = " + ", ".join(f"{r:.1f}" for r in results)


def breaks(rng):
    """The total improves, but one particular coordinate can get worse."""
    obvious, stein = risks(np.array([4.0] + [0.0] * 9), rng)
    assert stein.sum() < obvious.sum() and stein[0] > 1.5 * obvious[0]
    return f"a single coordinate can lose: its error goes from {obvious[0]:.1f} to {stein[0]:.1f}"
```
<!-- /code -->

## Où ça casse

- **En dimension 1 ou 2**, le gain disparaît : on ne peut pas battre partout l'estimateur évident.
- **Seule l'erreur totale s'améliore.** Une coordonnée, prise seule, peut devenir bien pire. Dans la vérification, une grande valeur entourée de zéros est tirée du mauvais côté.

Le paradoxe est donc moins étrange qu'il n'en a l'air. Une tour n'apprend rien sur le prix du riz. Le gain vient de la somme des erreurs.

## Où l'IA s'en sert

- **La régularisation des poids et la régression ridge** suivent la même idée : rapprocher de zéro, accepter un peu de biais, et baisser l'erreur totale.
- **Les modèles bayésiens empiriques** et hiérarchiques rapprochent beaucoup d'estimations bruitées d'une valeur commune.
- **Beaucoup de petits groupes :** un classement d'écoles, d'hôpitaux ou de joueurs est plus fiable après cet ajustement.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py james_stein` · [theorem.py](theorem.py)

**Théorème suivant :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)
<!-- /bottom -->
