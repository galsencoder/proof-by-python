# Les moindres carrés sont une projection

<!-- top -->
[Algèbre linéaire](../../../README.fr.md#algèbre-linéaire) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Le meilleur ajustement est l'ombre des données sur l'espace des prédictions possibles.**

## Énoncé

Soit $`A`$ une matrice $`m \times n`$ dont les colonnes sont linéairement indépendantes, et $`b \in \mathbb{R}^m`$. La fonction $`x \mapsto \lVert b - Ax \rVert^2`$ a un seul minimum :

```math
\hat{x} = (A^\top A)^{-1} A^\top b
```

C'est le seul vecteur dont le résidu $`b - A\hat{x}`$ est orthogonal à toutes les colonnes de $`A`$.

## Démonstration

**La formule a un sens.** Si $`A^\top A x = 0`$, alors $`\lVert Ax \rVert^2 = x^\top A^\top A x = 0`$. Donc $`Ax = 0`$, puis $`x = 0`$ car les colonnes sont indépendantes. Ainsi $`A^\top A`$ est inversible.

**L'orthogonalité.** Par définition de $`\hat{x}`$, on a $`A^\top (b - A\hat{x}) = A^\top b - A^\top A \hat{x} = 0`$. Réciproquement, cette équation n'a qu'une solution.

**Pythagore.** Pour tout $`x`$, on écrit $`b - Ax = (b - A\hat{x}) + A(\hat{x} - x)`$. Le premier morceau est orthogonal aux colonnes de $`A`$, et le second est une combinaison de ces colonnes. Donc

```math
\lVert b - Ax \rVert^2 = \lVert b - A\hat{x} \rVert^2 + \lVert A(\hat{x} - x) \rVert^2
```

Le dernier terme est positif, sauf si $`A(\hat{x} - x) = 0`$, c'est-à-dire $`x = \hat{x}`$. ∎

![Les moindres carrés sont une projection](figure.svg)

*Le résidu rencontre la droite des prédictions à angle droit.*

## Code

<!-- code -->
```python
import numpy as np


def solve(A, b):
    """The normal equations. Fine for a demonstration; prefer QR or SVD in production."""
    return np.linalg.solve(A.T @ A, A.T @ b)


def check(rng):
    A, b = rng.normal(size=(50, 4)), rng.normal(size=50)
    x = solve(A, b)
    residual = b - A @ x
    assert np.abs(A.T @ residual).max() < 1e-12, "the residual is not orthogonal to the columns"
    for _ in range(1000):
        y = x + rng.normal(size=4) * 10 ** rng.uniform(-4, 1)
        distance = residual @ residual + np.sum((A @ (x - y)) ** 2)
        assert np.isclose(np.sum((b - A @ y) ** 2), distance)  # Pythagoras
    return "residual ⟂ columns, and Pythagoras holds for 1,000 rivals"


def breaks(rng):
    a = rng.normal(size=20)
    A, b = np.column_stack([a, 2 * a]), rng.normal(size=20)
    x, y = np.linalg.pinv(A) @ b, np.linalg.pinv(A) @ b + np.array([200.0, -100.0])
    assert np.isclose(np.sum((b - A @ x) ** 2), np.sum((b - A @ y) ** 2))
    return "dependent columns: weights 200 apart give the same error"
```
<!-- /code -->

## Où ça casse

Avec des colonnes dépendantes, la meilleure prédiction $`A\hat{x}`$ reste unique, mais **les poids ne le sont plus**. Si une colonne est le double d'une autre, on peut déplacer du poids de l'une à l'autre sans fin et sans changer l'erreur. Lire ces poids comme des « importances » n'a aucun sens. Le même problème existe, plus discret, quand deux variables sont presque dépendantes.

## Où l'IA s'en sert

- **La régression linéaire**, et la dernière couche d'un réseau entraîné avec une perte quadratique.
- **Les sondes linéaires :** on ajuste une application linéaire sur des représentations figées pour voir ce qu'elles contiennent.
- **Les modèles surparamétrés** ont des colonnes dépendantes : beaucoup de poids collent parfaitement aux données, et c'est l'algorithme qui choisit.

<!-- bottom -->
---

**Utilisé par :** [Le théorème de Gauss–Markov](../../4_statistics/gauss_markov/README.fr.md)

**Vérifiez vous-même :** `python prove.py least_squares` · [theorem.py](theorem.py)

**Théorème suivant :** [La méthode de la puissance converge](../../1_linear_algebra/power_iteration/README.fr.md)
<!-- /bottom -->
