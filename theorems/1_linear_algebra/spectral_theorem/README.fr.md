# Le théorème spectral

<!-- top -->
[Algèbre linéaire](../../../README.fr.md#algèbre-linéaire) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Une matrice symétrique ne fait qu'étirer l'espace le long d'axes perpendiculaires.**

## Énoncé

Soit $`A`$ une matrice réelle symétrique de taille $`n \times n`$. Il existe une matrice orthogonale $`Q`$ et une matrice diagonale réelle $`\Lambda`$ telles que

```math
A = Q \Lambda Q^\top
```

Les colonnes de $`Q`$ sont des vecteurs propres de $`A`$, et les coefficients de $`\Lambda`$ sont les valeurs propres.

## Démonstration

**Trouver un vecteur propre.** La fonction $`x \mapsto x^\top A x`$ est continue et la sphère unité est compacte : elle atteint son maximum en un point $`q`$. Prenons un vecteur unitaire $`v \perp q`$ et marchons sur la sphère de $`q`$ vers $`v`$ :

```math
g(t) = (\cos t \, q + \sin t \, v)^\top A \, (\cos t \, q + \sin t \, v)
```

Comme $`q`$ est un maximum, $`g'(0) = 2 v^\top A q = 0`$. C'est vrai pour tout $`v \perp q`$ : $`Aq`$ n'a donc aucune composante orthogonale à $`q`$. Ainsi $`Aq = \lambda q`$ avec $`\lambda`$ réel.

**Recommencer avec une dimension de moins.** Si $`v \perp q`$, alors $`q^\top A v = (Aq)^\top v = \lambda q^\top v = 0`$. Donc $`A`$ envoie le sous-espace $`q^\perp`$ dans lui-même, et elle y reste symétrique. Par récurrence sur $`n`$, on obtient $`n`$ vecteurs propres orthonormés. On les range dans les colonnes de $`Q`$ : alors $`AQ = Q\Lambda`$, et $`A = Q\Lambda Q^\top`$. ∎

![Le théorème spectral](figure.svg)

*Une matrice symétrique transforme le cercle en ellipse. Les vecteurs propres sont les axes de cette ellipse.*

## Code

<!-- code -->
```python
import numpy as np


def diagonalize(A, sweeps=12):
    """Jacobi's method: rotate two axes at a time until nothing is left off the diagonal."""
    D, Q = A.copy(), np.eye(len(A))
    for _ in range(sweeps):
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                angle = 0.5 * np.arctan2(2 * D[i, j], D[j, j] - D[i, i])
                R = np.eye(len(A))
                R[[i, j], [i, j]] = np.cos(angle)
                R[i, j], R[j, i] = np.sin(angle), -np.sin(angle)
                D, Q = R.T @ D @ R, Q @ R
    return np.diag(D), Q


def check(rng):
    A = rng.normal(size=(6, 6))
    A = A + A.T
    values, Q = diagonalize(A)
    assert np.allclose(Q.T @ Q, np.eye(6)), "Q is not orthogonal"
    error = np.abs(Q @ np.diag(values) @ Q.T - A).max()
    assert error < 1e-10
    return f"A = QΛQᵀ up to {error:.0e}"


def breaks(rng):
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    v = rng.normal(size=(2, 1000))
    cosine = (v * (turn @ v)).sum(0) / (v**2).sum(0)
    assert np.abs(cosine).max() < 1e-12
    return "not symmetric: a quarter turn moves every direction"
```
<!-- /code -->

## Où ça casse

Sans la symétrie, tout peut s'effondrer. Un quart de tour déplace toutes les directions du plan : il n'a aucun vecteur propre réel. Le cisaillement de lignes $`(1, 1)`$ et $`(0, 1)`$ n'a qu'une direction propre : on ne peut pas le diagonaliser, même avec des nombres complexes.

## Où l'IA s'en sert

- **Analyse en composantes principales :** une matrice de covariance est symétrique, donc les données ont toujours des axes principaux perpendiculaires.
- **Paysage de la perte :** la hessienne d'une perte deux fois continûment dérivable est symétrique. Ses valeurs propres sont les courbures.

<!-- bottom -->
---

**Utilisé par :** [La décomposition en valeurs singulières](../../1_linear_algebra/svd/README.fr.md), [La méthode de la puissance converge](../../1_linear_algebra/power_iteration/README.fr.md), [La limite du pas, 2 / λmax](../../2_optimization/step_size_limit/README.fr.md)

**Vérifiez vous-même :** `python prove.py spectral_theorem` · [theorem.py](theorem.py)

**Théorème suivant :** [La décomposition en valeurs singulières](../../1_linear_algebra/svd/README.fr.md)
<!-- /bottom -->
