# La décomposition en valeurs singulières

<!-- top -->
[Algèbre linéaire](../../../README.fr.md#algèbre-linéaire) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Toute matrice, quelle que soit sa forme, est une rotation, un étirement, puis une autre rotation.**

## Énoncé

Soit $`A`$ une matrice réelle $`m \times n`$ de rang $`r`$. Il existe des vecteurs orthonormés $`u_1, \dots, u_r`$ de $`\mathbb{R}^m`$, des vecteurs orthonormés $`v_1, \dots, v_r`$ de $`\mathbb{R}^n`$ et des nombres $`\sigma_1 \ge \dots \ge \sigma_r > 0`$ tels que

```math
A = \sum_{i=1}^{r} \sigma_i \, u_i v_i^\top
```

## Démonstration

La matrice $`A^\top A`$ est symétrique. D'après le [théorème spectral](../spectral_theorem/README.fr.md), elle a une base orthonormée de vecteurs propres $`v_1, \dots, v_n`$, de valeurs propres $`\lambda_i`$. Elles ne sont pas négatives, car $`\lambda_i = v_i^\top A^\top A v_i = \lVert A v_i \rVert^2`$. On pose $`\sigma_i = \sqrt{\lambda_i}`$, dans l'ordre décroissant.

**Quand** $`\sigma_i > 0`$, on pose $`u_i = A v_i / \sigma_i`$. Ces vecteurs sont orthonormés :

```math
u_i^\top u_j = \frac{v_i^\top A^\top A v_j}{\sigma_i \sigma_j} = \frac{\lambda_j \, v_i^\top v_j}{\sigma_i \sigma_j} = \begin{cases} 1 & i = j \\ 0 & i \ne j \end{cases}
```

**Quand** $`\sigma_i = 0`$, on a $`\lVert A v_i \rVert = 0`$, donc $`A v_i = 0`$.

Les $`v_i`$ forment une base orthonormée, donc $`\sum_i v_i v_i^\top = I`$. Ainsi

```math
A = A \sum_i v_i v_i^\top = \sum_i (A v_i) v_i^\top = \sum_{\sigma_i > 0} \sigma_i \, u_i v_i^\top
```

Le nombre de termes est la dimension de l'image de $`A`$, c'est-à-dire $`r`$. ∎

![La décomposition en valeurs singulières](figure.svg)

*En dessous d'environ 1e-8, les valeurs calculées en passant par AᵀA ne sont que du bruit d'arrondi.*

## Code

<!-- code -->
```python
import numpy as np


def svd_from_eigenvectors(A):
    """Exactly the construction of the proof, for a matrix of full column rank."""
    values, V = np.linalg.eigh(A.T @ A)
    values, V = values[::-1], V[:, ::-1]
    sigma = np.sqrt(np.maximum(values, 0))
    return A @ V / np.maximum(sigma, 1e-300), sigma, V


def check(rng):
    A = rng.normal(size=(8, 5))
    U, sigma, V = svd_from_eigenvectors(A)
    assert np.allclose(U.T @ U, np.eye(5)), "U is not orthonormal"
    error = np.abs(U @ np.diag(sigma) @ V.T - A).max()
    assert error < 1e-10
    return f"A = UΣVᵀ up to {error:.0e}"


def breaks(rng):
    """The theorem is exact, but squaring A destroys small singular values in floating point."""
    Q1, Q2 = (np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(2))
    A = Q1 @ np.diag([1.0, 1e-10]) @ Q2
    ours, library = svd_from_eigenvectors(A)[1][1], np.linalg.svd(A)[1][1]
    assert abs(library - 1e-10) < 1e-13
    assert abs(ours - 1e-10) > 0.5e-10
    return f"floating point: σ₂ = 1e-10 comes out as {ours:.1e}"
```
<!-- /code -->

## Où ça casse

Le théorème est toujours vrai, mais **la construction de la preuve échoue sur un ordinateur**. Elle utilise $`A^\top A`$, qui met les valeurs singulières au carré. En double précision, tout ce qui est sous environ $`10^{-8} \sigma_1`$ se perd dans les arrondis. Les vraies bibliothèques travaillent directement sur $`A`$. Une preuve juste ne donne pas toujours un bon algorithme.

## Où l'IA s'en sert

- **Compression et LoRA :** on garde les plus grands $`\sigma_i`$ et on jette les autres. Voir le [théorème d'Eckart–Young](../eckart_young/README.fr.md).
- **Pseudo-inverse :** on inverse seulement les $`\sigma_i`$ non nuls pour résoudre les moindres carrés, même avec des colonnes dépendantes.
- **Norme spectrale :** $`\sigma_1`$ est le plus grand étirement qu'une couche peut appliquer à son entrée.

<!-- bottom -->
---

**La preuve utilise :** [Le théorème spectral](../../1_linear_algebra/spectral_theorem/README.fr.md)

**Utilisé par :** [Le théorème d'Eckart–Young](../../1_linear_algebra/eckart_young/README.fr.md)

**Vérifiez vous-même :** `python prove.py svd` · [theorem.py](theorem.py)

**Théorème suivant :** [Le théorème d'Eckart–Young](../../1_linear_algebra/eckart_young/README.fr.md)
<!-- /bottom -->
