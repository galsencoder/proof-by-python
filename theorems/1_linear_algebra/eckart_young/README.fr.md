# Le théorème d'Eckart–Young

<!-- top -->
[Algèbre linéaire](../../../README.fr.md#algèbre-linéaire) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Pour compresser une matrice, gardez ses plus grandes valeurs singulières. Rien de même rang ne fait mieux.**

## Énoncé

Soit $`A = \sum_i \sigma_i u_i v_i^\top`$ une [décomposition en valeurs singulières](../svd/README.fr.md), et $`A_k`$ la somme de ses $`k`$ premiers termes, avec $`k`$ plus petit que le rang de $`A`$. Pour toute matrice $`B`$ de rang au plus $`k`$,

```math
\lVert A - B \rVert_2 \;\ge\; \lVert A - A_k \rVert_2 = \sigma_{k+1}
```

où $`\lVert \cdot \rVert_2`$ est la norme spectrale : le plus grand étirement d'un vecteur unitaire. La troncature $`A_k`$ est aussi le meilleur choix pour la norme de Frobenius.

## Démonstration

**L'erreur de** $`A_k`$. La matrice $`A - A_k = \sum_{i > k} \sigma_i u_i v_i^\top`$ est déjà écrite sous forme de SVD. Sa plus grande valeur singulière est $`\sigma_{k+1}`$.

**Personne ne fait mieux.** Soit $`B`$ de rang au plus $`k`$, avec $`n`$ colonnes. Son noyau est de dimension au moins $`n - k`$. L'espace engendré par $`v_1, \dots, v_{k+1}`$ est de dimension $`k + 1`$. Comme $`(n - k) + (k + 1) > n`$, ces deux sous-espaces ont un vecteur unitaire $`x`$ en commun. Pour ce vecteur, $`Bx = 0`$, donc

```math
\lVert A - B \rVert_2^2 \ge \lVert (A - B) x \rVert^2 = \lVert A x \rVert^2 = \sum_{i=1}^{k+1} \sigma_i^2 (v_i^\top x)^2 \ge \sigma_{k+1}^2 \sum_{i=1}^{k+1} (v_i^\top x)^2 = \sigma_{k+1}^2
```

La dernière étape utilise que $`x`$ est un vecteur unitaire de l'espace engendré par $`v_1, \dots, v_{k+1}`$. Cela prouve le cas spectral. Le cas de Frobenius demande un autre argument, qui n'est pas donné ici. ∎

![Le théorème d'Eckart–Young](figure.svg)

*En orange, la SVD tronquée. En gris, d'autres approximations de même rang. Aucune ne descend plus bas.*

## Code

<!-- code -->
```python
import numpy as np


def truncate(A, k):
    U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] * sigma[:k] @ Vt[:k]


def spectral_norm(A):
    return np.linalg.svd(A, compute_uv=False)[0]


def check(rng):
    A = rng.normal(size=(12, 9))
    sigma, k = np.linalg.svd(A, compute_uv=False), 3
    best = spectral_norm(A - truncate(A, k))
    assert np.isclose(best, sigma[k])
    for _ in range(500):  # rivals: random rank-3 matrices, and small nudges of the winner
        far = rng.normal(size=(12, k)) @ rng.normal(size=(k, 9))
        near = truncate(truncate(A, k) + 0.05 * rng.normal(size=A.shape), k)
        assert min(spectral_norm(A - far), spectral_norm(A - near)) >= sigma[k] - 1e-12
    return f"error = σ₄ = {best:.3f}, and 1,000 rivals do no better"


def breaks(rng):
    """With missing entries filled by zeros, the truncated SVD is no longer the best fit."""
    seen = rng.random((30, 30)) < 0.5
    truth = np.ones((30, 30))  # rank 1, and it fits every seen entry exactly
    guess = truncate(truth * seen, 1)
    error = np.sqrt(np.mean((guess - truth)[seen] ** 2))
    assert error > 0.3
    return f"missing data: a perfect rank-1 fit exists, the SVD misses by {error:.2f}"
```
<!-- /code -->

## Où ça casse

Le théorème mesure l'erreur sur **tous** les coefficients, avec le même poids. S'il en manque, les remplacer par des zéros puis tronquer n'est pas optimal. Dans la vérification, une réponse parfaite de rang 1 existe, et la SVD tronquée la rate. C'est pourquoi les systèmes de recommandation utilisent d'autres algorithmes pour les tableaux incomplets.

## Où l'IA s'en sert

- **Analyse en composantes principales :** projeter des données centrées sur leurs $`k`$ premières composantes, c'est exactement cette troncature.
- **Compresser une couche :** on remplace une matrice de poids par deux matrices fines. La valeur singulière suivante donne le prix à payer.
- **LoRA :** un ajustement de rang faible marche bien quand le changement idéal a des valeurs singulières qui diminuent vite.

<!-- bottom -->
---

**La preuve utilise :** [La décomposition en valeurs singulières](../../1_linear_algebra/svd/README.fr.md)

**Vérifiez vous-même :** `python prove.py eckart_young` · [theorem.py](theorem.py)

**Théorème suivant :** [Les moindres carrés sont une projection](../../1_linear_algebra/least_squares/README.fr.md)
<!-- /bottom -->
