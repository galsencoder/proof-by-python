# Le théorème de Gauss–Markov

<!-- top -->
[Statistiques](../../../README.fr.md#statistiques) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Si vous voulez un estimateur linéaire juste en moyenne, rien ne bat les moindres carrés.**

## Énoncé

Soit $`y = X \beta + e`$, où $`X`$ est une matrice fixée $`n \times p`$ de rang $`p`$, $`\mathbb{E}[e] = 0`$ et $`\mathrm{Cov}(e) = \sigma^2 I`$. Soit $`\hat{\beta} = (X^\top X)^{-1} X^\top y`$. Pour tout estimateur linéaire $`\tilde{\beta} = Cy`$ sans biais pour tous les $`\beta`$, la matrice

```math
\mathrm{Cov}(\tilde{\beta}) - \mathrm{Cov}(\hat{\beta})
```

est semi-définie positive. Donc, pour tout vecteur fixé $`a`$, la variance de $`a^\top \tilde{\beta}`$ est au moins celle de $`a^\top \hat{\beta}`$.

## Démonstration

**Sans biais veut dire** $`CX = I`$. En effet, $`\mathbb{E}[Cy] = CX\beta`$ doit être égal à $`\beta`$ pour tout $`\beta`$.

**Comparaison avec les moindres carrés.** Soit $`C_0 = (X^\top X)^{-1} X^\top`$ et $`D = C - C_0`$. Comme $`C_0 X = I`$ aussi, $`DX = 0`$. Donc $`D C_0^\top = D X (X^\top X)^{-1} = 0`$, et

```math
\mathrm{Cov}(\tilde{\beta}) = \sigma^2 C C^\top = \sigma^2 (C_0 + D)(C_0 + D)^\top = \sigma^2 C_0 C_0^\top + \sigma^2 D D^\top = \mathrm{Cov}(\hat{\beta}) + \sigma^2 D D^\top
```

La matrice $`D D^\top`$ est semi-définie positive, car $`a^\top D D^\top a = \lVert D^\top a \rVert^2`$. ∎

![Le théorème de Gauss–Markov](figure.svg)

*Les deux estimateurs sont justes en moyenne. Les moindres carrés sont bien moins dispersés.*

## Code

<!-- code -->
```python
import numpy as np


def ols(X):
    """The matrix C such that the estimate is C @ y."""
    return np.linalg.pinv(X)


def check(rng):
    X, smallest = rng.normal(size=(30, 4)), np.inf
    residual_maker = np.eye(30) - X @ ols(X)
    for _ in range(500):  # every linear unbiased rival is OLS + D with DX = 0
        C = ols(X) + rng.normal(size=(4, 30)) @ residual_maker
        assert np.allclose(C @ X, np.eye(4))
        extra = C @ C.T - ols(X) @ ols(X).T
        smallest = min(smallest, np.linalg.eigvalsh(extra)[0])
    assert smallest > 0
    return "500 unbiased rivals: more variance in every direction"


def breaks(rng):
    """Noise with unequal variances: weighting the data beats ordinary least squares."""
    X, variances = rng.normal(size=(100, 2)), np.logspace(-2, 2, 100)
    W = X.T / variances
    weighted = np.linalg.solve(W @ X, W)
    risk = [np.trace(C * variances @ C.T) for C in (ols(X), weighted)]
    assert np.allclose(weighted @ X, np.eye(2)) and risk[0] > 10 * risk[1]
    return f"unequal noise: weighted least squares has {risk[0] / risk[1]:.0f} times less variance"
```
<!-- /code -->

## Où ça casse

Chaque hypothèse est nécessaire.

- **Un bruit égal et non corrélé.** Si certaines mesures sont beaucoup plus bruitées, leur donner moins de poids reste sans biais et devient bien meilleur.
- **Sans biais.** Acceptez un peu de biais et vous pouvez faire mieux : voyez [l'estimateur de James–Stein](../james_stein/README.fr.md) et la régression ridge.
- **Linéaire.** Avec un bruit aux valeurs extrêmes fréquentes, des estimateurs non linéaires peuvent gagner.

Contrairement à une idée répandue, il n'y a pas besoin de supposer le bruit gaussien.

## Où l'IA s'en sert

- **La régression linéaire** comme référence : avant un modèle complexe, vérifiez qu'il la bat.
- **Les tests A/B** ajustés par des variables sont des régressions linéaires.
- **La raison de la régularisation :** le théorème ne protège les moindres carrés que contre des rivaux sans biais. L'apprentissage automatique cherche souvent ailleurs.

<!-- bottom -->
---

**La preuve utilise :** [Les moindres carrés sont une projection](../../1_linear_algebra/least_squares/README.fr.md)

**Vérifiez vous-même :** `python prove.py gauss_markov` · [theorem.py](theorem.py)

**Théorème suivant :** [Le paradoxe de James–Stein](../../4_statistics/james_stein/README.fr.md)
<!-- /bottom -->
