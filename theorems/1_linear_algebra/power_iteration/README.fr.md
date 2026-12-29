# La méthode de la puissance converge

<!-- top -->
[Algèbre linéaire](../../../README.fr.md#algèbre-linéaire) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Multipliez un vecteur par la même matrice encore et encore : il se tourne vers le vecteur propre dominant.**

## Énoncé

Soit $`A`$ réelle symétrique, de valeurs propres $`|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|`$ et de vecteurs propres orthonormés $`q_i`$. On part de $`x_0`$ avec $`q_1^\top x_0 \ne 0`$, et $`\theta_k`$ est l'angle entre $`A^k x_0`$ et la droite engendrée par $`q_1`$. Alors

```math
\tan \theta_k \le \left| \frac{\lambda_2}{\lambda_1} \right|^k \tan \theta_0
```

## Démonstration

D'après le [théorème spectral](../spectral_theorem/README.fr.md), on écrit $`x_0 = \sum_i c_i q_i`$ avec $`c_1 \ne 0`$. Alors $`A^k x_0 = \sum_i c_i \lambda_i^k q_i`$.

La tangente de l'angle avec $`q_1`$ est la longueur de la partie orthogonale à $`q_1`$, divisée par celle de la partie portée par $`q_1`$ :

```math
\tan^2 \theta_k = \frac{\sum_{i \ge 2} c_i^2 \lambda_i^{2k}}{c_1^2 \lambda_1^{2k}} \le \left( \frac{\lambda_2}{\lambda_1} \right)^{2k} \frac{\sum_{i \ge 2} c_i^2}{c_1^2} = \left( \frac{\lambda_2}{\lambda_1} \right)^{2k} \tan^2 \theta_0
```

Il reste à prendre la racine carrée. ∎

![La méthode de la puissance converge](figure.svg)

*L'écart entre les deux plus grandes valeurs propres fixe la vitesse. Un rapport proche de 1 est lent.*

## Code

<!-- code -->
```python
import numpy as np


def tangent(x, q):
    """Tangent of the angle between x and the unit vector q."""
    along = q @ x
    return np.linalg.norm(x - along * q) / abs(along)


def check(rng):
    Q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    values = np.array([3.0, -2.4, 2.0, 1.0, -0.5, 0.1])
    A, x = Q @ np.diag(values) @ Q.T, rng.normal(size=6)
    start = tangent(x, Q[:, 0])
    for k in range(1, 61):
        x = A @ x
        x /= np.linalg.norm(x)
        assert tangent(x, Q[:, 0]) <= (2.4 / 3) ** k * start + 1e-12
    return f"angle after 60 steps: {tangent(x, Q[:, 0]):.0e}, below the bound at every step"


def breaks(rng):
    A, x = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([1.0, 0.0])  # eigenvalues 1 and -1
    for _ in range(1000):
        x = A @ x
    assert np.array_equal(x, [1, 0]) and np.array_equal(A @ x, [0, 1])
    return "eigenvalues 1 and −1: the vector flips forever"
```
<!-- /code -->

## Où ça casse

Si $`|\lambda_1| = |\lambda_2|`$, il peut ne pas y avoir de limite. Avec les valeurs propres $`1`$ et $`-1`$, le vecteur alterne sans fin entre deux directions. Le départ compte aussi : si $`q_1^\top x_0 = 0`$ exactement, la direction dominante n'apparaît jamais en calcul exact. Les erreurs d'arrondi la font souvent revenir, par chance.

## Où l'IA s'en sert

- **PageRank** utilise la même idée sur une matrice non symétrique. La preuve demande alors le théorème de Perron–Frobenius.
- **La normalisation spectrale** fait une étape par mise à jour sur $`W^\top W`$ pour estimer la plus grande valeur singulière d'une couche.
- **La courbure maximale** d'un réseau se calcule ainsi, avec des produits hessienne-vecteur et sans la matrice entière.

<!-- bottom -->
---

**La preuve utilise :** [Le théorème spectral](../../1_linear_algebra/spectral_theorem/README.fr.md)

**Vérifiez vous-même :** `python prove.py power_iteration` · [theorem.py](theorem.py)

**Théorème suivant :** [La rétropropagation](../../2_optimization/backpropagation/README.fr.md)
<!-- /bottom -->
