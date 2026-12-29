# La limite du pas, 2 / λmax

<!-- top -->
[Calcul et optimisation](../../../README.fr.md#calcul-et-optimisation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Une limite nette sépare le taux d'apprentissage qui marche de celui qui explose.**

## Énoncé

Soit $`f(x) = \frac{1}{2} x^\top A x`$ avec $`A`$ symétrique définie positive, de valeurs propres $`0 < \lambda_1 \le \dots \le \lambda_n`$. La descente de gradient de pas constant $`\eta`$ converge vers le minimum depuis tout point de départ si et seulement si

```math
0 < \eta < \frac{2}{\lambda_n}
```

## Démonstration

Le gradient est $`Ax`$, donc $`x_{k+1} = (I - \eta A) x_k`$. D'après le [théorème spectral](../../1_linear_algebra/spectral_theorem/README.fr.md), on se place dans la base des vecteurs propres de $`A`$. Chaque coordonnée évolue seule :

```math
x_k^{(i)} = (1 - \eta \lambda_i)^k \, x_0^{(i)}
```

Elle tend vers 0 pour tout départ si et seulement si $`|1 - \eta \lambda_i| < 1`$, c'est-à-dire $`0 < \eta \lambda_i < 2`$. Toutes les coordonnées doivent vérifier cette condition, et la plus grande valeur propre est la plus stricte : $`0 < \eta < 2 / \lambda_n`$. ∎

**Le meilleur pas.** La coordonnée la plus lente est multipliée par $`\max_i |1 - \eta \lambda_i|`$ à chaque étape. Ce nombre est minimal quand les deux extrêmes sont égaux : $`1 - \eta \lambda_1 = \eta \lambda_n - 1`$. Alors $`\eta = 2 / (\lambda_1 + \lambda_n)`$ et, avec $`\kappa = \lambda_n / \lambda_1`$, le facteur vaut $`(\kappa - 1) / (\kappa + 1)`$.

![La limite du pas, 2 / λmax](figure.svg)

*Trois pas qui diffèrent de quelques pour cent : convergence, surplace, explosion.*

## Code

<!-- code -->
```python
import numpy as np


def run(A, x, step, steps=3000):
    for _ in range(steps):
        x = x - step * A @ x
        if np.linalg.norm(x) > 1e12:
            break
    return np.linalg.norm(x)


def check(rng):
    for _ in range(20):
        B = rng.normal(size=(8, 5))
        A, x = B.T @ B, rng.normal(size=5)
        limit = 2 / np.linalg.eigvalsh(A)[-1]
        assert run(A, x, 0.98 * limit) < 1e-6
        assert run(A, x, 1.02 * limit) > 1e6
    return "20 problems: 2% below the limit converges, 2% above explodes"


def breaks(rng):
    """f(x) = log cosh x has curvature 1 at its minimum, so the 'limit' is 2. Take 2.5."""
    x, path = 0.1, []
    for _ in range(1000):
        x = x - 2.5 * np.tanh(x)
        path.append(x)
    assert 0.5 < min(np.abs(path[-100:])) and max(np.abs(path)) < 3
    return f"not quadratic: step 2.5 > 2 never explodes, it bounces at ±{abs(x):.2f}"
```
<!-- /code -->

## Où ça casse

La courbure d'une fonction quadratique est la même partout. Ailleurs, elle change, et dépasser la limite ne veut pas toujours dire exploser. Avec $`f(x) = \log \cosh x`$ et un pas de 2,5, au-dessus de la limite de 2 au minimum, on finit par osciller sans s'éloigner. Les réseaux entraînés par descente de gradient complète sont souvent observés près de cette limite : c'est la **frontière de stabilité**.

## Où l'IA s'en sert

- **Les pics de perte** avec un taux élevé signifient souvent que la courbure maximale a dépassé $`2/\eta`$.
- **La montée progressive du taux** laisse au réseau le temps de quitter les zones très courbées.
- **Le préconditionnement**, dont Adam est une approximation, cherche à rapprocher toutes les courbures pour que $`\kappa`$ soit petit.

<!-- bottom -->
---

**La preuve utilise :** [Le théorème spectral](../../1_linear_algebra/spectral_theorem/README.fr.md)

**Vérifiez vous-même :** `python prove.py step_size_limit` · [theorem.py](theorem.py)

**Théorème suivant :** [Le théorème central limite](../../3_probability/central_limit/README.fr.md)
<!-- /bottom -->
