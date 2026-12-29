# Le lemme de Johnson–Lindenstrauss

<!-- top -->
[Probabilités](../../../README.fr.md#probabilités) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Écrasez au hasard un million de dimensions dans quelques milliers : les distances bougent à peine.**

## Énoncé

Soit $`x_1, \dots, x_N`$ des points de $`\mathbb{R}^d`$ avec $`N \ge 2`$, soit $`0 < \varepsilon < 1`$, et

```math
k > \frac{2 \ln N}{\varepsilon^2 / 4 - \varepsilon^3 / 6}
```

Il existe une application linéaire $`G : \mathbb{R}^d \to \mathbb{R}^k`$ telle que, pour tous $`i, j`$,

```math
(1 - \varepsilon) \lVert x_i - x_j \rVert^2 \le \lVert G x_i - G x_j \rVert^2 \le (1 + \varepsilon) \lVert x_i - x_j \rVert^2
```

La dimension $`k`$ dépend du nombre de points, pas de $`d`$.

## Démonstration

On tire $`G`$ au hasard, avec des coefficients indépendants $`\mathcal{N}(0, 1/k)`$.

**Un seul vecteur.** Si $`u`$ est unitaire, les $`k`$ coordonnées de $`Gu`$ sont indépendantes, de loi $`\mathcal{N}(0, 1/k)`$. Donc $`k \lVert Gu \rVert^2`$ est une somme $`S`$ de $`k`$ carrés de gaussiennes standard, pour laquelle $`\mathbb{E}[e^{sS}] = (1 - 2s)^{-k/2}`$ quand $`s < 1/2`$. L'astuce exponentielle utilisée pour [l'inégalité de Hoeffding](../hoeffding/README.fr.md), avec le meilleur $`s`$, donne

```math
\mathbb{P}(S \ge (1 + \varepsilon) k) \le e^{-\frac{k}{2} (\varepsilon - \ln(1 + \varepsilon))} \qquad \mathbb{P}(S \le (1 - \varepsilon) k) \le e^{-\frac{k}{2} (- \varepsilon - \ln(1 - \varepsilon))}
```

Comme $`\ln(1 + \varepsilon) \le \varepsilon - \frac{\varepsilon^2}{2} + \frac{\varepsilon^3}{3}`$ et $`\ln(1 - \varepsilon) \le - \varepsilon - \frac{\varepsilon^2}{2}`$, les deux sont au plus $`e^{-k (\varepsilon^2/4 - \varepsilon^3/6)}`$.

**Toutes les paires.** On applique cela à $`u = (x_i - x_j) / \lVert x_i - x_j \rVert`$ pour chacune des $`N(N-1)/2`$ paires de points distincts. La probabilité qu'au moins une paire échoue est au plus

```math
N(N - 1) \, e^{-k (\varepsilon^2/4 - \varepsilon^3/6)} < N^2 \cdot N^{-2} = 1
```

La probabilité qu'aucune n'échoue est donc positive, et un bon $`G`$ existe. ∎

**En pratique,** un tirage peut échouer. Doubler $`k`$ rend cette borne plus petite que $`1/N^2`$.

![Le lemme de Johnson–Lindenstrauss](figure.svg)

*La pire erreur sur toutes les paires diminue comme 1/√k, sans jamais dépendre de la dimension de départ.*

## Code

<!-- code -->
```python
import math

import numpy as np


def dimension_needed(points, eps):
    return math.floor(2 * math.log(points) / (eps**2 / 4 - eps**3 / 6)) + 1


def worst_distortion(before, after):
    """Largest relative error on the squared distances between all pairs."""
    pairs = np.triu_indices(len(before), 1)
    d0, d1 = (np.sum((X[pairs[0]] - X[pairs[1]]) ** 2, axis=1) for X in (before, after))
    return np.abs(d1 / d0 - 1).max()


def project(X, k, rng):
    return X @ rng.normal(size=(X.shape[1], k)) / math.sqrt(k)


def check(rng):
    X, eps = rng.normal(size=(50, 5000)) * rng.exponential(size=5000), 0.3
    k = dimension_needed(50, eps)
    worst = np.array([worst_distortion(X, project(X, k, rng)) for _ in range(20)])
    assert worst.min() <= eps  # the lemma says that a good projection exists, not that each one is good
    assert worst_distortion(X, project(X, 2 * k, rng)) <= eps  # twice the size: failure below 1 in 2,500
    return f"5,000 → {k} dimensions: {np.sum(worst <= eps)} of 20 random draws keep all 1,225 distances"


def breaks(rng):
    """Keeping k coordinates at random is not a random projection."""
    X = np.eye(5000)[:50]
    kept = X[:, rng.permutation(5000)[:dimension_needed(50, 0.3)]]
    assert worst_distortion(X, kept) == 1
    return "keeping random coordinates instead: some points become identical"
```
<!-- /code -->

## Où ça casse

La projection doit **mélanger** les coordonnées. En garder $`k`$ au hasard coûte moins cher, mais si la différence entre deux points tient dans une seule coordonnée, on va sans doute la perdre. Le prix en $`\varepsilon`$ est réel aussi : une précision de 1 % demande environ 700 fois plus de dimensions que 30 %. Et seules les distances entre les points choisis sont protégées, pas celles de tous les vecteurs possibles.

## Où l'IA s'en sert

- **La recherche vectorielle :** on peut compresser des représentations au hasard avant de les comparer.
- **La superposition :** un espace de dimension $`k`$ contient un nombre exponentiel de directions presque orthogonales. C'est une explication de la façon dont un réseau range plus de notions qu'il n'a de neurones.
- **Les croquis de matrices** accélèrent les moindres carrés et l'approximation de rang faible sur d'énormes matrices.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Hoeffding](../../3_probability/hoeffding/README.fr.md)

**Vérifiez vous-même :** `python prove.py johnson_lindenstrauss` · [theorem.py](theorem.py)

**Théorème suivant :** [La loi des grands nombres](../../3_probability/law_of_large_numbers/README.fr.md)
<!-- /bottom -->
