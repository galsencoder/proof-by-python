# Pourquoi l'attention divise par √d

<!-- top -->
[Apprentissage profond](../../../README.fr.md#apprentissage-profond) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Une petite racine carrée dans la formule du Transformer empêche l'attention de devenir « tout ou rien ».**

## Énoncé

Soit $`q, k \in \mathbb{R}^d`$ dont les $`2d`$ coordonnées sont indépendantes, toutes de moyenne 0 et de variance 1. Alors

```math
\mathbb{E}[q^\top k] = 0, \qquad \mathrm{Var}(q^\top k) = d, \qquad \mathrm{Var}\left( \frac{q^\top k}{\sqrt{d}} \right) = 1
```

## Démonstration

On écrit $`q^\top k = \sum_{i=1}^d q_i k_i`$. Par indépendance, $`\mathbb{E}[q_i k_i] = \mathbb{E}[q_i] \mathbb{E}[k_i] = 0`$, et

```math
\mathrm{Var}(q_i k_i) = \mathbb{E}[q_i^2 k_i^2] = \mathbb{E}[q_i^2] \, \mathbb{E}[k_i^2] = 1
```

Les $`d`$ termes sont indépendants, donc leurs variances s'ajoutent et donnent $`d`$. Diviser par $`\sqrt{d}`$ divise la variance par $`d`$. ∎

**Pourquoi c'est important.** La dérivée d'une sortie softmax $`a = \mathrm{softmax}(z)`$ est

```math
\frac{\partial a_i}{\partial z_j} = \begin{cases} a_i (1 - a_i) & i = j \\ - a_i a_j & i \ne j \end{cases}
```

Quand les scores sont grands, un poids est proche de 1 et les autres de 0. Toutes ces dérivées sont alors proches de 0, et presque aucun gradient ne passe.

![Pourquoi l'attention divise par √d](figure.svg)

*Sans la division, une seule clé prend presque tout quand la dimension augmente.*

## Code

<!-- code -->
```python
import numpy as np


def softmax(z):
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def attention(d, scale, rng, keys=16, repeats=500):
    """Average weight of the strongest key, for random queries and keys."""
    scores = np.einsum("rkd,rd->rk", rng.normal(size=(repeats, keys, d)), rng.normal(size=(repeats, d)))
    return softmax(scores / scale).max(axis=1).mean()


def check(rng):
    for d in (4, 64, 1024):
        products = np.sum(rng.choice([-1.0, 1.0], size=(10000, d)) * rng.normal(size=(10000, d)), axis=1)
        assert abs(products.var() / d - 1) < 0.06
    raw, scaled = attention(1024, 1, rng), attention(1024, 32, rng)
    assert raw > 0.9 and scaled < 0.35
    return f"variance = d; strongest of 16 weights at d = 1,024: {raw:.0%} raw, {scaled:.0%} divided by √d"


def breaks(rng):
    """If the key is correlated with the query, the scores grow like d, and √d is not enough."""
    q = rng.normal(size=(500, 1024))
    scores = np.einsum("rkd,rd->rk", rng.normal(size=(500, 16, 1024)), q)
    scores[:, 0] = np.sum(q * (0.5 * q + np.sqrt(0.75) * rng.normal(size=q.shape)), axis=1)
    weight = softmax(scores / 32)[:, 0].mean()
    assert weight > 0.99
    return f"a key correlated at 0.5 with the query still takes {weight:.1%} of the weight"
```
<!-- /code -->

## Où ça casse

Le calcul suppose des coordonnées **indépendantes**, comme à l'initialisation. Si une clé est corrélée à la requête, le score grandit comme $`d`$ et non comme $`\sqrt{d}`$ : l'attention redevient très concentrée. Dans un réseau entraîné, cela peut être utile, car l'attention peut se fixer sur un élément. Mais les scores peuvent aussi grandir sans contrôle pendant l'entraînement.

## Où l'IA s'en sert

- **Tous les Transformers** divisent par $`\sqrt{d}`$, où $`d`$ est la dimension d'une tête.
- **La normalisation des requêtes et des clés** garde les scores bornés, même après l'entraînement.
- **Le même raisonnement** fixe la taille des poids de départ. Voir [l'initialisation de He](../he_initialization/README.fr.md).

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py attention_scaling` · [theorem.py](theorem.py)

**Théorème suivant :** [Diffusion : sauter à tout niveau de bruit](../../6_deep_learning/diffusion_closed_form/README.fr.md)
<!-- /bottom -->
