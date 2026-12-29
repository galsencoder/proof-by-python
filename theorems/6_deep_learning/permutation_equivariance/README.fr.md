# L'auto-attention ignore l'ordre des mots

<!-- top -->
[Apprentissage profond](../../../README.fr.md#apprentissage-profond) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Pour l'attention seule, « le chien mord l'homme » et « l'homme mord le chien » sont le même sac de mots.**

## Énoncé

Les lignes de $`X \in \mathbb{R}^{n \times d}`$ sont les jetons, et

```math
A(X) = \mathrm{softmax}\left( \frac{X W_Q W_K^\top X^\top}{\sqrt{d_k}} \right) X W_V
```

où le softmax s'applique à chaque ligne. Pour toute matrice de permutation $`P`$,

```math
A(PX) = P A(X)
```

Mélanger les jetons mélange les sorties de la même façon, et ne change rien d'autre.

## Démonstration

Soit $`M(X) = X W_Q W_K^\top X^\top / \sqrt{d_k}`$. Alors $`M(PX) = P M(X) P^\top`$ : le même mélange s'applique aux lignes et aux colonnes.

**Le softmax suit.** Chaque coefficient du softmax par ligne est $`e^{M_{ij}} / \sum_l e^{M_{il}}`$. Mélanger les lignes mélange les résultats. Mélanger les colonnes déplace les coefficients sans changer la somme de chaque ligne. Donc

```math
\mathrm{softmax}(P M P^\top) = P \, \mathrm{softmax}(M) \, P^\top
```

**Les mélanges s'annulent.** Une matrice de permutation vérifie $`P^\top P = I`$, donc

```math
A(PX) = P \, \mathrm{softmax}(M(X)) \, P^\top P X W_V = P \, \mathrm{softmax}(M(X)) \, X W_V = P A(X)
```

∎

**Le réseau entier.** Les couches appliquées à chaque jeton séparément, les connexions résiduelles et la normalisation de couche commutent aussi avec $`P`$. Un Transformer sans positions ni masque a donc la même propriété. Si l'on fait ensuite la moyenne des sorties, le résultat ne dépend plus du tout de l'ordre.

![L'auto-attention ignore l'ordre des mots](figure.svg)

*À force nulle, l'ordre n'a aucun effet. Il devient visible dès que l'on ajoute des positions.*

## Code

<!-- code -->
```python
import numpy as np


def attention(X, weights, causal=False):
    Q, K, V = (X @ W for W in weights)
    scores = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        scores = np.where(np.tri(len(X)) == 1, scores, -np.inf)
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True) @ V


def order_effect(rng, causal=False, positions=0.0, repeats=200):
    """Largest difference between 'shuffle then attend' and 'attend then shuffle'."""
    worst, P = 0, positions * rng.normal(size=(8, 16))
    for _ in range(repeats):
        X, weights, order = rng.normal(size=(8, 16)), rng.normal(size=(3, 16, 16)) / 4, rng.permutation(8)
        before = attention(X[order] + P, weights, causal)
        after = attention(X + P, weights, causal)[order]
        worst = max(worst, np.abs(before - after).max())
    return worst


def check(rng):
    worst = order_effect(rng)
    assert worst < 1e-12
    return f"200 shuffled sentences: the outputs are only shuffled, up to {worst:.0e}"


def breaks(rng):
    mask, positions = order_effect(rng, causal=True), order_effect(rng, positions=1.0)
    assert mask > 0.1 and positions > 0.1
    return f"order becomes visible with a causal mask ({mask:.1f}) or with positions ({positions:.1f})"
```
<!-- /code -->

## Où ça casse

Ce « défaut » est facile à casser, et c'est le but.

- **Une information de position** ajoutée aux jetons, ou aux scores d'attention, rend l'ordre visible.
- **Un masque causal** casse aussi la symétrie : chaque jeton ne voit que les précédents. Un modèle de langue avec masque peut donc apprendre quelque chose de l'ordre, même sans vecteurs de position.

## Où l'IA s'en sert

- **Les encodages de position** (sinusoïdaux, appris, rotatifs) existent à cause de ce théorème.
- **Les ensembles, nuages de points et molécules** n'ont pas d'ordre naturel. Là, cette propriété est exactement ce que l'on veut.
- **Les réseaux de graphes** sont construits autour de la même symétrie.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py permutation_equivariance` · [theorem.py](theorem.py)

**Théorème suivant :** [Les réseaux ReLU suivent toute courbe continue](../../6_deep_learning/relu_approximation/README.fr.md)
<!-- /bottom -->
