# Softmax maximise le score plus l'entropie

<!-- top -->
[Théorie de l'information](../../../README.fr.md#théorie-de-linformation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Softmax n'est pas une formule arbitraire. C'est la réponse exacte à une question simple.**

## Énoncé

Soit $`s \in \mathbb{R}^n`$ des scores et $`T > 0`$ une température. Parmi tous les vecteurs de probabilité $`p`$, la fonction

```math
F(p) = \sum_i p_i s_i + T \, H(p), \qquad H(p) = - \sum_i p_i \log p_i
```

atteint son maximum en un seul point,

```math
p_i^\star = \frac{e^{s_i / T}}{\sum_j e^{s_j / T}}
```

et ce maximum vaut $`T \log \sum_j e^{s_j / T}`$.

## Démonstration

Soit $`Z = \sum_j e^{s_j / T}`$, de sorte que $`p_i^\star = e^{s_i / T} / Z`$, c'est-à-dire $`s_i = T \log p_i^\star + T \log Z`$. On remplace $`s_i`$ dans $`F`$, pour un vecteur de probabilité $`p`$ quelconque :

```math
F(p) = T \sum_i p_i \log p_i^\star + T \log Z - T \sum_i p_i \log p_i = T \log Z - T \, \mathrm{KL}(p \,\|\, p^\star)
```

D'après [l'inégalité de Gibbs](../gibbs_inequality/README.fr.md), la divergence KL n'est jamais négative, et elle est nulle seulement quand $`p = p^\star`$. Donc $`F(p) \le T \log Z`$, avec égalité seulement en $`p^\star`$. ∎

Aucune dérivée n'a été nécessaire.

![Softmax maximise le score plus l'entropie](figure.svg)

*Les mêmes scores à trois températures : de presque certain à presque uniforme.*

## Code

<!-- code -->
```python
import numpy as np


def softmax(scores, temperature):
    z = np.exp((scores - scores.max()) / temperature)
    return z / z.sum()


def objective(p, scores, temperature):
    """Average score + temperature × entropy."""
    return p @ scores - temperature * np.sum(p * np.log(np.maximum(p, 1e-300)), axis=-1)


def check(rng):
    for temperature in (0.2, 1.0, 5.0):
        for _ in range(100):
            scores = rng.normal(size=7)
            best = objective(softmax(scores, temperature), scores, temperature)
            assert np.isclose(best, temperature * np.log(np.sum(np.exp(scores / temperature))))
            assert np.all(objective(rng.dirichlet(np.ones(7), size=1000), scores, temperature) <= best)
    return "300 score vectors × 1,000 rivals: softmax is never beaten"


def breaks(rng):
    """At temperature 0 with a tie, the best distribution is no longer unique."""
    scores = np.array([2.0, 2.0, 0.0])
    first, second = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert objective(first, scores, 0) == objective(second, scores, 0) == 2
    nearly = [softmax(scores + [e, 0, 0], 1e-3)[0] for e in (-0.01, 0.01)]
    return f"near temperature 0: moving one score by 0.02 moves its probability from {nearly[0]:.0%} to {nearly[1]:.0%}"
```
<!-- /code -->

## Où ça casse

À $`T = 0`$, il ne reste que le score moyen. Si deux choix sont à égalité, tous leurs mélanges sont optimaux, et le maximum n'est plus unique. Juste au-dessus de 0, la réponse est unique mais fragile : un changement minuscule des scores déplace presque toute la probabilité. C'est une des raisons pour lesquelles une « température 0 » ne donne pas toujours des réponses identiques en pratique.

## Où l'IA s'en sert

- **Le tirage d'un modèle de langue :** la température est exactement ce $`T`$.
- **Les poids d'attention** sont un softmax des scores entre une requête et les clés.
- **L'apprentissage par renforcement avec entropie** maximise ce même objectif, et trouve des politiques softmax.
- **La physique statistique** l'appelle la loi de Boltzmann.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)

**Vérifiez vous-même :** `python prove.py softmax_max_entropy` · [theorem.py](theorem.py)

**Théorème suivant :** [Le théorème de codage de Shannon](../../5_information/source_coding/README.fr.md)
<!-- /bottom -->
