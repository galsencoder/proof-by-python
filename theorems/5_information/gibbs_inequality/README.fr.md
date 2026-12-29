# L'inégalité de Gibbs : KL ≥ 0

<!-- top -->
[Théorie de l'information](../../../README.fr.md#théorie-de-linformation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Croire à la mauvaise distribution coûte toujours quelque chose. Le prix est nul seulement quand on a raison.**

## Énoncé

Soit $`p`$ et $`q`$ deux lois de probabilité sur un ensemble fini, avec la convention $`0 \log 0 = 0`$. On pose

```math
\mathrm{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)}
```

qui vaut $`+\infty`$ si $`q(x) = 0 < p(x)`$ pour un certain $`x`$. Alors $`\mathrm{KL}(p \,\|\, q) \ge 0`$, avec égalité si et seulement si $`p = q`$.

## Démonstration

Si la valeur est $`+\infty`$, il n'y a rien à prouver. Sinon, soit $`S`$ l'ensemble où $`p(x) > 0`$. Là, $`q(x) > 0`$ aussi. Le logarithme est concave, donc d'après [l'inégalité de Jensen](../../3_probability/jensen/README.fr.md),

```math
- \mathrm{KL}(p \,\|\, q) = \sum_{x \in S} p(x) \log \frac{q(x)}{p(x)} \le \log \sum_{x \in S} p(x) \frac{q(x)}{p(x)} = \log \sum_{x \in S} q(x) \le \log 1 = 0
```

**L'égalité.** Les deux inégalités doivent être des égalités. Le logarithme est strictement concave : la première oblige $`q(x) / p(x)`$ à être une constante $`c`$ sur $`S`$. La seconde oblige $`q`$ à avoir une masse totale de 1 sur $`S`$, donc $`c = 1`$. Alors $`q = p`$ sur $`S`$, et les deux sont nulles ailleurs. ∎

![L'inégalité de Gibbs : KL ≥ 0](figure.svg)

*Les deux courbes touchent zéro au même point, et nulle part ailleurs. Ce ne sont pas les mêmes courbes.*

## Code

<!-- code -->
```python
import numpy as np


def kl(p, q):
    """KL(p ‖ q) in nats. Terms with p = 0 count for nothing."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    seen = p > 0
    with np.errstate(divide="ignore"):
        return np.sum(p[seen] * np.log(p[seen] / q[seen]))


def check(rng):
    pairs = rng.dirichlet(np.ones(8), size=(10000, 2))
    smallest = min(kl(p, q) for p, q in pairs)
    assert smallest > 0
    assert all(abs(kl(p, p)) < 1e-12 for p, _ in pairs[:100])
    return f"10,000 random pairs: the smallest KL is {smallest:.3f}, and KL(p ‖ p) = 0"


def breaks(rng):
    p, r, q = (0.5, 0.5), (0.25, 0.75), (0.1, 0.9)
    assert kl(p, q) > kl(p, r) + kl(r, q) and not np.isclose(kl(p, q), kl(q, p))
    return f"not a distance: straight {kl(p, q):.2f}, with a detour {kl(p, r) + kl(r, q):.2f}"
```
<!-- /code -->

## Où ça casse

KL ressemble à une distance mais **n'en est pas une**. Elle n'est pas symétrique, et un détour peut être plus court que la ligne droite : avec $`p = (0{,}5 ; 0{,}5)`$, $`r = (0{,}25 ; 0{,}75)`$ et $`q = (0{,}1 ; 0{,}9)`$, passer par $`r`$ coûte moins de la moitié. Avec des densités, il faut aussi de la prudence : l'entropie d'une variable continue peut être négative, alors que KL ne l'est jamais.

## Où l'IA s'en sert

- **L'entropie croisée** est l'entropie des données plus $`\mathrm{KL}(\text{données} \,\|\, \text{modèle})`$. Le premier terme ne dépend pas du modèle : l'entraînement minimise donc la KL.
- **Le sens compte.** $`\mathrm{KL}(p \,\|\, q)`$ punit un modèle $`q`$ qui oublie une partie de $`p`$. $`\mathrm{KL}(q \,\|\, p)`$ punit un modèle qui met de la masse là où $`p`$ n'en a pas.
- **La distillation et l'alignement** ajoutent souvent un terme KL pour garder un modèle proche d'une référence.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Jensen](../../3_probability/jensen/README.fr.md)

**Utilisé par :** [L'inégalité de traitement des données](../../5_information/data_processing/README.fr.md), [La borne variationnelle (ELBO)](../../5_information/elbo/README.fr.md), [L'inégalité de Pinsker](../../5_information/pinsker/README.fr.md), [Softmax maximise le score plus l'entropie](../../5_information/softmax_max_entropy/README.fr.md), [Le théorème de codage de Shannon](../../5_information/source_coding/README.fr.md)

**Vérifiez vous-même :** `python prove.py gibbs_inequality` · [theorem.py](theorem.py)

**Théorème suivant :** [L'inégalité de traitement des données](../../5_information/data_processing/README.fr.md)
<!-- /bottom -->
