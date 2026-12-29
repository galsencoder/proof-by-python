# L'inégalité de Pinsker

<!-- top -->
[Théorie de l'information](../../../README.fr.md#théorie-de-linformation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Si deux modèles ont une petite divergence KL, aucune question fermée ne les distingue facilement.**

## Énoncé

Soit $`p`$ et $`q`$ deux lois de probabilité sur un ensemble fini. Leur **variation totale** est le plus grand écart entre les probabilités qu'elles donnent à un même événement :

```math
\mathrm{TV}(p, q) = \max_A |p(A) - q(A)| = \frac{1}{2} \sum_x |p(x) - q(x)|
```

Avec $`\mathrm{KL}`$ mesurée en nats,

```math
\mathrm{TV}(p, q) \le \sqrt{\frac{\mathrm{KL}(p \,\|\, q)}{2}}
```

## Démonstration

Si la KL est infinie ou si $`p = q`$, le résultat est évident. Sinon, $`q(x) > 0`$ partout où $`p(x) > 0`$.

**Le meilleur événement.** Soit $`A`$ l'ensemble où $`p(x) > q(x)`$. On note $`a = p(A)`$ et $`b = q(A)`$. La somme de $`p(x) - q(x)`$ sur $`A`$ vaut $`a - b`$, et sur le complémentaire elle vaut $`-(a - b)`$. Aucun événement ne fait mieux que $`A`$ : les deux formules de la variation totale donnent donc $`a - b`$. Ici $`0 < b < a \le 1`$ et $`b < 1`$.

**Se ramener à une pièce.** On coupe la somme qui définit la KL entre $`A`$ et son complémentaire $`B`$. En notant $`p_A`$ la loi $`p`$ restreinte à $`A`$ et remise à l'échelle,

```math
\mathrm{KL}(p \,\|\, q) = a \log \frac{a}{b} + (1 - a) \log \frac{1 - a}{1 - b} + a \, \mathrm{KL}(p_A \,\|\, q_A) + (1 - a) \, \mathrm{KL}(p_B \,\|\, q_B)
```

où les termes de facteur $`1 - a = 0`$ sont nuls. Les deux derniers termes ne sont jamais négatifs, d'après [l'inégalité de Gibbs](../gibbs_inequality/README.fr.md). Il suffit donc de prouver le résultat pour une pièce.

**La pièce.** On fixe $`a`$. Pour $`t \in (0, 1)`$, soit

```math
h(t) = a \log \frac{a}{t} + (1 - a) \log \frac{1 - a}{1 - t} - 2 (a - t)^2
```

Quand $`a < 1`$, $`h(a) = 0`$, et pour tout $`t`$,

```math
h'(t) = (t - a) \left( \frac{1}{t (1 - t)} - 4 \right)
```

Comme $`t (1 - t) \le \frac{1}{4}`$, le second facteur n'est jamais négatif. Donc $`h`$ décroît avant $`a`$, et $`h(b) \ge h(a) = 0`$. Quand $`a = 1`$, la même dérivée montre que $`h`$ décroît sur $`(0, 1)`$ vers la limite 0, donc $`h(b) \ge 0`$ aussi.

Dans les deux cas, $`\mathrm{KL}(p \,\|\, q) \ge 2 (a - b)^2 = 2 \, \mathrm{TV}(p, q)^2`$. ∎

![L'inégalité de Pinsker](figure.svg)

*Tous les couples sont sous la courbe. Au-delà de KL = 2, la borne ne dit plus rien, car la variation totale vaut au plus 1.*

## Code

<!-- code -->
```python
import numpy as np


def kl(p, q):
    seen = p > 0
    return np.sum(p[seen] * np.log(p[seen] / q[seen]))


def total_variation(p, q):
    """The largest disagreement between p and q about the probability of any event."""
    return 0.5 * np.abs(p - q).sum()


def check(rng):
    tightest = 0
    for _ in range(10000):
        p, q = rng.dirichlet(np.full(6, rng.uniform(0.3, 3)), size=2)
        ratio = total_variation(p, q) / np.sqrt(kl(p, q) / 2)
        assert ratio <= 1
        tightest = max(tightest, ratio)
    p, q = np.array([0.5, 0.5]), np.array([0.501, 0.499])
    near = total_variation(p, q) / np.sqrt(kl(p, q) / 2)
    assert near > 0.9999
    return f"10,000 random pairs reach {tightest:.0%} of the bound, a nearly fair coin {near:.2%}"


def breaks(rng):
    """The converse is false: distributions that almost agree can have a huge KL."""
    p, q = np.array([0.99, 0.01]), np.array([1 - 1e-300, 1e-300])
    assert total_variation(p, q) < 0.011 and kl(p, q) > 6
    return f"no converse: they differ by {total_variation(p, q):.0%} at most, yet KL = {kl(p, q):.1f}"
```
<!-- /code -->

## Où ça casse

- **La réciproque est fausse.** Si $`q`$ ne donne presque aucune chance à une chose que $`p`$ fait 1 % du temps, les deux lois s'accordent à 1 % près sur tous les événements, et la KL peut quand même être aussi grande que l'on veut.
- **La borne devient vide** quand la KL dépasse 2, car la variation totale ne dépasse jamais 1.
- **L'unité compte.** Avec des logarithmes en base 2, il faut d'abord multiplier la KL par $`\ln 2`$.

## Où l'IA s'en sert

- **L'apprentissage par renforcement :** TRPO transforme une borne sur la variation totale entre deux politiques en une borne sur leur KL, plus facile à contrôler.
- **La distillation :** un élève de faible KL avec son professeur donne presque la même probabilité à chaque ensemble de réponses.
- **Les bornes inférieures en théorie de l'apprentissage :** si deux mondes produisent des données de faible KL, aucun algorithme ne peut les distinguer de façon fiable.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)

**Vérifiez vous-même :** `python prove.py pinsker` · [theorem.py](theorem.py)

**Théorème suivant :** [Softmax maximise le score plus l'entropie](../../5_information/softmax_max_entropy/README.fr.md)
<!-- /bottom -->
