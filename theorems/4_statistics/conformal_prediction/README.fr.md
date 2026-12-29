# La prédiction conforme

<!-- top -->
[Statistiques](../../../README.fr.md#statistiques) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Mettez un intervalle garanti autour de n'importe quelle boîte noire, avec un tri et un comptage.**

## Énoncé

Soit $`S_1, \dots, S_n`$ les scores de $`n`$ exemples de calibration (par exemple $`|y - \text{prédiction}|`$) et $`S_{n+1}`$ le score d'un nouvel exemple. On suppose les $`n + 1`$ scores **échangeables** : les mélanger ne change pas leur loi jointe. Pour $`0 < \alpha < 1`$, soit $`k = \lceil (n + 1)(1 - \alpha) \rceil`$ et $`\hat{q}`$ le $`k`$-ième plus petit score de calibration, ou $`+\infty`$ si $`k > n`$. Alors

```math
\mathbb{P}(S_{n+1} \le \hat{q}) \ge 1 - \alpha
```

Si les scores sont presque sûrement distincts, cette probabilité est aussi au plus $`1 - \alpha + \frac{1}{n + 1}`$.

## Démonstration

Si $`k > n`$, le seuil est infini et le premier résultat est évident. Supposons $`k \le n`$.

**Sans égalité.** Le nouveau score vérifie $`S_{n+1} \le \hat{q}`$ exactement quand il est parmi les $`k`$ plus petits des $`n + 1`$ scores. Par échangeabilité, son rang a la même chance d'être $`1, 2, \dots, n + 1`$. Donc

```math
\mathbb{P}(S_{n+1} \le \hat{q}) = \frac{k}{n + 1}
```

Par définition de $`k`$, on a $`(n + 1)(1 - \alpha) \le k < (n + 1)(1 - \alpha) + 1`$. En divisant par $`n + 1`$, on obtient les deux bornes. Si $`k > n`$, la probabilité vaut $`1`$, et alors $`1 - \alpha > n / (n+1)`$ : la borne supérieure reste vraie.

**Avec des égalités,** on départage au hasard, ce qui garde l'échangeabilité. Si le rang est au plus $`k`$ après ce tirage, alors $`S_{n+1} \le \hat{q}`$ reste vrai : la probabilité est au moins $`k / (n + 1)`$. ∎

On n'a rien supposé sur le modèle ni sur la loi des données.

![La prédiction conforme](figure.svg)

*La garantie est exacte tant que rien ne change. Quand les données changent, elle s'effondre sans bruit.*

## Code

<!-- code -->
```python
import math

import numpy as np


def threshold(scores, alpha):
    """The k-th smallest calibration score, with k = ⌈(n + 1)(1 − α)⌉."""
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def coverage(rng, shift=0.0, n=99, alpha=0.1, repeats=20000):
    """A terrible model: it always answers 0, while y depends on x. Score = |y − prediction|."""
    draw = lambda size, s: np.exp(rng.normal(s, 1, size=size)) + rng.normal(size=size)
    calibration, test = np.abs(draw((repeats, n), 0.0)), np.abs(draw(repeats, shift))
    return np.mean([t <= threshold(c, alpha) for c, t in zip(calibration, test)])


def check(rng):
    covered = coverage(rng)
    assert 0.89 < covered < 0.91  # between 1 − α and 1 − α + 1/(n + 1), up to simulation noise
    return f"asked 90%, got {covered:.1%}, with a model that always answers 0"


def breaks(rng):
    covered = coverage(rng, shift=1.0)
    assert covered < 0.75
    return f"the world changes after calibration: coverage falls to {covered:.0%}"
```
<!-- /code -->

## Où ça casse

**L'échangeabilité est tout le contrat.** Si le monde change après la calibration, ou si les données sont une série temporelle, la garantie est perdue. C'est aussi une moyenne : 90 % au total peut cacher 99 % pour un groupe et 60 % pour un autre. Enfin, un mauvais modèle reçoit des intervalles valables, mais si larges qu'ils ne servent à rien.

## Où l'IA s'en sert

- **Médecine, crédit, prévision :** on donne un intervalle garanti plutôt qu'un seul nombre.
- **Classification :** on renvoie un ensemble de réponses possibles. Sa taille montre le doute du modèle.
- **Modèles de langue :** la même idée sert à décider quand un modèle doit s'abstenir.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py conformal_prediction` · [theorem.py](theorem.py)

**Théorème suivant :** [La borne de Cramér–Rao](../../4_statistics/cramer_rao/README.fr.md)
<!-- /bottom -->
