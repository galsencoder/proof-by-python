# L'inégalité de Hoeffding

<!-- top -->
[Probabilités](../../../README.fr.md#probabilités) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Pour des quantités bornées, le risque d'une grande erreur s'effondre à vitesse exponentielle.**

## Énoncé

Soit $`X_1, \dots, X_n`$ des variables indépendantes, de même moyenne $`\mu`$ et à valeurs dans $`[a, b]`$. Pour tout $`\varepsilon > 0`$,

```math
\mathbb{P}\big( |\bar{X}_n - \mu| \ge \varepsilon \big) \le 2 \exp\left( - \frac{2 n \varepsilon^2}{(b - a)^2} \right)
```

## Démonstration

**Une seule variable (lemme de Hoeffding).** Soit $`\psi(s) = \log \mathbb{E}[e^{s(X - \mu)}]`$. Alors $`\psi(0) = 0`$ et $`\psi'(0) = \mathbb{E}[X - \mu] = 0`$. Sa dérivée seconde $`\psi''(s)`$ est la variance de $`X`$ sous une loi repondérée, avec des poids proportionnels à $`e^{sX}`$. Une variable de $`[a, b]`$ est à une distance d'au plus $`(b - a)/2`$ du milieu de l'intervalle : sa variance est au plus $`(b - a)^2 / 4`$. D'après la formule de Taylor,

```math
\psi(s) \le \frac{s^2 (b - a)^2}{8}
```

**La somme.** Pour $`s > 0`$, on applique l'inégalité de Markov à $`e^{s \sum (X_i - \mu)}`$, puis l'indépendance :

```math
\mathbb{P}(\bar{X}_n - \mu \ge \varepsilon) \le e^{-s n \varepsilon} \prod_{i=1}^n \mathbb{E}\big[ e^{s(X_i - \mu)} \big] \le \exp\left( - s n \varepsilon + \frac{n s^2 (b - a)^2}{8} \right)
```

**Le meilleur** $`s`$ est $`4 \varepsilon / (b - a)^2`$, ce qui donne $`\exp(-2 n \varepsilon^2 / (b - a)^2)`$. Le même argument sur $`-X_i`$ traite l'autre côté, d'où le facteur 2. ∎

![L'inégalité de Hoeffding](figure.svg)

*La borne est au-dessus de la réalité, mais elle descend au même genre de vitesse : exponentielle.*

## Code

<!-- code -->
```python
import math

import numpy as np


def bound(n, eps, width=1.0):
    return 2 * math.exp(-2 * n * eps**2 / width**2)


def samples_needed(eps, delta):
    """Test examples needed to know an accuracy within ± eps with probability 1 − delta."""
    return math.ceil(math.log(2 / delta) / (2 * eps**2))


def check(rng):
    for p in (0.5, 0.9, 0.99):
        for n in (20, 100, 500):
            means = rng.binomial(n, p, size=100000) / n
            for eps in (0.05, 0.1, 0.2):
                assert np.mean(np.abs(means - p) >= eps - 1e-12) <= bound(n, eps)
    return f"27 cases under the bound; ±1% at 95% needs {samples_needed(0.01, 0.05):,} examples"


def breaks(rng):
    """A lottery pays 1,000 once in 1,000. Guessing the range from the data gives false certainty."""
    tickets = 1000.0 * (rng.random((20000, 100)) < 0.001)  # true mean: 1
    certain_and_wrong = np.mean(np.ptp(tickets, axis=1) == 0)  # observed range 0, so "error 0"
    assert certain_and_wrong > 0.85
    return f"range guessed from the data: certain and wrong {certain_and_wrong:.0%} of the time"
```
<!-- /code -->

## Où ça casse

L'intervalle $`[a, b]`$ doit être **connu d'avance**. Si on le lit dans les données, les grandes valeurs rares sont invisibles jusqu'au jour où elles arrivent. Dans l'exemple de la loterie, neuf échantillons de 100 billets sur dix ne contiennent que des zéros, et la formule annoncerait une erreur exactement nulle. Les exemples de test doivent aussi être indépendants du modèle : choisir le meilleur de plusieurs modèles sur le même jeu de test casse la garantie.

## Où l'IA s'en sert

- **Quelle taille pour un jeu de test ?** Pour connaître une précision à ±1 % près avec 95 % de confiance, cette borne demande 18 445 exemples. Pour diviser l'erreur par deux, il en faut quatre fois plus.
- **La théorie de l'apprentissage :** les premières bornes de généralisation combinent cette inégalité et une borne d'union.
- **Les bandits :** l'algorithme UCB explore en suivant exactement ce genre de barre d'erreur.

<!-- bottom -->
---

**Utilisé par :** [Le lemme de Johnson–Lindenstrauss](../../3_probability/johnson_lindenstrauss/README.fr.md)

**Vérifiez vous-même :** `python prove.py hoeffding` · [theorem.py](theorem.py)

**Théorème suivant :** [L'inégalité de Jensen](../../3_probability/jensen/README.fr.md)
<!-- /bottom -->
