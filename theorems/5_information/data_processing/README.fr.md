# L'inégalité de traitement des données

<!-- top -->
[Théorie de l'information](../../../README.fr.md#théorie-de-linformation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**En traitant des données, on peut perdre de l'information. On ne peut jamais en créer.**

## Énoncé

Soit $`X \to Y \to Z`$ une chaîne de Markov de variables qui prennent un nombre fini de valeurs : sachant $`Y`$, la variable $`Z`$ ne dépend pas de $`X`$. Alors

```math
I(X; Z) \le I(X; Y)
```

où $`I(X; Y) = \mathrm{KL}\big( p(x, y) \,\|\, p(x) p(y) \big)`$ est l'information mutuelle. En particulier $`I(X; f(Y)) \le I(X; Y)`$ pour toute fonction $`f`$. Il y a égalité si et seulement si $`X`$ et $`Y`$ sont indépendantes sachant $`Z`$.

## Démonstration

**La règle de la chaîne.** En multipliant et en divisant dans le logarithme, on coupe la même quantité de deux façons :

```math
I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y) = I(X; Z) + I(X; Y \mid Z)
```

où $`I(X; Z \mid Y)`$ est la moyenne, sur les valeurs $`y`$, de l'information mutuelle de $`X`$ et $`Z`$ sachant $`Y = y`$.

**Deux faits.** Sachant $`Y`$, les variables $`X`$ et $`Z`$ sont indépendantes, donc $`I(X; Z \mid Y) = 0`$. Et $`I(X; Y \mid Z) \ge 0`$, car c'est une moyenne de divergences KL, jamais négatives d'après [l'inégalité de Gibbs](../gibbs_inequality/README.fr.md).

**Conclusion.**

```math
I(X; Y) = I(X; Z) + I(X; Y \mid Z) \ge I(X; Z)
```

L'égalité veut dire $`I(X; Y \mid Z) = 0`$, c'est-à-dire que $`X`$ et $`Y`$ sont indépendantes sachant $`Z`$. ∎

![L'inégalité de traitement des données](figure.svg)

*Un bit recopié encore et encore avec quelques erreurs s'efface peu à peu. Aucune étape suivante ne peut le ramener.*

## Code

<!-- code -->
```python
import numpy as np


def mutual_information(joint):
    """I(X; Y) in bits, from the table joint[x, y]."""
    independent = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    seen = joint > 0
    return np.sum(joint[seen] * np.log2(joint[seen] / independent[seen]))


def check(rng):
    lost = []
    for _ in range(5000):
        joint = rng.dirichlet(np.full(20, 0.3)).reshape(4, 5)  # X and Y
        channel = rng.dirichlet(np.full(6, 0.3), size=5)  # Z given Y
        lost.append(mutual_information(joint) - mutual_information(joint @ channel))
    assert min(lost) >= -1e-12
    return f"5,000 chains X → Y → Z: never a gain, {np.mean(lost):.2f} bit lost on average"


def breaks(rng):
    """The theorem holds, the intuition breaks: processing can make information usable."""
    x = rng.choice([-1.0, 1.0], size=(4000, 2))
    label = x[:, 0] * x[:, 1]  # XOR

    def explained(features):
        """Share of the label's variance explained by the best linear model."""
        A = np.column_stack([features, np.ones(len(features))])
        return 1 - np.var(label - A @ np.linalg.lstsq(A, label, rcond=None)[0]) / np.var(label)

    raw, processed = explained(x), explained(x[:, :1] * x[:, 1:])
    assert raw < 0.01 and processed > 0.999
    return f"information is not usefulness: a linear model explains {raw:.0%}, then {processed:.0%} after one product"
```
<!-- /code -->

## Où ça casse

Le théorème est solide, mais l'intuition « traiter ne sert à rien » est **fausse**. Il compte l'information, pas sa facilité d'usage. Avec deux signes au hasard et leur produit à prédire, une régression linéaire sur les données brutes n'explique rien. Après une seule multiplication, elle explique tout. Un message chiffré contient aussi toute son information, et cela n'aide pas à le lire. La condition de Markov compte également : si $`Z`$ peut consulter une nouvelle source sur $`X`$, elle peut gagner.

## Où l'IA s'en sert

- **Les couches profondes** n'en savent pas plus sur l'entrée que les couches précédentes, pour un réseau sans entrée supplémentaire. Elles rendent l'information plus facile à utiliser.
- **Les pertes sont définitives :** ce qu'un découpage en jetons, un redimensionnement ou une quantification détruit, aucun modèle ne le retrouve à partir de la seule sortie.
- **La vie privée :** la confidentialité différentielle a la même propriété. Traiter un résultat protégé ne peut pas le rendre moins protégé.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)

**Vérifiez vous-même :** `python prove.py data_processing` · [theorem.py](theorem.py)

**Théorème suivant :** [La borne variationnelle (ELBO)](../../5_information/elbo/README.fr.md)
<!-- /bottom -->
