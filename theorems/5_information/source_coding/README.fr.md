# Le théorème de codage de Shannon

<!-- top -->
[Théorie de l'information](../../../README.fr.md#théorie-de-linformation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Jusqu'où peut-on réduire un fichier ? Jusqu'à son entropie, et pas un bit de moins en moyenne.**

## Énoncé

Soit $`X`$ une variable qui prend un nombre fini de valeurs, de probabilités $`p(x) > 0`$, et d'entropie $`H(X) = - \sum_x p(x) \log_2 p(x)`$. Un **code préfixe** binaire donne à chaque $`x`$ un mot de longueur $`\ell(x)`$, sans qu'aucun mot soit le début d'un autre. Pour tout code préfixe,

```math
\mathbb{E}[\ell(X)] \ge H(X)
```

et il existe un code préfixe tel que $`\mathbb{E}[\ell(X)] < H(X) + 1`$.

## Démonstration

**L'inégalité de Kraft.** Pour tout code préfixe, $`\sum_x 2^{-\ell(x)} \le 1`$. Pour le voir, on lance une pièce équilibrée encore et encore. Les premiers lancers écrivent le mot de $`x`$ avec probabilité $`2^{-\ell(x)}`$. Aucun mot n'en commence un autre : ces événements ne peuvent pas arriver ensemble, et la somme de leurs probabilités est au plus 1.

**La borne inférieure.** Soit $`c = \sum_x 2^{-\ell(x)} \le 1`$ et $`q(x) = 2^{-\ell(x)} / c`$, qui est une loi de probabilité. Alors $`\ell(x) = - \log_2 q(x) - \log_2 c`$, et

```math
\mathbb{E}[\ell(X)] - H(X) = \sum_x p(x) \log_2 \frac{p(x)}{q(x)} - \log_2 c \ge 0
```

car le premier terme est une divergence KL, jamais négative d'après [l'inégalité de Gibbs](../gibbs_inequality/README.fr.md), et $`\log_2 c \le 0`$.

**Un bon code.** Si $`X`$ a au moins deux valeurs, on prend $`\ell(x) = \lceil - \log_2 p(x) \rceil`$. Alors $`\sum_x 2^{-\ell(x)} \le \sum_x p(x) = 1`$. De telles longueurs sont toujours réalisables : on traite les mots du plus court au plus long, en prenant chaque fois un nœud libre de l'arbre binaire à la profondeur $`\ell(x)`$. Il en reste toujours un, car les mots déjà placés occupent une fraction $`\sum 2^{-\ell} < 1`$ de ce niveau. Enfin $`\ell(x) < - \log_2 p(x) + 1`$, et la moyenne donne la borne supérieure. Si $`X`$ n'a qu'une valeur, le mot vide suffit. ∎

![Le théorème de codage de Shannon](figure.svg)

*Coder les lancers un par un coûte un bit entier chacun. Les coder par quatre s'approche de l'entropie.*

## Code

<!-- code -->
```python
import heapq

import numpy as np


def entropy(p):
    return -np.sum(p * np.log2(p))


def huffman_lengths(p):
    """Merge the two rarest groups again and again. Each merge adds one bit to their symbols."""
    heap = [(weight, i, [i]) for i, weight in enumerate(p)]
    lengths = np.zeros(len(p), int)
    heapq.heapify(heap)
    while len(heap) > 1:
        (w1, _, a), (w2, i, b) = heapq.heappop(heap), heapq.heappop(heap)
        lengths[a + b] += 1
        heapq.heappush(heap, (w1 + w2, i, a + b))
    return lengths


def check(rng):
    waste = []
    for _ in range(2000):
        p = rng.dirichlet(np.full(rng.integers(2, 30), 0.5)) + 1e-9
        p /= p.sum()
        lengths = huffman_lengths(p)
        assert np.sum(2.0**-lengths) <= 1 + 1e-12  # Kraft
        waste.append(p @ lengths - entropy(p))
    assert min(waste) >= -1e-12 and max(waste) < 1
    return f"2,000 sources: Huffman wastes between {min(waste):.3f} and {max(waste):.3f} bit"


def breaks(rng):
    """The code a=0, b=1, c=01 is shorter than the entropy, because it cannot be decoded."""
    code, p = {"a": "0", "b": "1", "c": "01"}, np.full(3, 1 / 3)
    average = p @ [len(word) for word in code.values()]
    assert average < entropy(p) and code["a"] + code["b"] == code["c"]
    return f"without the prefix rule: {average:.2f} < {entropy(p):.2f} bits, but '01' means both 'ab' and 'c'"
```
<!-- /code -->

## Où ça casse

La règle qui permet de décoder est essentielle. Avec les mots 0, 1 et 01, la longueur moyenne passe sous l'entropie, mais personne ne peut distinguer « ab » de « c ». L'entropie dépend aussi du **modèle** $`p`$ : un meilleur modèle du texte donne un fichier plus petit. Pour les petits alphabets, on perd jusqu'à un bit par symbole, sauf si l'on code plusieurs symboles ensemble.

## Où l'IA s'en sert

- **Les modèles de langue sont des compresseurs.** Leur perte, en bits par jeton, est la taille de fichier qu'atteindrait un codeur idéal utilisant leurs prédictions.
- **La perplexité** est $`2`$ à la puissance de ce nombre de bits.
- **Les poids quantifiés** sont parfois rangés avec un code de Huffman, car certaines valeurs sont beaucoup plus fréquentes.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)

**Vérifiez vous-même :** `python prove.py source_coding` · [theorem.py](theorem.py)

**Théorème suivant :** [Pourquoi l'attention divise par √d](../../6_deep_learning/attention_scaling/README.fr.md)
<!-- /bottom -->
