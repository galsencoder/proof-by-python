# L'initialisation de He

<!-- top -->
[Apprentissage profond](../../../README.fr.md#apprentissage-profond) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Des poids de départ un peu trop petits, et le signal meurt. Un peu trop grands, et il explose.**

## Énoncé

Soit $`h \in \mathbb{R}^n`$ une couche avant activation, et $`y = W \mathrm{relu}(h)`$ la suivante. On suppose que les poids $`W_{ij}`$ sont indépendants, indépendants de $`h`$, de loi symétrique et de variance $`2/n`$. Si chaque coordonnée de $`h`$ a une loi symétrique et si $`\mathbb{E}[h_j^2] = v`$, alors, pour tout $`i`$, $`y_i`$ a aussi une loi symétrique et

```math
\mathbb{E}[y_i^2] = v
```

Le carré moyen reste donc le même à travers toutes les couches.

## Démonstration

On fixe $`i`$. Les poids sont de moyenne 0, indépendants entre eux et de $`h`$. Quand on met la somme au carré, les produits croisés sont de moyenne 0 :

```math
\mathbb{E}[y_i^2] = \sum_{j=1}^n \mathbb{E}[W_{ij}^2] \, \mathbb{E}[\mathrm{relu}(h_j)^2] = \frac{2}{n} \sum_{j=1}^n \mathbb{E}[\mathrm{relu}(h_j)^2]
```

Comme $`h_j`$ est symétrique, ses moitiés positive et négative portent la même énergie, et ReLU ne garde que la première :

```math
\mathbb{E}[\mathrm{relu}(h_j)^2] = \frac{1}{2} \mathbb{E}[h_j^2] = \frac{v}{2}
```

Au total, $`\mathbb{E}[y_i^2] = \frac{2}{n} \cdot n \cdot \frac{v}{2} = v`$.

**La couche suivante.** Changer le signe de la ligne $`i`$ de $`W`$ ne change pas sa loi, et transforme $`y_i`$ en $`-y_i`$. Donc $`y_i`$ est symétrique, et le même argument s'applique à la couche suivante. ∎

![L'initialisation de He](figure.svg)

*L'axe est logarithmique. Avec une variance de 1/n, l'énergie est divisée par deux à chaque couche.*

## Code

<!-- code -->
```python
import numpy as np


def energies(variance, rng, depth=20, width=256, residual=False):
    """Mean square of each layer, starting from an input of mean square 1."""
    h, out = rng.choice([-1.0, 1.0], size=width), []
    for _ in range(depth):
        step = np.sqrt(variance / width) * rng.normal(size=(width, width)) @ np.maximum(h, 0)
        h = h + step if residual else step
        out.append(np.mean(h**2))
    return np.array(out)


def check(rng):
    runs = np.mean([energies(2.0, rng) for _ in range(40)], axis=0)
    assert np.all((runs > 0.7) & (runs < 1.4))
    return f"variance 2/n: energy {runs[-1]:.2f} after 20 layers (it started at 1)"


def breaks(rng):
    small = np.mean([energies(1.0, rng)[-1] for _ in range(20)])
    residual = np.mean([energies(2.0, rng, residual=True)[-1] for _ in range(20)])
    assert small < 1e-4 and residual > 1e5
    return f"after 20 layers: {small:.0e} with variance 1/n, {residual:.0e} with residual connections"
```
<!-- /code -->

## Où ça casse

- **Le facteur 2 appartient à ReLU.** Avec une variance de $`1/n`$, l'énergie est divisée par deux à chaque couche : un million de fois plus petite après 20 couches.
- **Les connexions résiduelles** changent le calcul. Avec $`h + W \mathrm{relu}(h)`$ et une variance de $`2/n`$, l'énergie double à chaque couche. Il faut réduire ou normaliser la branche.
- **C'est une moyenne.** Dans un réseau étroit et très profond, un tirage isolé peut en être loin.

## Où l'IA s'en sert

- **Le choix habituel** pour les réseaux ReLU profonds, tiré de l'article qui a permis d'entraîner de zéro de très profonds réseaux de vision.
- **Les gradients** suivent la même règle dans l'autre sens, avec le nombre de sorties au lieu du nombre d'entrées.
- **Les Transformers** réduisent souvent les poids de départ de leurs branches résiduelles quand il y a plus de couches, pour la raison donnée plus haut.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py he_initialization` · [theorem.py](theorem.py)

**Théorème suivant :** [L'auto-attention ignore l'ordre des mots](../../6_deep_learning/permutation_equivariance/README.fr.md)
<!-- /bottom -->
