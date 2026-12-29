# Les réseaux ReLU suivent toute courbe continue

<!-- top -->
[Apprentissage profond](../../../README.fr.md#apprentissage-profond) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**On peut écrire les poids à la main : pas d'entraînement, pas de chance, seulement des plis dans une ligne.**

## Énoncé

Soit $`f : [0, 1] \to \mathbb{R}`$ telle que $`|f(x) - f(y)| \le K |x - y|`$ pour tous $`x, y`$. Pour tout $`n \ge 1`$, il existe un réseau à une couche cachée de $`n`$ neurones ReLU,

```math
g(x) = b + \sum_{i=0}^{n-1} w_i \, \mathrm{relu}\left( x - \frac{i}{n} \right), \qquad \text{avec} \quad \max_{x \in [0, 1]} |f(x) - g(x)| \le \frac{K}{2n}
```

Plus généralement, on peut approcher ainsi toute fonction continue sur $`[0, 1]`$, aussi près que l'on veut.

## Démonstration

**La construction.** Soit $`s_i`$ la pente de la droite qui joint les points du graphe de $`f`$ en $`\frac{i}{n}`$ et $`\frac{i+1}{n}`$. On prend $`b = f(0)`$, $`w_0 = s_0`$ et $`w_i = s_i - s_{i-1}`$. Sur $`[\frac{i}{n}, \frac{i+1}{n}]`$, les $`i + 1`$ premiers neurones sont actifs, donc la pente de $`g`$ est $`w_0 + \dots + w_i = s_i`$. Ainsi $`g`$ est la ligne brisée qui rencontre $`f`$ en chaque $`\frac{i}{n}`$.

**L'erreur.** Soit $`x = \frac{i + t}{n}`$ avec $`t \in [0, 1]`$. Alors $`g(x) = (1 - t) f(\frac{i}{n}) + t f(\frac{i+1}{n})`$, donc

```math
|f(x) - g(x)| \le (1 - t) \left| f(x) - f\left( \tfrac{i}{n} \right) \right| + t \left| f(x) - f\left( \tfrac{i+1}{n} \right) \right| \le (1 - t) \frac{K t}{n} + t \frac{K (1 - t)}{n} = \frac{2 K t (1 - t)}{n} \le \frac{K}{2n}
```

**Toute fonction continue.** Sur $`[0, 1]`$, une fonction continue est uniformément continue. Pour $`\varepsilon > 0`$, on choisit $`n`$ tel que $`|x - y| \le \frac{1}{n}`$ entraîne $`|f(x) - f(y)| \le \varepsilon`$. Le même calcul donne une erreur d'au plus $`\varepsilon`$. ∎

![Les réseaux ReLU suivent toute courbe continue](figure.svg)

*Chaque neurone ajoute un pli à la ligne. Dix plis suivent déjà la courbe de près.*

## Code

<!-- code -->
```python
import numpy as np


def build(f, n):
    """n hidden ReLUs that match f at 0, 1/n, ..., 1. No training: the weights are computed."""
    knots = np.arange(n) / n
    slopes = n * np.diff(f(np.arange(n + 1) / n))
    weights = np.diff(slopes, prepend=0.0)  # each neuron changes the slope at its knot
    return lambda x: f(np.zeros(1))[0] + np.maximum(x[:, None] - knots, 0) @ weights


def check(rng):
    x, errors = np.linspace(0, 1, 5001), []
    f, slope = lambda t: np.sin(6 * t) + np.abs(t - 0.4), 7.0  # changes at most 7 times faster than t
    for n in (10, 50, 250):
        errors.append(np.abs(build(f, n)(x) - f(x)).max())
        assert errors[-1] <= slope / (2 * n)
    return "largest error with 10, 50, 250 neurons: " + ", ".join(f"{e:.4f}" for e in errors)


def breaks(rng):
    """A jump cannot be followed by a continuous function."""
    x, step = np.linspace(0.49, 0.51, 2001), lambda t: (t >= 0.5).astype(float)
    error = np.abs(build(step, 1000)(x) - step(x)).max()
    assert error > 0.49
    return f"not continuous: a step function, 1,000 neurons, error still {error:.2f}"
```
<!-- /code -->

## Où ça casse

- **La continuité.** Un réseau ReLU est continu. Il doit traverser un saut de hauteur 1 : sa plus grande erreur y est d'au moins 1/2, quelle que soit sa taille.
- **Un intervalle fermé.** En dehors de $`[0, 1]`$, le réseau continue tout droit. Il n'extrapole pas.
- **L'existence seulement.** Le théorème ne dit pas que la descente de gradient trouve ces poids, ni que le réseau aura raison sur de nouvelles données. En grande dimension, le nombre de neurones nécessaires peut être énorme.

## Où l'IA s'en sert

- **Une raison de faire confiance à l'architecture,** pas à l'entraînement : si un réseau échoue sur une courbe à une dimension, sa forme est rarement en cause.
- **Les réseaux ReLU sont linéaires par morceaux.** Beaucoup d'outils qui les analysent ou les vérifient partent de là.
- **La profondeur** atteint souvent la même précision avec bien moins de neurones, car les plis se multiplient de couche en couche.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py relu_approximation` · [theorem.py](theorem.py)

**Théorème suivant :** [Le théorème spectral](../../1_linear_algebra/spectral_theorem/README.fr.md)
<!-- /bottom -->
