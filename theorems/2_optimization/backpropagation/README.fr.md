# La rétropropagation

<!-- top -->
[Calcul et optimisation](../../../README.fr.md#calcul-et-optimisation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Le gradient d'un réseau profond coûte à peu près autant que son calcul, grâce à l'ordre des produits.**

## Énoncé

Soit $`f = f_L \circ \dots \circ f_1`$ une composée d'applications dérivables sur $`\mathbb{R}^n`$, suivie d'une perte scalaire $`\ell`$. Soit $`J_l`$ la jacobienne de $`f_l`$ au point atteint pendant le calcul direct, et $`g = \nabla \ell`$ à la sortie. Alors

```math
\nabla (\ell \circ f)(x) = J_1^\top \big( J_2^\top \cdots (J_L^\top g) \big)
```

Avec des jacobiennes pleines, calculer dans cet ordre demande $`L n^2`$ multiplications. Construire d'abord la jacobienne entière $`J_L \cdots J_1`$ en demande $`(L-1) n^3`$, plus $`n^2`$ pour la perte.

## Démonstration

**La formule.** D'après la règle de la chaîne, la jacobienne de $`f`$ en $`x`$ est $`J_L \cdots J_1`$. La dérivée de $`\ell \circ f`$ est le vecteur ligne $`g^\top J_L \cdots J_1`$. Sa transposée est $`J_1^\top \cdots J_L^\top g`$.

**Le coût.** Le produit de matrices est associatif : tous les ordres donnent le même résultat. En partant de la droite, chaque étape multiplie une matrice $`n \times n`$ par un vecteur : $`n^2`$ multiplications, $`L`$ fois. Multiplier deux matrices $`n \times n`$ de la façon habituelle coûte $`n^3`$, et il y a $`L - 1`$ produits de ce type. ∎

**Les poids.** Si une couche calcule $`z = Wh`$ et que le signal reçu en $`z`$ est $`s = \partial \ell / \partial z`$, alors $`\partial \ell / \partial W_{ij} = s_i h_j`$. Le gradient de $`W`$ est donc le produit extérieur $`s h^\top`$, obtenu sans effort pendant le retour.

![La rétropropagation](figure.svg)

*Le même gradient, calculé dans deux ordres. Avec 1 000 neurones par couche, l'un coûte environ mille fois plus.*

## Code

<!-- code -->
```python
import numpy as np


def loss_and_gradient(weights, x):
    """Loss = half the squared norm of the last layer. Returns the gradient of every matrix."""
    layers = [x]
    for W in weights:
        layers.append(np.tanh(W @ layers[-1]))
    signal, gradients = layers[-1], []  # signal = d loss / d layer
    for W, before, after in zip(weights[::-1], layers[-2::-1], layers[:0:-1]):
        signal = signal * (1 - after**2)
        gradients.append(np.outer(signal, before))
        signal = W.T @ signal
    return 0.5 * layers[-1] @ layers[-1], gradients[::-1]


def check(rng):
    weights, x, h, worst = [rng.normal(size=(5, 5)) for _ in range(4)], rng.normal(size=5), 1e-6, 0
    gradients = loss_and_gradient(weights, x)[1]
    for W, G in zip(weights, gradients):
        for index in np.ndindex(W.shape):
            keep = W[index]
            W[index] = keep + h
            up = loss_and_gradient(weights, x)[0]
            W[index] = keep - h
            down = loss_and_gradient(weights, x)[0]
            W[index] = keep
            worst = max(worst, abs((up - down) / (2 * h) - G[index]))
    assert worst < 1e-8
    return f"100 partial derivatives match finite differences up to {worst:.0e}"


def breaks(rng):
    """f(x) = relu(x) - relu(-x) is just x, but the usual rule relu'(0) = 0 gives slope 0 at 0."""
    slope = lambda z: float(z > 0)
    backprop = slope(0.0) + slope(-0.0)  # d relu(x) - d relu(-x) at x = 0
    assert backprop == 0
    return "a kink: f(x) = x has slope 1, backprop answers 0 at x = 0"
```
<!-- /code -->

## Où ça casse

La règle de la chaîne demande des morceaux **dérivables**. ReLU a un angle en 0, où les bibliothèques choisissent la pente 0. Alors $`\mathrm{relu}(x) - \mathrm{relu}(-x)`$, qui vaut simplement $`x`$, reçoit la pente 0 en $`x = 0`$ au lieu de 1. En pratique, une entrée ne tombe presque jamais exactement sur un angle, mais cette règle est une convention, pas une dérivée.

## Où l'IA s'en sert

- **L'entraînement de tous les réseaux de neurones.** Des outils comme PyTorch et JAX appliquent cette formule à n'importe quel programme.
- **La mémoire :** le retour a besoin des couches du calcul direct. C'est pourquoi l'entraînement demande beaucoup plus de mémoire que l'utilisation.
- **L'ordre inverse** est meilleur avec peu d'entrées et beaucoup de sorties. On l'appelle le mode direct.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py backpropagation` · [theorem.py](theorem.py)

**Théorème suivant :** [Convexe : tout minimum local est global](../../2_optimization/local_is_global/README.fr.md)
<!-- /bottom -->
