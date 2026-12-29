# Convexe : tout minimum local est global

<!-- top -->
[Calcul et optimisation](../../../README.fr.md#calcul-et-optimisation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Si la cuvette n'a qu'un fond, tous les chemins qui descendent sont bons.**

## Énoncé

Soit $`f`$ une fonction convexe sur un ensemble convexe $`C`$ : pour tous $`x, y \in C`$ et $`t \in [0, 1]`$,

```math
f\big((1 - t) x + t y\big) \le (1 - t) f(x) + t f(y)
```

Si $`x`$ est un minimum local de $`f`$ sur $`C`$, alors $`x`$ est un minimum global.

## Démonstration

Supposons que $`x`$ ne soit pas un minimum global. Il existe alors $`y \in C`$ avec $`f(y) < f(x)`$. Pour tout $`t \in (0, 1]`$, la convexité donne

```math
f\big(x + t (y - x)\big) \le (1 - t) f(x) + t f(y) < f(x)
```

Quand $`t \to 0`$, les points $`x + t(y - x)`$ sont aussi proches de $`x`$ que l'on veut, et chacun est strictement plus bas. Donc $`x`$ n'est pas un minimum local. C'est la contraposée du résultat. ∎

**Pour une fonction dérivable** sur un ensemble ouvert, il suffit d'un gradient nul : une fonction convexe est au-dessus de ses tangentes, donc $`f(y) \ge f(x) + \nabla f(x)^\top (y - x) = f(x)`$.

![Convexe : tout minimum local est global](figure.svg)

*Sur la courbe convexe, il y a un seul endroit où s'arrêter. Sur l'autre, le départ décide.*

## Code

<!-- code -->
```python
import numpy as np


def descend(gradient, x, step, steps):
    for _ in range(steps):
        x = x - step * gradient(x)
    return x


def check(rng):
    """Logistic regression with a small penalty: 20 random starts, one answer."""
    X, y = rng.normal(size=(80, 3)), rng.choice([-1.0, 1.0], size=80)
    loss = lambda w: np.mean(np.logaddexp(0, -y * (X @ w))) + 0.05 * w @ w
    gradient = lambda w: -X.T @ (y / (1 + np.exp(y * (X @ w)))) / 80 + 0.1 * w
    ends = [loss(descend(gradient, rng.normal(size=3) * 10, 1.0, 500)) for _ in range(20)]
    assert np.ptp(ends) < 1e-12
    return f"20 random starts reach the same loss, up to {np.ptp(ends):.0e}"


def breaks(rng):
    f = lambda x: (x**2 - 1) ** 2 + 0.3 * x
    gradient = lambda x: 4 * x * (x**2 - 1) + 0.3
    left, right = descend(gradient, -2.0, 0.01, 5000), descend(gradient, 2.0, 0.01, 5000)
    assert f(right) - f(left) > 0.5
    return f"not convex: two starts end at {f(left):.2f} and {f(right):.2f}"
```
<!-- /code -->

## Où ça casse

Sans convexité, la descente peut s'arrêter dans une vallée qui n'est pas la plus profonde. Le théorème promet aussi moins qu'on ne croit : un minimum peut **ne pas exister** ($`e^x`$ n'en a pas), et il peut y avoir **plusieurs** minimums globaux, tous de même valeur.

## Où l'IA s'en sert

- **Régressions linéaire et logistique, machines à vecteurs de support :** le point de départ ne change pas la perte finale.
- **Les réseaux profonds ne sont pas convexes.** Ce théorème n'explique pas pourquoi ils s'entraînent bien. C'est une question de recherche ouverte.

<!-- bottom -->
---

**Utilisé par :** [La descente de gradient converge en 1/k](../../2_optimization/gradient_descent_rate/README.fr.md)

**Vérifiez vous-même :** `python prove.py local_is_global` · [theorem.py](theorem.py)

**Théorème suivant :** [La descente de gradient converge en 1/k](../../2_optimization/gradient_descent_rate/README.fr.md)
<!-- /bottom -->
