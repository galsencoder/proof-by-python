# L'inégalité de Jensen

<!-- top -->
[Probabilités](../../../README.fr.md#probabilités) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Faire la moyenne avant ou après ? Pour une fonction convexe, l'ordre change le résultat, et toujours dans le même sens.**

## Énoncé

Soit $`X`$ une variable aléatoire réelle de moyenne finie, et $`\varphi : \mathbb{R} \to \mathbb{R}`$ une fonction convexe. Alors

```math
\varphi(\mathbb{E}[X]) \le \mathbb{E}[\varphi(X)]
```

où le membre de droite peut valoir $`+\infty`$. Le résultat reste vrai pour une fonction convexe sur un intervalle qui contient les valeurs de $`X`$. Pour une fonction concave, l'inégalité est inversée.

## Démonstration

Soit $`m = \mathbb{E}[X]`$. Une fonction convexe a une **droite d'appui** en $`m`$ : il existe une pente $`a`$ telle que, pour tout $`x`$,

```math
\varphi(x) \ge \varphi(m) + a (x - m)
```

(Si $`\varphi`$ est dérivable, c'est la tangente.) On remplace $`x`$ par $`X`$ et on prend l'espérance. Le dernier terme devient $`a(\mathbb{E}[X] - m) = 0`$, donc $`\mathbb{E}[\varphi(X)] \ge \varphi(m)`$. ∎

Sur un intervalle, le seul cas délicat est celui où $`m`$ est une extrémité. Alors $`X = m`$ presque sûrement, et les deux membres sont égaux.

**L'égalité.** Si $`\varphi`$ est strictement convexe, la droite ne touche la courbe qu'en $`m`$. Quand les deux membres sont finis, l'égalité oblige alors $`X`$ à être constante.

![L'inégalité de Jensen](figure.svg)

*La corde entre deux points d'une courbe convexe est au-dessus de la courbe. Le segment orange est l'écart.*

## Code

<!-- code -->
```python
import numpy as np


CONVEX = {"x²": np.square, "exp": np.exp, "|x|": np.abs, "−log": lambda x: -np.log(x), "x log x": lambda x: x * np.log(x)}


def gap(f, values, weights):
    """E[f(X)] − f(E[X]) for a random variable with finitely many values."""
    return weights @ f(values) - f(weights @ values)


def check(rng):
    smallest = np.inf
    for f in CONVEX.values():
        for _ in range(1000):
            values, weights = rng.uniform(0.1, 5, size=6), rng.dirichlet(np.ones(6))
            smallest = min(smallest, gap(f, values, weights))
    assert smallest > -1e-12
    return "5 convex functions × 1,000 distributions: the gap is never negative"


def breaks(rng):
    g = gap(np.sin, np.array([0, np.pi]), np.array([0.5, 0.5]))
    assert np.isclose(g, -1)
    return "not convex: with sin, the gap can be −1"
```
<!-- /code -->

## Où ça casse

La convexité est nécessaire. Le sinus n'est pas convexe : si $`X`$ vaut $`0`$ ou $`\pi`$ avec la même chance, $`\sin(\mathbb{E}[X]) = 1`$ mais $`\mathbb{E}[\sin X] = 0`$. Un piège fréquent : l'exponentielle de la log-vraisemblance moyenne n'est pas la vraisemblance moyenne.

## Où l'IA s'en sert

- **La divergence KL n'est jamais négative**, ce qui guide l'entraînement de la plupart des modèles probabilistes. Voir [l'inégalité de Gibbs](../../5_information/gibbs_inequality/README.fr.md).
- **Les ensembles de modèles :** l'erreur quadratique de la prédiction moyenne est au plus la moyenne des erreurs quadratiques.
- **Les bornes variationnelles** comme l'[ELBO](../../5_information/elbo/README.fr.md) s'obtiennent souvent avec cette inégalité.

<!-- bottom -->
---

**Utilisé par :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)

**Vérifiez vous-même :** `python prove.py jensen` · [theorem.py](theorem.py)

**Théorème suivant :** [Le lemme de Johnson–Lindenstrauss](../../3_probability/johnson_lindenstrauss/README.fr.md)
<!-- /bottom -->
