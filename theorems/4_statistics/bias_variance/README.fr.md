# La décomposition biais–variance

<!-- top -->
[Statistiques](../../../README.fr.md#statistiques) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Un modèle peut se tromper de deux façons : toujours de la même, ou d'une façon différente à chaque fois.**

## Énoncé

Soit $`y = f(x) + e`$, où le bruit $`e`$ est de moyenne 0 et de variance $`\sigma^2`$. Soit $`\hat{f}`$ un modèle entraîné sur des données aléatoires, indépendant de $`e`$, de variance finie en $`x`$. En tout point $`x`$ fixé,

```math
\mathbb{E}\big[ (y - \hat{f}(x))^2 \big] = \underbrace{\sigma^2}_{\text{bruit}} + \underbrace{\big( f(x) - \mathbb{E}[\hat{f}(x)] \big)^2}_{\text{biais}^2} + \underbrace{\mathbb{E}\big[ (\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2 \big]}_{\text{variance}}
```

## Démonstration

Soit $`m = \mathbb{E}[\hat{f}(x)]`$ la prédiction moyenne sur tous les jeux d'entraînement. On coupe l'erreur en trois :

```math
y - \hat{f}(x) = e + \big( f(x) - m \big) + \big( m - \hat{f}(x) \big)
```

Le premier morceau est aléatoire de moyenne 0, le deuxième est une constante, le troisième est aléatoire de moyenne 0. On met au carré et on prend l'espérance. Tous les produits croisés disparaissent :

- $`e`$ fois la constante : la moyenne de $`e`$ est 0.
- Le troisième morceau fois la constante : sa moyenne est 0.
- $`e`$ fois le troisième morceau : ils sont indépendants, tous deux de moyenne 0.

Il ne reste que les trois carrés. ∎

![La décomposition biais–variance](figure.svg)

*Le biais baisse, la variance monte, et l'erreur de test a son meilleur point entre les deux.*

## Code

<!-- code -->
```python
import numpy as np


NOISE = 0.3
X = np.linspace(-1, 1, 20)


def truth(x):
    return np.sin(3 * x)


def study(degree, rng, repeats=4000):
    """Fit many polynomials on fresh noise. Returns bias², variance, test error, training error."""
    fit = np.vander(X, degree + 1) @ np.linalg.pinv(np.vander(X, degree + 1))
    y = truth(X) + NOISE * rng.normal(size=(repeats, 20))
    predictions = y @ fit.T
    fresh = truth(X) + NOISE * rng.normal(size=(repeats, 20))
    bias2 = np.mean((predictions.mean(axis=0) - truth(X)) ** 2)
    return bias2, np.mean(predictions.var(axis=0)), np.mean((fresh - predictions) ** 2), np.mean((y - predictions) ** 2)


def check(rng):
    for degree in range(10):
        bias2, variance, test, _ = study(degree, rng)
        assert abs(NOISE**2 + bias2 + variance - test) < 0.01 * test + 0.002
    return f"10 models: noise + bias² + variance = test error (degree 9: {test:.3f})"


def breaks(rng):
    bias2, variance, _, train = study(9, rng)
    assert train < NOISE**2 < NOISE**2 + bias2 + variance
    return f"on the training points the error is {train:.3f}, below the noise {NOISE**2:.3f}"
```
<!-- /code -->

## Où ça casse

Le nouveau bruit doit être **indépendant du modèle**. Sur les points d'entraînement, il ne l'est pas : le modèle a vu ce bruit et l'a en partie appris. L'erreur d'entraînement peut donc passer sous $`\sigma^2`$, ce qui semble impossible. La formule est aussi propre à l'erreur quadratique. Et elle ne dit pas que la variance grandit toujours avec la taille du modèle : les très grands réseaux montrent souvent le contraire, un phénomène appelé double descente.

## Où l'IA s'en sert

- **Le diagnostic :** une erreur d'entraînement élevée fait penser au biais, un grand écart entre entraînement et test à la variance.
- **Les ensembles de modèles** font la moyenne de plusieurs modèles pour réduire la variance, presque sans changer le biais.
- **La régularisation** accepte un peu de biais pour retirer plus de variance. [L'estimateur de James–Stein](../james_stein/README.fr.md) montre à quel point cela peut surprendre.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py bias_variance` · [theorem.py](theorem.py)

**Théorème suivant :** [La prédiction conforme](../../4_statistics/conformal_prediction/README.fr.md)
<!-- /bottom -->
