# Diffusion : sauter à tout niveau de bruit

<!-- top -->
[Apprentissage profond](../../../README.fr.md#apprentissage-profond) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Mille petits pas de bruit se résument à une seule multiplication et une seule addition.**

## Énoncé

Soit $`0 < \beta_t < 1`$ et $`x_0 \in \mathbb{R}^d`$. On pose $`x_t = \sqrt{1 - \beta_t} \, x_{t-1} + \sqrt{\beta_t} \, \varepsilon_t`$ avec des $`\varepsilon_t \sim \mathcal{N}(0, I)`$ indépendants. Soit $`\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)`$. Alors, pour tout $`t \ge 1`$,

```math
x_t = \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
```

## Démonstration

Par récurrence sur $`t`$. Pour $`t = 1`$, $`\bar{\alpha}_1 = 1 - \beta_1`$, et le résultat est la définition.

Supposons-le vrai à $`t - 1`$, avec un bruit $`\varepsilon`$ construit seulement avec $`\varepsilon_1, \dots, \varepsilon_{t-1}`$, donc indépendant de $`\varepsilon_t`$. Alors

```math
x_t = \sqrt{(1 - \beta_t) \bar{\alpha}_{t-1}} \, x_0 + \sqrt{(1 - \beta_t)(1 - \bar{\alpha}_{t-1})} \, \varepsilon + \sqrt{\beta_t} \, \varepsilon_t
```

Le coefficient de $`x_0`$ est $`\sqrt{\bar{\alpha}_t}`$. Les deux autres termes sont des vecteurs gaussiens centrés et indépendants : leur somme est gaussienne, et les variances s'ajoutent :

```math
(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t) \bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t
```

Cette somme est donc $`\sqrt{1 - \bar{\alpha}_t}`$ fois un vecteur gaussien standard. ∎

![Diffusion : sauter à tout niveau de bruit](figure.svg)

*L'image s'efface pendant que le bruit prend sa place. La somme des carrés des deux poids vaut toujours 1.*

## Code

<!-- code -->
```python
import numpy as np


def schedule(steps=1000):
    """The linear schedule of the original DDPM paper. Returns β and ᾱ."""
    beta = np.linspace(1e-4, 0.02, steps)
    return beta, np.cumprod(1 - beta)


def check(rng):
    beta, alpha_bar = schedule()
    x0 = 1.7
    x = np.full(50000, x0)
    for t in range(1000):
        x = np.sqrt(1 - beta[t]) * x + np.sqrt(beta[t]) * rng.normal(size=x.shape)
        if t + 1 in (100, 300, 1000):
            assert abs(x.mean() - np.sqrt(alpha_bar[t]) * x0) < 0.02
            assert abs(x.var() - (1 - alpha_bar[t])) < 0.03
    return f"1,000 small steps = 1 jump; share of the image left at the end: {np.sqrt(alpha_bar[-1]):.4f}"


def breaks(rng):
    """Keep the same β but stop too early: the end is not pure noise, and sampling starts wrong."""
    left = np.sqrt(np.cumprod(1 - np.linspace(1e-4, 0.02, 100))[-1])
    assert left > 0.5
    return f"100 steps instead of 1,000: {left:.0%} of the image is still there"
```
<!-- /code -->

## Où ça casse

- **Arriver au bruit pur n'est pas automatique.** Avec les mêmes $`\beta`$ mais 100 étapes au lieu de 1 000, il reste plus de la moitié de l'amplitude de l'image. Le modèle commence alors à générer depuis un bruit qu'il n'a jamais vu à l'entraînement.
- **Le bruit gaussien est essentiel.** Avec une autre loi, la somme de deux bruits a en général une autre forme, et l'on perd la formule en un saut.
- **Un seul sens.** Revenir du bruit à l'image n'a pas de telle formule. C'est ce que le réseau apprend.

## Où l'IA s'en sert

- **L'entraînement des modèles de diffusion :** on choisit $`t`$ au hasard, on fabrique $`x_t`$ en un saut, et l'on demande au réseau de prédire le bruit. Sans cette formule, chaque exemple demanderait jusqu'à mille étapes.
- **Choisir un programme de bruit,** c'est choisir la courbe $`\bar{\alpha}_t`$.
- **Le flow matching** utilise la même idée avec un autre mélange de données et de bruit.

<!-- bottom -->
---

**Vérifiez vous-même :** `python prove.py diffusion_closed_form` · [theorem.py](theorem.py)

**Théorème suivant :** [L'initialisation de He](../../6_deep_learning/he_initialization/README.fr.md)
<!-- /bottom -->
