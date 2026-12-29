# La borne variationnelle (ELBO)

<!-- top -->
[Théorie de l'information](../../../README.fr.md#théorie-de-linformation) · [Tous les théorèmes](../../../README.fr.md) · [English](README.md)
<!-- /top -->

**Quand une probabilité est trop difficile à calculer, on fait monter un plancher placé juste en dessous.**

## Énoncé

Soit $`p(x, z)`$ une loi jointe avec une variable cachée $`z`$ sur un ensemble fini, et $`x`$ tel que $`p(x) > 0`$. Pour toute loi $`q(z)`$ dont le support est inclus dans celui de $`p(z \mid x)`$,

```math
\log p(x) = \underbrace{\mathbb{E}_{q}\left[ \log \frac{p(x, z)}{q(z)} \right]}_{\text{ELBO}(q)} + \mathrm{KL}\big( q(z) \,\|\, p(z \mid x) \big)
```

Donc $`\text{ELBO}(q) \le \log p(x)`$, avec égalité si et seulement si $`q(z) = p(z \mid x)`$.

## Démonstration

Par définition de la probabilité conditionnelle, $`p(x, z) = p(z \mid x) \, p(x)`$. Donc, partout où $`q(z) > 0`$,

```math
\log p(x) = \log \frac{p(x, z)}{p(z \mid x)} = \log \frac{p(x, z)}{q(z)} + \log \frac{q(z)}{p(z \mid x)}
```

Le membre de gauche ne dépend pas de $`z`$. On prend la moyenne sur $`z \sim q`$ : le premier terme devient l'ELBO, et le second la divergence KL.

D'après [l'inégalité de Gibbs](../gibbs_inequality/README.fr.md), la KL n'est jamais négative, et elle est nulle seulement quand les deux lois sont égales. ∎

**Deux termes que l'on sait entraîner.** Comme $`p(x, z) = p(x \mid z) p(z)`$, la même quantité s'écrit

```math
\text{ELBO}(q) = \mathbb{E}_{q}[\log p(x \mid z)] - \mathrm{KL}\big( q(z) \,\|\, p(z) \big)
```

Le premier terme récompense une bonne reconstruction, le second garde $`q`$ près de la loi a priori.

![La borne variationnelle (ELBO)](figure.svg)

*La courbe orange ne traverse jamais la ligne. Elle la touche exactement à la vraie loi a posteriori.*

## Code

<!-- code -->
```python
import numpy as np


def elbo(q, joint):
    """joint[z] = p(x, z) for the observed x."""
    return np.sum(q * (np.log(joint) - np.log(q)))


def check(rng):
    for _ in range(5000):
        joint = rng.dirichlet(np.ones(6)) * rng.uniform(0.01, 1)
        q, evidence, posterior = rng.dirichlet(np.ones(6)), joint.sum(), joint / joint.sum()
        gap = np.sum(q * np.log(q / posterior))
        assert np.isclose(np.log(evidence), elbo(q, joint) + gap) and gap >= 0
        assert np.isclose(np.log(evidence), elbo(posterior, joint))
    return "5,000 models: log p(x) = ELBO + KL, and the exact posterior closes the gap"


def breaks(rng):
    """Two linked hidden bits, but a q that treats them as independent."""
    posterior = np.array([[0.45, 0.05], [0.05, 0.45]])
    a, b = np.meshgrid(np.linspace(0.001, 0.999, 400), np.linspace(0.001, 0.999, 400))
    q = np.array([[a * b, a * (1 - b)], [(1 - a) * b, (1 - a) * (1 - b)]])
    gap = np.sum(q * np.log(q / posterior[:, :, None, None]), axis=(0, 1)).min()
    assert gap > 0.3
    return f"q too simple: the best one still leaves a gap of {gap:.2f}"
```
<!-- /code -->

## Où ça casse

La borne ne vaut que ce que vaut la famille de $`q`$ autorisée. Si deux variables cachées sont liées et que $`q`$ les traite comme indépendantes, un écart reste quoi qu'on fasse. Deux conséquences : comparer des modèles par leur ELBO peut récompenser celui qui a le plus petit écart au lieu du meilleur, et ce sens de la KL a tendance à choisir un mode et à oublier les autres.

## Où l'IA s'en sert

- **Les auto-encodeurs variationnels** maximisent cette quantité, avec un réseau qui produit $`q`$.
- **Les modèles de diffusion** peuvent s'entraîner sur une ELBO avec un terme par niveau de bruit. La perte habituelle en est une version repondérée.
- **L'algorithme EM** alterne deux étapes : fermer l'écart, puis monter le plancher.

<!-- bottom -->
---

**La preuve utilise :** [L'inégalité de Gibbs : KL ≥ 0](../../5_information/gibbs_inequality/README.fr.md)

**Vérifiez vous-même :** `python prove.py elbo` · [theorem.py](theorem.py)

**Théorème suivant :** [Softmax maximise le score plus l'entropie](../../5_information/softmax_max_entropy/README.fr.md)
<!-- /bottom -->
