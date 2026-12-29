![Proof by Python : les théorèmes derrière l'IA, prouvés, codés et vérifiés](.github/images/hero.svg)

[English](README.md) · **Français**

[![Checks](https://github.com/galsencoder/proof-by-python/actions/workflows/prove.yml/badge.svg)](https://github.com/galsencoder/proof-by-python/actions/workflows/prove.yml)

Les articles d'apprentissage automatique disent « il est bien connu que… ». Ce dépôt montre pourquoi.

Chaque page prend un théorème derrière l'IA moderne et vous donne :

1. **L'énoncé**, avec toutes ses hypothèses.
2. **Une preuve complète**, assez courte pour se lire en quelques minutes. Quand une étape est admise, la page le dit.
3. **Le code**, écrit à partir de la preuve, avec NumPy seulement.
4. **Une vérification** qui essaie de prendre le théorème en défaut sur des milliers de cas.
5. **L'endroit où ça casse** : on retire une hypothèse et on le regarde échouer, dans le code.

<!-- count -->
**31 théorèmes, 62 vérifications.**
<!-- /count --> Un test ne prouve pas un théorème, et nous ne prétendons jamais le contraire. La preuve est sur la page. Le code nous garde honnêtes.

## Par où commencer

| Si vous voulez savoir… | Lisez |
| --- | --- |
| pourquoi la perte explose quand le taux d'apprentissage est un peu trop grand | [La limite du pas](theorems/2_optimization/step_size_limit/README.fr.md) |
| combien d'exemples de test il faut pour croire une précision | [L'inégalité de Hoeffding](theorems/3_probability/hoeffding/README.fr.md) |
| pourquoi l'estimateur évident est toujours battu en dimension 3 | [Le paradoxe de James–Stein](theorems/4_statistics/james_stein/README.fr.md) |
| d'où vient vraiment le softmax | [Softmax maximise le score plus l'entropie](theorems/5_information/softmax_max_entropy/README.fr.md) |
| pourquoi les Transformers ont besoin de positions | [L'auto-attention ignore l'ordre des mots](theorems/6_deep_learning/permutation_equivariance/README.fr.md) |

## Lancer les vérifications

```bash
git clone https://github.com/galsencoder/proof-by-python.git
cd proof-by-python
pip install -r requirements.txt
python prove.py              # tous les théorèmes, en moins d'une minute
python prove.py james_stein  # un seul
```

Il suffit d'avoir Python 3.10 ou plus récent. Pas de carte graphique, pas de données à télécharger, pas de compte.

## Les théorèmes

<!-- index -->
### Algèbre linéaire

| Théorème | En une phrase |
| --- | --- |
| [Le théorème spectral](theorems/1_linear_algebra/spectral_theorem/README.fr.md) | Une matrice symétrique ne fait qu'étirer l'espace le long d'axes perpendiculaires. |
| [La décomposition en valeurs singulières](theorems/1_linear_algebra/svd/README.fr.md) | Toute matrice, quelle que soit sa forme, est une rotation, un étirement, puis une autre rotation. |
| [Le théorème d'Eckart–Young](theorems/1_linear_algebra/eckart_young/README.fr.md) | Pour compresser une matrice, gardez ses plus grandes valeurs singulières. Rien de même rang ne fait mieux. |
| [Les moindres carrés sont une projection](theorems/1_linear_algebra/least_squares/README.fr.md) | Le meilleur ajustement est l'ombre des données sur l'espace des prédictions possibles. |
| [La méthode de la puissance converge](theorems/1_linear_algebra/power_iteration/README.fr.md) | Multipliez un vecteur par la même matrice encore et encore : il se tourne vers le vecteur propre dominant. |

### Calcul et optimisation

| Théorème | En une phrase |
| --- | --- |
| [La rétropropagation](theorems/2_optimization/backpropagation/README.fr.md) | Le gradient d'un réseau profond coûte à peu près autant que son calcul, grâce à l'ordre des produits. |
| [Convexe : tout minimum local est global](theorems/2_optimization/local_is_global/README.fr.md) | Si la cuvette n'a qu'un fond, tous les chemins qui descendent sont bons. |
| [La descente de gradient converge en 1/k](theorems/2_optimization/gradient_descent_rate/README.fr.md) | Sur une fonction convexe et lisse, dix fois plus d'étapes garantissent une borne d'erreur dix fois plus petite. |
| [La SGD s'arrête à un plancher de bruit](theorems/2_optimization/sgd_noise_floor/README.fr.md) | Un taux d'apprentissage constant mène près du minimum, jamais dedans. Divisez-le par deux, et le plancher est divisé par deux. |
| [La limite du pas, 2 / λmax](theorems/2_optimization/step_size_limit/README.fr.md) | Une limite nette sépare le taux d'apprentissage qui marche de celui qui explose. |

### Probabilités

| Théorème | En une phrase |
| --- | --- |
| [Le théorème central limite](theorems/3_probability/central_limit/README.fr.md) | Additionnez beaucoup de petits effets indépendants, et la courbe en cloche apparaît, quel que soit le départ. |
| [L'inégalité de Hoeffding](theorems/3_probability/hoeffding/README.fr.md) | Pour des quantités bornées, le risque d'une grande erreur s'effondre à vitesse exponentielle. |
| [L'inégalité de Jensen](theorems/3_probability/jensen/README.fr.md) | Faire la moyenne avant ou après ? Pour une fonction convexe, l'ordre change le résultat, et toujours dans le même sens. |
| [Le lemme de Johnson–Lindenstrauss](theorems/3_probability/johnson_lindenstrauss/README.fr.md) | Écrasez au hasard un million de dimensions dans quelques milliers : les distances bougent à peine. |
| [La loi des grands nombres](theorems/3_probability/law_of_large_numbers/README.fr.md) | Avec assez d'échantillons, la moyenne trouve la vérité. Sauf si les valeurs extrêmes pèsent trop lourd. |

### Statistiques

| Théorème | En une phrase |
| --- | --- |
| [La décomposition biais–variance](theorems/4_statistics/bias_variance/README.fr.md) | Un modèle peut se tromper de deux façons : toujours de la même, ou d'une façon différente à chaque fois. |
| [La prédiction conforme](theorems/4_statistics/conformal_prediction/README.fr.md) | Mettez un intervalle garanti autour de n'importe quelle boîte noire, avec un tri et un comptage. |
| [La borne de Cramér–Rao](theorems/4_statistics/cramer_rao/README.fr.md) | Les données portent une quantité limitée d'information, et aucune formule sans biais n'en tirera davantage. |
| [Le théorème de Gauss–Markov](theorems/4_statistics/gauss_markov/README.fr.md) | Si vous voulez un estimateur linéaire juste en moyenne, rien ne bat les moindres carrés. |
| [Le paradoxe de James–Stein](theorems/4_statistics/james_stein/README.fr.md) | Pour estimer le prix du riz, la hauteur d'une tour et la vitesse d'une voiture, on gagne à mélanger les trois. |

### Théorie de l'information

| Théorème | En une phrase |
| --- | --- |
| [L'inégalité de Gibbs : KL ≥ 0](theorems/5_information/gibbs_inequality/README.fr.md) | Croire à la mauvaise distribution coûte toujours quelque chose. Le prix est nul seulement quand on a raison. |
| [L'inégalité de traitement des données](theorems/5_information/data_processing/README.fr.md) | En traitant des données, on peut perdre de l'information. On ne peut jamais en créer. |
| [La borne variationnelle (ELBO)](theorems/5_information/elbo/README.fr.md) | Quand une probabilité est trop difficile à calculer, on fait monter un plancher placé juste en dessous. |
| [L'inégalité de Pinsker](theorems/5_information/pinsker/README.fr.md) | Si deux modèles ont une petite divergence KL, aucune question fermée ne les distingue facilement. |
| [Softmax maximise le score plus l'entropie](theorems/5_information/softmax_max_entropy/README.fr.md) | Softmax n'est pas une formule arbitraire. C'est la réponse exacte à une question simple. |
| [Le théorème de codage de Shannon](theorems/5_information/source_coding/README.fr.md) | Jusqu'où peut-on réduire un fichier ? Jusqu'à son entropie, et pas un bit de moins en moyenne. |

### Apprentissage profond

| Théorème | En une phrase |
| --- | --- |
| [Pourquoi l'attention divise par √d](theorems/6_deep_learning/attention_scaling/README.fr.md) | Une petite racine carrée dans la formule du Transformer empêche l'attention de devenir « tout ou rien ». |
| [Diffusion : sauter à tout niveau de bruit](theorems/6_deep_learning/diffusion_closed_form/README.fr.md) | Mille petits pas de bruit se résument à une seule multiplication et une seule addition. |
| [L'initialisation de He](theorems/6_deep_learning/he_initialization/README.fr.md) | Des poids de départ un peu trop petits, et le signal meurt. Un peu trop grands, et il explose. |
| [L'auto-attention ignore l'ordre des mots](theorems/6_deep_learning/permutation_equivariance/README.fr.md) | Pour l'attention seule, « le chien mord l'homme » et « l'homme mord le chien » sont le même sac de mots. |
| [Les réseaux ReLU suivent toute courbe continue](theorems/6_deep_learning/relu_approximation/README.fr.md) | On peut écrire les poids à la main : pas d'entraînement, pas de chance, seulement des plis dans une ligne. |
<!-- /index -->

## La carte

Une flèche veut dire « sert dans la preuve de ». Les théorèmes en orange ne dépendent d'aucune autre page.

<!-- map -->
```mermaid
graph LR
  spectral_theorem["Le théorème spectral"]
  svd["La décomposition en valeurs singulières"]
  eckart_young["Le théorème d'Eckart–Young"]
  least_squares["Les moindres carrés sont une projection"]
  power_iteration["La méthode de la puissance converge"]
  local_is_global["Convexe : tout minimum local est global"]
  gradient_descent_rate["La descente de gradient converge en 1/k"]
  sgd_noise_floor["La SGD s'arrête à un plancher de bruit"]
  step_size_limit["La limite du pas, 2 / λmax"]
  hoeffding["L'inégalité de Hoeffding"]
  jensen["L'inégalité de Jensen"]
  johnson_lindenstrauss["Le lemme de Johnson–Lindenstrauss"]
  gauss_markov["Le théorème de Gauss–Markov"]
  gibbs_inequality["L'inégalité de Gibbs : KL ≥ 0"]
  data_processing["L'inégalité de traitement des données"]
  elbo["La borne variationnelle (ELBO)"]
  pinsker["L'inégalité de Pinsker"]
  softmax_max_entropy["Softmax maximise le score plus l'entropie"]
  source_coding["Le théorème de codage de Shannon"]
  spectral_theorem --> svd
  svd --> eckart_young
  spectral_theorem --> power_iteration
  local_is_global --> gradient_descent_rate
  gradient_descent_rate --> sgd_noise_floor
  spectral_theorem --> step_size_limit
  hoeffding --> johnson_lindenstrauss
  least_squares --> gauss_markov
  jensen --> gibbs_inequality
  gibbs_inequality --> data_processing
  gibbs_inequality --> elbo
  gibbs_inequality --> pinsker
  gibbs_inequality --> softmax_max_entropy
  gibbs_inequality --> source_coding
  classDef default fill:#fbf6ec,stroke:#0e0e10,color:#0e0e10
  classDef root fill:#ff6b0a,stroke:#0e0e10,color:#0e0e10
  class spectral_theorem,least_squares,local_is_global,hoeffding,jensen root
```
<!-- /map -->

## Une erreur ? Un théorème à ajouter ?

Une preuve fausse est la chose la plus utile que vous puissiez signaler. [Ouvrez une discussion](https://github.com/galsencoder/proof-by-python/issues/new/choose) en indiquant la ligne. Vous pouvez écrire en français.

Pour ajouter un théorème, il suffit d'un dossier de quatre fichiers. [Le guide](CONTRIBUTING.md), en anglais, vous accompagne pas à pas et propose des théorèmes à écrire.

Les sources et les articles d'origine sont dans [SOURCES.md](SOURCES.md).

## À propos

Un projet de [Galsen Code](https://galsencode.com), une plateforme pour apprendre la programmation, les mathématiques et l'IA. Le code et les textes sont sous [licence MIT](LICENSE) : utilisez-les dans vos cours, vos présentations et vos travaux.
