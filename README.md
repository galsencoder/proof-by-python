![Proof by Python: the theorems behind AI, proved, coded and checked](.github/images/hero.svg)

**English** · [Français](README.fr.md)

[![Checks](https://github.com/galsencoder/proof-by-python/actions/workflows/prove.yml/badge.svg)](https://github.com/galsencoder/proof-by-python/actions/workflows/prove.yml)

Machine learning papers say "it is well known that…". This repository shows why.

Each page takes one theorem behind modern AI and gives you:

1. **The statement**, with all its assumptions.
2. **A full proof**, short enough to read in a few minutes. When a step is admitted, the page says so.
3. **The code**, written from the proof with NumPy only.
4. **A check** that tries to catch the theorem out on thousands of cases.
5. **Where it breaks**: remove one assumption and watch it fail, in code.

<!-- count -->
**31 theorems, 62 checks.**
<!-- /count --> A test cannot prove a theorem, and we never pretend it does. The proof is on the page. The code keeps us honest.

## Start here

| If you want to know… | Read |
| --- | --- |
| why your loss explodes when the learning rate is a little too high | [The step size limit](theorems/2_optimization/step_size_limit) |
| how many test examples you need to trust an accuracy | [Hoeffding's inequality](theorems/3_probability/hoeffding) |
| why the obvious estimator is always beaten in dimension 3 | [The James–Stein paradox](theorems/4_statistics/james_stein) |
| where softmax really comes from | [Softmax maximizes score plus entropy](theorems/5_information/softmax_max_entropy) |
| why Transformers need position encodings | [Self-attention ignores word order](theorems/6_deep_learning/permutation_equivariance) |

## Run the proofs

```bash
git clone https://github.com/galsencoder/proof-by-python.git
cd proof-by-python
pip install -r requirements.txt
python prove.py              # every theorem, in less than a minute
python prove.py james_stein  # just one
```

You only need Python 3.10 or later. No GPU, no dataset, no account.

## The theorems

<!-- index -->
### Linear algebra

| Theorem | In one sentence |
| --- | --- |
| [The spectral theorem](theorems/1_linear_algebra/spectral_theorem/README.md) | Every symmetric matrix is just a stretch along perpendicular axes. |
| [The singular value decomposition](theorems/1_linear_algebra/svd/README.md) | Every matrix, of any shape, is a rotation, a stretch, then another rotation. |
| [The Eckart–Young theorem](theorems/1_linear_algebra/eckart_young/README.md) | To compress a matrix, keep its largest singular values. Nothing of the same rank does better. |
| [Least squares is a projection](theorems/1_linear_algebra/least_squares/README.md) | The best fit is the shadow of the data on the space of possible predictions. |
| [Power iteration converges](theorems/1_linear_algebra/power_iteration/README.md) | Multiply a vector by the same matrix again and again: it turns towards the top eigenvector. |

### Calculus and optimization

| Theorem | In one sentence |
| --- | --- |
| [Backpropagation](theorems/2_optimization/backpropagation/README.md) | The gradient of a deep network costs about as much as running it, thanks to the order of the products. |
| [Convex: every local minimum is global](theorems/2_optimization/local_is_global/README.md) | If the bowl has only one bottom, any downhill path is a good path. |
| [Gradient descent converges in 1/k](theorems/2_optimization/gradient_descent_rate/README.md) | On a smooth convex function, ten times more steps guarantee an error bound ten times smaller. |
| [SGD stops at a noise floor](theorems/2_optimization/sgd_noise_floor/README.md) | A constant learning rate brings you near the minimum, never into it. Halve it to halve the floor. |
| [The step size limit, 2 / λmax](theorems/2_optimization/step_size_limit/README.md) | There is a sharp line between a learning rate that works and one that explodes. |

### Probability

| Theorem | In one sentence |
| --- | --- |
| [The central limit theorem](theorems/3_probability/central_limit/README.md) | Add up many small independent effects, and the bell curve appears, whatever you started from. |
| [Hoeffding's inequality](theorems/3_probability/hoeffding/README.md) | For bounded quantities, the chance of a large error falls exponentially fast. |
| [Jensen's inequality](theorems/3_probability/jensen/README.md) | Average first or transform first? For a convex function, the order costs you, always in the same direction. |
| [The Johnson–Lindenstrauss lemma](theorems/3_probability/johnson_lindenstrauss/README.md) | Squeeze a million dimensions into a few thousand at random, and distances barely move. |
| [The law of large numbers](theorems/3_probability/law_of_large_numbers/README.md) | Take enough samples and the average finds the truth. Unless the tails are too heavy. |

### Statistics

| Theorem | In one sentence |
| --- | --- |
| [The bias–variance decomposition](theorems/4_statistics/bias_variance/README.md) | A model can be wrong in two ways: always the same mistake, or a different one each time. |
| [Conformal prediction](theorems/4_statistics/conformal_prediction/README.md) | Put a guaranteed interval around any black box, with one sort and one count. |
| [The Cramér–Rao bound](theorems/4_statistics/cramer_rao/README.md) | Data carries a limited amount of information, and no clever unbiased formula can extract more. |
| [The Gauss–Markov theorem](theorems/4_statistics/gauss_markov/README.md) | If you want a linear estimator that is right on average, least squares cannot be beaten. |
| [The James–Stein paradox](theorems/4_statistics/james_stein/README.md) | To estimate the price of rice, the height of a tower and the speed of a car, it pays to mix the three. |

### Information theory

| Theorem | In one sentence |
| --- | --- |
| [Gibbs' inequality: KL ≥ 0](theorems/5_information/gibbs_inequality/README.md) | Believing the wrong distribution always costs something. The cost is zero only when you are right. |
| [The data processing inequality](theorems/5_information/data_processing/README.md) | You can lose information by processing data. You can never create it. |
| [The evidence lower bound (ELBO)](theorems/5_information/elbo/README.md) | When a probability is too hard to compute, climb a floor that sits just below it. |
| [Pinsker's inequality](theorems/5_information/pinsker/README.md) | If two models have a small KL divergence, no yes-or-no question can tell them apart easily. |
| [Softmax maximizes score plus entropy](theorems/5_information/softmax_max_entropy/README.md) | Softmax is not an arbitrary formula. It is the exact answer to a simple question. |
| [Shannon's source coding theorem](theorems/5_information/source_coding/README.md) | How small can a file get? Its entropy, and not one bit less on average. |

### Deep learning

| Theorem | In one sentence |
| --- | --- |
| [Why attention divides by √d](theorems/6_deep_learning/attention_scaling/README.md) | One small square root in the Transformer formula keeps attention from becoming all or nothing. |
| [Diffusion: jump to any noise level](theorems/6_deep_learning/diffusion_closed_form/README.md) | A thousand tiny steps of noise collapse into a single multiplication and a single addition. |
| [He initialization](theorems/6_deep_learning/he_initialization/README.md) | Start with weights a little too small and the signal dies. A little too large and it explodes. |
| [Self-attention ignores word order](theorems/6_deep_learning/permutation_equivariance/README.md) | For attention alone, "the dog bites the man" and "the man bites the dog" are the same bag of words. |
| [ReLU networks fit any continuous curve](theorems/6_deep_learning/relu_approximation/README.md) | You can write down the weights by hand: no training, no luck, just folds in a line. |
<!-- /index -->

## The map

An arrow means "is used in the proof of". Orange theorems depend on no other page.

<!-- map -->
```mermaid
graph LR
  spectral_theorem["The spectral theorem"]
  svd["The singular value decomposition"]
  eckart_young["The Eckart–Young theorem"]
  least_squares["Least squares is a projection"]
  power_iteration["Power iteration converges"]
  local_is_global["Convex: every local minimum is global"]
  gradient_descent_rate["Gradient descent converges in 1/k"]
  sgd_noise_floor["SGD stops at a noise floor"]
  step_size_limit["The step size limit, 2 / λmax"]
  hoeffding["Hoeffding's inequality"]
  jensen["Jensen's inequality"]
  johnson_lindenstrauss["The Johnson–Lindenstrauss lemma"]
  gauss_markov["The Gauss–Markov theorem"]
  gibbs_inequality["Gibbs' inequality: KL ≥ 0"]
  data_processing["The data processing inequality"]
  elbo["The evidence lower bound (ELBO)"]
  pinsker["Pinsker's inequality"]
  softmax_max_entropy["Softmax maximizes score plus entropy"]
  source_coding["Shannon's source coding theorem"]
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

## Found a mistake? Want to add a theorem?

A wrong proof is the most useful thing you can report. [Open an issue](https://github.com/galsencoder/proof-by-python/issues/new/choose) and point to the line.

To add a theorem, you only need one folder with four files. [The guide](CONTRIBUTING.md) takes you there step by step, and lists theorems we would love to see next.

Sources and original papers are in [SOURCES.md](SOURCES.md).

## About

Made by [Galsen Code](https://galsencode.com), a learning platform for programming, mathematics and AI. The code and the text are under the [MIT licence](LICENSE): use them in your lectures, your slides and your own work.
