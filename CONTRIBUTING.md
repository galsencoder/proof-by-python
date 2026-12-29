# Add or fix a theorem

You can write in English or in French, in the issues and in the pull requests.

## Report a mistake

Open an issue, name the page and quote the sentence or the formula. A counterexample in three lines of Python is perfect.

## Add a theorem

1. **Tell us first.** Open an issue with the "New theorem" form, so that two people do not write the same page.
2. **Copy a folder.** `theorems/3_probability/jensen` is a good, short model. The folder name becomes the name of the theorem.
3. **Write `theorem.py`.** It contains:

   | Name | Role |
   | --- | --- |
   | `TITLE`, `TITLE_FR` | the title in both languages |
   | `NEEDS` | the names of the theorems used in the proof, or an empty list |
   | `check(rng)` | tries hard to break the theorem, then returns one short sentence with real numbers |
   | `breaks(rng)` | removes one assumption, asserts that the conclusion fails, and returns one short sentence |
   | `figure(ax, rng)` | draws one picture on a Matplotlib axis |

4. **Write `README.md`** with the same sections as the model. If you can, write `README.fr.md` too. If you cannot, copy the English text there and say so: we will translate it.
5. **Run both commands:**

   ```bash
   python prove.py your_theorem
   python build.py your_theorem
   ```

   The second one fills in the menus, the code, the index and the map. Do not edit the text between `<!-- name -->` and `<!-- /name -->` by hand.
6. **Open a pull request.** GitHub runs all the checks on Linux and Windows.

## What makes a good page

- **Every assumption is written.** If a step is admitted, name the theorem you admit.
- **The proof is short.** Prefer a clean special case, clearly announced, to a general statement with a vague proof.
- **The check matches the statement.** Do not tune a random seed until a test passes. If a result holds only on average, or with some probability, the check must say so.
- **The code is simple.** NumPy only, no training loop when a formula is enough, a few seconds at most.
- **`breaks` is honest.** It shows a real failure of the conclusion, or of a common intuition about it, and the page says which.

Formulas use `` $`...`$ `` inside a sentence and a ` ```math ` block on their own line.

## Theorems we would love to see

- **Linear algebra:** Perron–Frobenius, Weyl's inequality, the Moore–Penrose inverse.
- **Optimization:** Nesterov's acceleration, Newton's quadratic convergence, strong duality, mirror descent.
- **Probability:** Bernstein's inequality, Azuma's inequality, the matrix Chernoff bound, the Metropolis–Hastings algorithm.
- **Statistics:** Neyman–Pearson, Rao–Blackwell, consistency of the bootstrap, double descent for linear regression.
- **Information:** Fano's inequality, Pinsker's inequality, channel capacity, the rate–distortion function.
- **Deep learning:** the policy gradient theorem, the reparameterization trick, denoising score matching, the neural tangent kernel, rotary position encodings.

By contributing, you agree that your work is published under the [MIT licence](LICENSE), and to follow the [code of conduct](CODE_OF_CONDUCT.md).
