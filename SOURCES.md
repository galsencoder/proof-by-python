# Sources

Most proofs here are classical. We rewrote them to be short and to match the code. These are the original papers and some good references.

## Linear algebra and optimization

- **Eckart–Young:** C. Eckart and G. Young, "The approximation of one matrix by another of lower rank", *Psychometrika*, 1936. Extended to other norms by L. Mirsky, 1960.
- **Backpropagation:** D. Rumelhart, G. Hinton and R. Williams, "Learning representations by back-propagating errors", *Nature*, 1986.
- **Gradient descent, accelerated methods and lower bounds:** Y. Nesterov, *Lectures on Convex Optimization*, Springer, 2018.
- **Convexity:** S. Boyd and L. Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/), Cambridge University Press, 2004.
- **Edge of stability:** J. Cohen et al., [Gradient descent on neural networks typically occurs at the edge of stability](https://arxiv.org/abs/2103.00065), 2021.
- **SGD:** L. Bottou, F. Curtis and J. Nocedal, [Optimization methods for large-scale machine learning](https://arxiv.org/abs/1606.04838), 2018.

## Probability and statistics

- **Hoeffding:** W. Hoeffding, "Probability inequalities for sums of bounded random variables", *JASA*, 1963.
- **Johnson–Lindenstrauss:** W. Johnson and J. Lindenstrauss, 1984. Our proof follows S. Dasgupta and A. Gupta, "An elementary proof of a theorem of Johnson and Lindenstrauss", 2003, with Gaussian matrices.
- **James–Stein:** W. James and C. Stein, "Estimation with quadratic loss", 1961. Stein's lemma: C. Stein, "Estimation of the mean of a multivariate normal distribution", *Annals of Statistics*, 1981.
- **Double descent:** M. Belkin et al., [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118), 2019.
- **Conformal prediction:** V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005. A. Angelopoulos and S. Bates, [A gentle introduction to conformal prediction](https://arxiv.org/abs/2107.07511), 2021.

## Information theory

- **Source coding:** C. Shannon, "A mathematical theory of communication", 1948. D. Huffman, "A method for the construction of minimum-redundancy codes", 1952.
- **KL divergence, data processing:** T. Cover and J. Thomas, *Elements of Information Theory*, Wiley, 2006.
- **ELBO in deep learning:** D. Kingma and M. Welling, [Auto-encoding variational Bayes](https://arxiv.org/abs/1312.6114), 2013.

## Deep learning

- **Attention and its scaling:** A. Vaswani et al., [Attention is all you need](https://arxiv.org/abs/1706.03762), 2017.
- **Approximation:** G. Cybenko, "Approximation by superpositions of a sigmoidal function", 1989. The proof on our page is the elementary one-dimensional case.
- **Initialization:** K. He et al., [Delving deep into rectifiers](https://arxiv.org/abs/1502.01852), 2015.
- **Diffusion:** J. Ho, A. Jain and P. Abbeel, [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239), 2020.
- **Order without position vectors:** A. Haviv et al., [Transformer language models without positional encodings still learn positional information](https://arxiv.org/abs/2203.16634), 2022.
