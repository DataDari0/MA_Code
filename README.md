# McCormick Relaxations for Neural Network Verification

Code repository for the master's thesis "Verification of Neural Networks using McCormick Relaxations" (Dario Wagner, 2026).


## 1. Purpose of This Repository

This repository is a reproducible software "playground". It has work that helps to understand the topic better. Examples are small experiments, prototypes and tests of known methods. This work supports the main goal.
It does these tasks:

1. Load a trained neural network (NN).
2. Propagate McCormick relaxations through the NN.
3. Calculate lower and upper bounds for the outputs of the NN on an input region.
4. Use the bounds to verify the robustness of the NN.
5. Compare the results with known methods (IBP, DeepZ, CROWN).

The research question: How much tighter are McCormick relaxations than the known methods? Does the better tightness justify the higher computation cost?

The primary scope is the verification of NNs that are already trained.
Certified training is only the motivation. It is not the primary scope.

## 2. Verification Problem

- Input `x`, correct label `y`, radius `eps > 0`.
- Input region: `B_eps(x) = { x0 : ||x0 - x||_inf <= eps }`. This is a box: `l0 = x - eps`, `u0 = x + eps`.
- Network: `h = h_L ∘ ... ∘ h_1`. Layer types: affine (`W x + b`) and activation (ReLU, later SiLU).
- Specification: for each class `y' != y`, let `c = e_{y'} - e_y`.
- The NN is robust at `x` if `c^T h(x0) < 0` for all `x0` in `B_eps(x)` and all `y' != y`.
- Method: Calculate an upper bound `U` of `max c^T h(x0)` over `B_eps(x)`.
  - If `U < 0`, the property is verified.
  - If `U >= 0`, the result is "unknown". It is not a counterexample.
- A tighter relaxation gives a smaller `U`. Thus it verifies more inputs.

## 3. McCormick Relaxations (Core of the Code)

A McCormick object for a scalar value `v(x0)` has four parts:

| Part | Meaning |
|---|---|
| `lb`, `ub` | Interval bounds of `v` on the box (as in IBP) |
| `cv` | Convex underestimator: `cv(x0) <= v(x0)` |
| `cc` | Concave overestimator: `cc(x0) >= v(x0)` |

IBP propagates only `lb` and `ub`. McCormick also propagates `cv` and `cc`. Thus it keeps the dependency on the input `x0`.

Composition rule for `g = F ∘ f`, with `f` in a compact interval `Z`:

```
g_cv(x0) = F_cv( mid(f_cv(x0), f_cc(x0), z_min) )
g_cc(x0) = F_cc( mid(f_cv(x0), f_cc(x0), z_max) )
```

- `mid` gives the middle value of three values.
- `z_min` minimizes `F_cv` on `Z`. `z_max` maximizes `F_cc` on `Z`.
- Apply the rule layer by layer. The result is a relaxation of the full NN.

Implementation notes:

- Affine layer: use `cv` of the input at positive weights and `cc` at negative weights for the output `cv`. Do the opposite for the output `cc`. The interval part works as in IBP.
- ReLU is convex. Thus its convex underestimator is ReLU itself. Its concave overestimator on `[l, u]` with `l < 0 < u` is the secant line.
- `cv` and `cc` are functions of `x0`. To get numerical bounds, minimize `cv` and maximize `cc` over the box. Two options:
  - Evaluate at sample points or a reference point (simple, gives valid but weaker bounds).
  - Propagate subgradients. Then each `cv` / `cc` gives an affine bound. Minimize the affine bound over the box in closed form.
- Apply the specification vector `c` as a last linear layer before you calculate the bound. Do not bound each logit separately and then subtract. That loses tightness.
- All bounds must be sound. Floating-point rounding must not make a bound invalid. Make a note of where the code does not use outward rounding.

## 4. Minimum Viable Product (MVP)

1. Load a trained MLP. The model format is open (ONNX, PyTorch, JAX or other).
2. Activation: ReLU first. SiLU after ReLU works.
3. Application (select one): image classification (MNIST, CIFAR-10), or regression of one scalar quantity.
4. Implement McCormick propagation through the MLP.
5. Implement IBP as the baseline in the same code.
6. Compare with DeepZ and CROWN. Existing libraries are permitted (for example auto_LiRPA / alpha-beta-CROWN).
7. Make all experiments reproducible: fixed seeds, saved models, one command per experiment.

## 5. Metrics for the Comparison

For each method (McCormick, IBP, DeepZ, CROWN), measure:

- Tightness: width of the output bounds. Also the width per layer, to see how tightness changes through many layers.
- Certification quality: percentage of test inputs that are verified for a given `eps`.
- Computation cost: run time and memory.
- Continuity and sensitivity of the bounds as a function of the NN weights. (These properties are important for the "certified training paradox". See Jovanović et al. 2022.)



## 6. References

- Jovanović et al. (2022): On the Paradox of Certified Training. TMLR. Blog: https://www.sri.inf.ethz.ch/blog/paradox
- McCormick (1976): Computability of Global Solutions to Factorable Nonconvex Programs. Math. Programming 10(1).
- Albarghouthi (2021): Introduction to Neural Network Verification, chapters 8 and 11: https://verifieddeeplearning.com/nnv_book.pdf
- Moore et al.: Introduction to Interval Analysis, chapters 1 and 2: https://epubs.siam.org/doi/10.1137/1.9780898717716
- McCormick in AD and on GPU: https://neilkichler.github.io/workshop_diffprog_ppopp/abstract.pdf, visual example: https://neilkichler.github.io/cse25_relaxed_ad/slides.pdf (slide 13)
- Supervisor libraries (optional): https://github.com/neilkichler/cuinterval, https://github.com/neilkichler/cumccormick
- Zhang et al. (2018): CROWN. NeurIPS 31.
- Singh et al. (2019): DeepPoly / DeepZ context. POPL. https://dl.acm.org/doi/abs/10.1145/3290354
- VNN-COMP 2024 (overview of tools): https://arxiv.org/abs/2412.19985
- alpha-beta-CROWN (state of the art): https://github.com/Verified-Intelligence/alpha-beta-CROWN
