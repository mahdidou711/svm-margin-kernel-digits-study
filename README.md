# SVM margin, kernel and digits study

Three support vector machine experiments built on scikit-learn:

1. a maximum-margin linear SVM on two Gaussian clouds;
2. a polynomial kernel with cross-validated `C` and degree, plus Platt probability calibration;
3. kernel and `C` selection on the `load_digits` dataset, with an error analysis on a held-out half.

The data generators, random seeds, hyperparameter grids, cross-validation folds and train/test splits are fixed.

## Methodology

| | Data | Model and selection | Evaluation |
|---|---|---|---|
| **1. Linear SVM** | 100 points of class +1 around (0, 3) and 50 of class −1 around (3, 0), coordinate variances 0.15 and 0.2, seed 0 | `SVC(kernel='linear')`, default `C = 1` | Support vectors, margin width `2/‖w‖`; separability of the data checked by a linear program in the tests |
| **2. Polynomial kernel and Platt scaling** | 300 Gaussian points (variance 0.25, seed 0) labelled by their side of `y = x(x−1)(x+1)`, then shifted by ±0.2 in `x₂` to open a gap | `SVC(kernel='poly', gamma=1, coef0=1)`; grid `C ∈ {0.01, …, 1000}` × degree `1…6`; 5-fold `StratifiedKFold` without shuffling; first tied configuration in `ParameterGrid` order retained; final model fitted with `probability=True` (seed 0) | Mean CV accuracy; decision function and `P(Y=+1 \| x)` on a 200 × 200 grid |
| **3. Digits** | `load_digits`: 1797 images of 8 × 8 pixels, flattened to 64 raw features; first 898 samples for training, last 899 for testing (no shuffling) | `SVC(gamma=0.001)`; grid kernel ∈ {poly, rbf, sigmoid} × `C ∈ {0.01, …, 1000}`; 5-fold `StratifiedKFold` on the training half only; compared with the default `SVC(gamma=0.001)` as reference | Test accuracy, confusion matrix, confused pairs, per-image comparison with the reference |

The polynomial and digits experiments treat convergence warnings as errors during fitting. The digits search and both final fits use only the training half.

## Results

The results below come from running `make all` on a host with Python 3.12 and the pinned dependencies. The test suite checks selected results and behaviours. Use `make repro` to rerun the experiments and compare the numerical archives.

### Experiment 1: maximum-margin linear SVM

- 3 support vectors; training accuracy 100 %.
- `w = (−0.743, 0.521)`, `b = 0.227`; margin width `2/‖w‖ = 2.203`.

![Linear SVM margin](assets/svm_linear_margin.png)

### Experiment 2: polynomial kernel and Platt probabilities

- Best mean CV accuracy: **99.67 %** (299 of 300 validation samples correct).
- 17 of the 36 configurations reach this score, so the selection is a plateau rather than a unique optimum. The retained configuration is the first tie in grid order: `C = 0.1`, degree 5 (49 support vectors).
- On the 200 × 200 evaluation grid, 81 of 40,000 nodes have a decision-function sign different from `P(Y=+1 | x) > 0.5`; this is expected because Platt scaling is fitted separately from the SVM margin. On the 300 training points the two rules agree everywhere.

![Polynomial SVM decision and probability](assets/svm_poly_probability.png)

![Cross-validation scores](assets/cv_selection.png)

### Experiment 3: `load_digits` kernel selection and error analysis

| Kernel | Best mean CV accuracy (training half) |
|---|---|
| polynomial | 94.99 % |
| **RBF** | **96.00 %** (`C = 10`, retained) |
| sigmoid | 62.36 % |

- Held-out test accuracy of the selected model (`rbf`, `C = 10`): **97.00 %** (872 of 899; 27 errors).
- Default `SVC(gamma=0.001)` reference (RBF, `C = 1`): 96.89 % (871 of 899; 28 errors).
- Both models are wrong on 25 images; 3 images are wrong only for the reference and 2 only for the selected model.
- Most frequent confusions: 3 → 8 (4), 4 → 9 (4), 3 → 5 (3), 5 → 9 (3).

![Kernel selection on digits](assets/cv_kernels.png)

![Confusion matrix](assets/confusion_matrix.png)

![Frequent confusions](assets/errors.png)

Six example images from E. Alpaydin and C. Kaynak’s [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) dataset, via scikit-learn’s `load_digits`, are enlarged and annotated in this figure. The examples are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

![Selected model versus reference](assets/reference_comparison.png)

## Repository layout

```
src/linear_svm.py            experiment 1
src/polynomial_svm.py        experiment 2
src/digits_classification.py experiment 3
src/plotting.py              figures, redrawn from saved archives without training
src/common.py                shared helpers (bounds, versions, result archives)
tests/                       unit tests and exact reproducibility check
assets/                      figures shown in this README
results/                     generated outputs (ignored by Git)
```

## Installation and reproduction

Python 3.12 is recommended; the pinned versions in `requirements.txt` are those used for the reported numbers.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

```bash
make all       # run the three experiments (results/ and figures)
make figures   # redraw all figures from the saved archives, no training
make test      # run all experiments, then the test suite
make repro     # re-run everything and compare with the archives exactly
make clean     # remove results/ and caches
```

Use `make PYTHON=python3` (default) or `make PYTHON=.venv/bin/python` to choose the interpreter. Each experiment script also accepts `--output-dir`, and the first two accept `--seed`.

## Limitations

- Experiment 2 has no held-out set: the 99.67 % score is a cross-validation score used for selection, hence optimistically biased, and the 17-way tie means the retained setting is partly arbitrary.
- Experiment 3 fixes `gamma = 0.001` and uses raw, unnormalised pixels; the very low sigmoid scores reflect this choice, not an intrinsic limit of the sigmoid kernel.
- The 97.00 % versus 96.89 % difference corresponds to a single image (5 disagreements, 3 versus 2) and is not statistically meaningful. The error bars in the kernel figure are standard deviations across 5 folds, not confidence intervals.
- Datasets are small and low-dimensional; no claim is made about larger or more realistic data.
- Exact reproducibility is verified with the pinned library versions; other versions or platforms may change floating-point results slightly.

## License

MIT, see [LICENSE](LICENSE). Third-party attributions are listed in [NOTICE](NOTICE).
