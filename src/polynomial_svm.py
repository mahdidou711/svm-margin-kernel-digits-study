"""Experiment 2: polynomial kernel selection and Platt probability calibration."""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from common import bounds, save_results, versions
from plotting import figures_poly


CS = [0.01, 0.1, 1, 10, 100, 1000]
DEGREES = [1, 2, 3, 4, 5, 6]


def shift_cubic(X, delta=0.2):
    """Label points by their side of y = x(x-1)(x+1), then shift them by +-delta."""
    X = X.copy()
    x, y = X.T
    Y = np.where(y < x * (x - 1) * (x + 1), -1, 1)
    X[:, 1] += delta * Y
    return X, Y


def generate_cubic_data(n=300, mu=(0, 0), var=0.25, delta=0.2, seed=0):
    """Gaussian points (var is a variance) separated by a gap around the cubic."""
    X = np.random.default_rng(seed).multivariate_normal(mu, np.eye(2) * var, n)
    return shift_cubic(X, delta)


def class_probability(model, points, label=1):
    """Calibrated probability of `label`, whatever the column order of classes_."""
    col = np.flatnonzero(model.classes_ == label).item()
    return model.predict_proba(points)[:, col]


def mesh(X, nx=200, ny=200):
    """Nodes at pixel centres, so that imshow and contour are aligned."""
    lo, hi = bounds(X)
    dx, dy = (hi - lo) / [nx, ny]
    x = lo[0] + (np.arange(nx) + 0.5) * dx
    y = lo[1] + (np.arange(ny) + 0.5) * dy
    xx, yy = np.meshgrid(x, y, indexing='xy')
    return xx, yy, (lo[0], hi[0], lo[1], hi[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--probability-seed', type=int, default=0)
    parser.add_argument('--output-dir', default='results/polynomial_svm')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, Y = generate_cubic_data(seed=args.seed)
    cv = StratifiedKFold(5, shuffle=False)
    splits = list(cv.split(X, Y))
    grid = {'C': CS, 'degree': DEGREES}
    estimator = SVC(kernel='poly', gamma=1, coef0=1)
    gs = GridSearchCV(estimator, grid, cv=splits, scoring='accuracy',
                      n_jobs=1, refit=False, error_score='raise')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        gs.fit(X, Y)
        model = SVC(kernel='poly', gamma=1, coef0=1, probability=True,
                    random_state=args.probability_seed, **gs.best_params_).fit(X, Y)
    frame = pd.DataFrame(gs.cv_results_)
    frame.to_csv(out / 'cv_results.csv', index=False)

    xx, yy, extent = mesh(X)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    decision = model.decision_function(points).reshape(xx.shape)
    prediction = model.predict(points).reshape(xx.shape)
    proba = class_probability(model, points).reshape(xx.shape)
    tied = frame.loc[frame.rank_test_score == 1,
                     ['param_C', 'param_degree', 'mean_test_score']].to_dict('records')
    correct = sum(round(gs.cv_results_[f'split{i}_test_score'][gs.best_index_] * len(val))
                  for i, (_, val) in enumerate(splits))
    run = {
        'versions': versions(), 'seed': args.seed, 'probability_seed': args.probability_seed,
        'params': model.get_params(), 'estimator_params': estimator.get_params(),
        'search': {'grid': grid, 'best_params': gs.best_params_, 'best_score': gs.best_score_},
        'cv': {'n_splits': 5, 'shuffle': False, 'scoring': 'accuracy'},
        'splits': [{'train': t, 'validation': v} for t, v in splits],
        'selection_plateau': {
            'configurations': tied, 'count': len(tied), 'total': len(frame),
            'correct_predictions_cv': correct,
            'validation_samples_cv': sum(len(v) for _, v in splits),
            'selection': 'First tie in ParameterGrid order, not a unique optimum'
                         if len(tied) > 1 else 'Unique best score in the explored grid',
        },
        'classes': model.classes_, 'extent': extent,
        'grid_disagreements': int(np.count_nonzero(prediction != np.where(proba > 0.5, 1, -1))),
        'training_disagreements': int(np.count_nonzero(
            model.predict(X) != np.where(class_probability(model, X) > 0.5, 1, -1))),
    }
    save_results(out, run, X=X, Y=Y, xx=xx, yy=yy, decision=decision,
                 prediction=prediction, probability=proba, support=model.support_)
    figures_poly(out, show=args.show)
    print('Polynomial SVM: best parameters', gs.best_params_, '; ties =', len(tied))


if __name__ == '__main__':
    main()
