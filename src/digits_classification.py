"""Experiment 3: kernel and C selection on handwritten digits, with error analysis."""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC

from common import save_results, versions
from plotting import figures_digits


CS = [0.01, 0.1, 1, 10, 100, 1000]
KERNELS = ['poly', 'rbf', 'sigmoid']
LABELS = list(range(10))


def error_indices(y, prediction, test_indices):
    """Positions of the errors in the test set and their indices in the full dataset."""
    positions = np.flatnonzero(y != prediction)
    return positions, test_indices[positions]


def evaluate(y, prediction):
    """Confusion matrix and per-class report over the ten digit labels."""
    matrix = confusion_matrix(y, prediction, labels=LABELS)
    report = classification_report(y, prediction, labels=LABELS,
                                   output_dict=True, zero_division=0)
    return matrix, report


def experiment():
    """The test half is kept out of the search and of both final fits."""
    digits = datasets.load_digits()
    images, y = digits.images, digits.target
    X = images.reshape(len(images), -1)
    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X, y, np.arange(len(y)), test_size=0.5, shuffle=False)
    splits = list(StratifiedKFold(5, shuffle=False).split(X_train, y_train))
    estimator = SVC(gamma=0.001)
    grid = {'kernel': KERNELS, 'C': CS}
    gs = GridSearchCV(estimator, grid, cv=splits, scoring='accuracy',
                      n_jobs=1, refit=False, error_score='raise')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        gs.fit(X_train, y_train)
        model = SVC(gamma=0.001, **gs.best_params_).fit(X_train, y_train)
        reference = SVC(gamma=0.001).fit(X_train, y_train)
    prediction = model.predict(X_test)
    reference_prediction = reference.predict(X_test)
    matrix, report = evaluate(y_test, prediction)
    reference_matrix, reference_report = evaluate(y_test, reference_prediction)
    positions, full_indices = error_indices(y_test, prediction, test_idx)
    frame = pd.DataFrame(gs.cv_results_)
    pairs = [{'target': i, 'prediction': j, 'count': int(matrix[i, j])}
             for i in LABELS for j in LABELS if i != j and matrix[i, j]]
    pairs.sort(key=lambda row: (-row['count'], row['target'], row['prediction']))
    run = {
        'versions': versions(), 'dataset': 'sklearn.datasets.load_digits',
        'shapes': {'images': images.shape, 'data': X.shape,
                   'train': X_train.shape, 'test': X_test.shape},
        'classes': LABELS, 'train_indices': train_idx, 'test_indices': test_idx,
        'cv_splits': [{'train': train_idx[t], 'validation': train_idx[v]} for t, v in splits],
        'cv': {'n_splits': 5, 'shuffle': False, 'scoring': 'accuracy'},
        'estimator_params': estimator.get_params(), 'params': model.get_params(),
        'reference_params': reference.get_params(),
        'search': {'grid': grid, 'best_params': gs.best_params_, 'best_score': gs.best_score_},
        'kernel_scores': frame.groupby('param_kernel', sort=False)['mean_test_score'].max().to_dict(),
        'report': report, 'reference_report': reference_report,
        'confused_pairs': pairs, 'error_count': len(positions),
    }
    arrays = {'X': X, 'y': y, 'train_indices': train_idx, 'test_indices': test_idx,
              'prediction': prediction, 'reference_prediction': reference_prediction,
              'confusion': matrix, 'reference_confusion': reference_matrix,
              'test_errors': positions, 'full_errors': full_indices}
    return run, arrays, frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='results/digits')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    run, arrays, frame = experiment()
    save_results(out, run, **arrays)
    frame.to_csv(out / 'cv_results.csv', index=False)
    positions, full_indices = arrays['test_errors'], arrays['full_errors']
    y_test = arrays['y'][arrays['test_indices']]
    pd.DataFrame({'test_position': positions, 'dataset_index': full_indices,
                  'target': y_test[positions], 'prediction': arrays['prediction'][positions]}
                 ).to_csv(out / 'errors.csv', index=False)
    for name, key in (('selected', 'prediction'), ('reference', 'reference_prediction')):
        (out / f'report_{name}.txt').write_text(classification_report(
            y_test, arrays[key], labels=LABELS, zero_division=0))
    figures_digits(out, show=args.show)
    print('Digits: best parameters', run['search']['best_params'], '; errors =', len(positions))


if __name__ == '__main__':
    main()
