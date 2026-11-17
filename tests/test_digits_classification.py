import numpy as np
from sklearn import datasets
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

import digits_classification
from digits_classification import error_indices, evaluate


def test_evaluation_errors_and_no_error():
    y = np.array([0, 1, 2, 1])
    prediction = np.array([0, 2, 2, 1])
    matrix, report = evaluate(y, prediction)
    assert matrix.shape == (10, 10) and matrix.sum() == 4
    assert matrix[1, 2] == 1 and matrix.sum() - np.trace(matrix) == 1
    assert report['accuracy'] == 0.75
    positions, full = error_indices(y, y.copy(), np.arange(898, 902))
    assert positions.size == full.size == 0


def test_real_orchestration_without_leakage(monkeypatch):
    """Observe the real fit and predict calls of the orchestration, without replacing the models."""
    digits = datasets.load_digits()
    fits, searches, predictions = [], [], []
    original_fit, original_predict, original_grid_fit = SVC.fit, SVC.predict, GridSearchCV.fit

    def fit(self, X, y, *args, **kwargs):
        fits.append((X.copy(), y.copy()))
        return original_fit(self, X, y, *args, **kwargs)

    def grid_fit(self, X, y, *args, **kwargs):
        searches.append((X.copy(), y.copy(), self.cv, self.param_grid))
        return original_grid_fit(self, X, y, *args, **kwargs)

    def predict(self, X, *args, **kwargs):
        predictions.append(X.copy())
        return original_predict(self, X, *args, **kwargs)

    monkeypatch.setattr(SVC, 'fit', fit)
    monkeypatch.setattr(SVC, 'predict', predict)
    monkeypatch.setattr(GridSearchCV, 'fit', grid_fit)
    run, arrays, frame = digits_classification.experiment()
    X = digits.images.reshape(1797, 64)
    assert len(searches) == 1 and len(frame) == 18
    seen_X, seen_y, splits, grid = searches[0]
    np.testing.assert_array_equal(seen_X, X[:898])
    np.testing.assert_array_equal(seen_y, digits.target[:898])
    assert grid == {'kernel': ['poly', 'rbf', 'sigmoid'], 'C': digits_classification.CS}
    for train, val in splits:
        assert not np.intersect1d(train, val).size
        assert max(train.max(), val.max()) < 898
    expected_fits = [(X[train], digits.target[train])
                     for _ in range(len(frame)) for train, _ in splits]
    expected_fits += [(X[:898], digits.target[:898])] * 2
    assert len(fits) == len(expected_fits) == 92
    for (seen_X, seen_y), (expected_X, expected_y) in zip(fits, expected_fits):
        np.testing.assert_array_equal(seen_X, expected_X)
        np.testing.assert_array_equal(seen_y, expected_y)
    for data in predictions[-2:]:
        np.testing.assert_array_equal(data, X[898:])
    np.testing.assert_array_equal(arrays['train_indices'], np.arange(898))
    np.testing.assert_array_equal(arrays['test_indices'], np.arange(898, 1797))
    positions, full = arrays['test_errors'], arrays['full_errors']
    np.testing.assert_array_equal(full, positions + 898)
    np.testing.assert_array_equal(X[898:][positions].reshape(-1, 8, 8), digits.images[full])
    np.testing.assert_array_equal(arrays['y'][full], digits.target[898:][positions])
    assert arrays['confusion'].sum() == arrays['reference_confusion'].sum() == 899
    assert arrays['confusion'].sum() - np.trace(arrays['confusion']) == len(positions)
    assert run['error_count'] == len(positions)
