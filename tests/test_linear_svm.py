import numpy as np
import pytest
from scipy.optimize import linprog
from sklearn.svm import SVC

from plotting import line_points, linear_figure, plt
from linear_svm import generate_clouds


def separability(X, Y):
    """Feasibility of y(w.x+b) >= 1, independent of the SVM C."""
    A = -Y[:, None] * np.column_stack((X, np.ones(len(X))))
    result = linprog(np.zeros(3), A_ub=A, b_ub=-np.ones(len(X)),
                     bounds=[(None, None)] * 3, method='highs',
                     options={'primal_feasibility_tolerance': 1e-7})
    if not result.success:
        raise ValueError('Separability not established: ' + result.message)
    residual = float(np.max(A @ result.x + 1))
    assert residual <= 1e-7
    return result.x, residual


def x():
    X, y = generate_clouds()
    assert X.shape == (150, 2)
    assert (y == 1).sum() == 100
    separability(X, y)
    with pytest.raises(ValueError):
        separability(np.array([[0., 0.], [0., 0.]]), np.array([-1, 1]))


def test_lines_support_vectors_and_second_dataset():
    for w in (np.array([1., 0.]), np.array([0., 1.])):
        for level in (-1, 0, 1):
            x, y = line_points(w, 0, level, np.array([-2., -2.]), np.array([2., 2.]))
            np.testing.assert_allclose(np.column_stack((x, y)) @ w, level, atol=1e-8)
    X, y = generate_clouds(seed=1)
    model = SVC(kernel='linear').fit(X, y)
    np.testing.assert_array_equal(model.support_vectors_, X[model.support_])
    signed = y[model.support_] * model.decision_function(model.support_vectors_)
    free = np.abs(model.dual_coef_[0]) < model.C - 1e-8
    assert np.all(np.abs(signed[free] - 1) <= 1e-2)
    assert np.all(signed[~free] <= 1 + 1e-2)
    fig, ax = linear_figure(X, y, model.coef_[0], model.intercept_[0], model.support_)
    assert ax.get_aspect() == 1
    for level, line in zip((-1, 0, 1), ax.lines):
        points = np.column_stack(line.get_data())
        np.testing.assert_allclose(model.decision_function(points), level, atol=1e-8, rtol=0)
    plt.close(fig)
