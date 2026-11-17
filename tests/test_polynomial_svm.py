import numpy as np
from sklearn.svm import SVC

from plotting import contours_svm, plt
from polynomial_svm import class_probability, generate_cubic_data, mesh, shift_cubic


def test_shift_and_label_gap():
    points = np.array([[0., 0.], [0., 0.1], [0., -0.1]])
    X, y = shift_cubic(points)
    np.testing.assert_array_equal(y, [1, 1, -1])
    np.testing.assert_allclose(X[:, 1], [0.2, 0.3, -0.3])
    X, y = generate_cubic_data()
    x = X[:, 0]
    assert np.all(y * (X[:, 1] - x * (x - 1) * (x + 1)) >= 0.2 - 1e-12)


def test_rectangular_pixel_centres():
    xx, yy, (left, right, bottom, top) = mesh(np.array([[0., 0.], [2., 4.]]), 7, 11)
    assert xx.shape == yy.shape == (11, 7)
    np.testing.assert_allclose(xx[0], left + (np.arange(7) + 0.5) * (right - left) / 7)
    np.testing.assert_allclose(yy[:, 0], bottom + (np.arange(11) + 0.5) * (top - bottom) / 11)


def contour_residuals(model, contours):
    result = {}
    for level, segments in zip(contours.levels, contours.allsegs):
        vertices = np.concatenate([s for s in segments if len(s)])
        result[level] = np.abs(model.decision_function(vertices) - level)
    return result


def test_reversed_classes_and_affine_contours():
    class Model:
        classes_ = np.array([1, -1])

        def predict_proba(self, X):
            return np.tile([0.8, 0.2], (len(X), 1))

        def decision_function(self, points):
            return points[:, 0] + 2 * points[:, 1]

    model = Model()
    np.testing.assert_allclose(class_probability(model, [[0, 0]]), [0.8])
    xx, yy = np.meshgrid(np.linspace(-2, 2, 11), np.linspace(-2, 2, 11))
    fig, ax = plt.subplots()
    cs = contours_svm(ax, xx, yy, xx + 2 * yy)
    for residuals in contour_residuals(model, cs).values():
        np.testing.assert_allclose(residuals, 0, atol=1e-12)
    plt.close(fig)


def test_decision_probability_and_alignment():
    X, y = generate_cubic_data()
    model = SVC(kernel='poly', gamma=1, coef0=1, C=0.1, degree=5,
                probability=True, random_state=0).fit(X, y)
    xx, yy, _ = mesh(X, 7, 11)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    decision = model.decision_function(points).reshape(xx.shape)
    proba = class_probability(model, points).reshape(xx.shape)
    assert np.isfinite(decision).all() and np.isfinite(proba).all()
    assert np.all((proba >= 0) & (proba <= 1))
    for row, col in ((0, 0), (10, 6), (5, 3)):
        p = [[xx[row, col], yy[row, col]]]
        np.testing.assert_allclose(model.decision_function(p)[0], decision[row, col], atol=1e-12)
        np.testing.assert_allclose(class_probability(model, p)[0], proba[row, col], atol=1e-12)
