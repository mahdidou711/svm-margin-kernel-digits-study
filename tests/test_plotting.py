from pathlib import Path
import shutil

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

import plotting


RESULTS = Path(__file__).resolve().parents[1] / 'results'


def test_representative_errors_and_coverage():
    with np.load(RESULTS / 'digits/scientific.npz') as d:
        y = d['y'][d['test_indices']]
        positions = d['test_errors']
        selected = plotting.representative_errors(y, d['prediction'], positions)
        assert len(selected) == 6
        assert set(selected) <= set(positions)
        assert len(set(zip(y[selected], d['prediction'][selected]))) == 6
    assert plotting.representative_errors(np.array([1]), np.array([1]), np.array([], dtype=int)).size == 0


def test_regeneration_without_training(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('Figures must not train any model')

    monkeypatch.setattr(SVC, 'fit', forbidden)
    monkeypatch.setattr(GridSearchCV, 'fit', forbidden)
    drawn = []
    original = plotting.gallery

    def gallery(images, y, prediction, positions, *args, **kwargs):
        drawn.append(positions.copy())
        return original(images, y, prediction, positions, *args, **kwargs)

    monkeypatch.setattr(plotting, 'gallery', gallery)
    for part in ('linear_svm', 'polynomial_svm', 'digits'):
        dest = tmp_path / part
        dest.mkdir()
        for name in ('run.json', 'scientific.npz', 'cv_results.csv'):
            source = RESULTS / part / name
            if source.exists():
                shutil.copy2(source, dest / name)
    plotting.main(['--results-dir', str(tmp_path)])
    expected = {'linear_svm/svm_linear_margin.png', 'polynomial_svm/svm_poly_probability.png',
                'polynomial_svm/data_and_boundary.png', 'polynomial_svm/cv_selection.png',
                *{'digits/' + name + '.png' for name in (
                    'examples', 'cv_kernels', 'confusion_matrix', 'confusion_off_diagonal',
                    'errors', 'reference_comparison', 'reference_divergences',
                    'errors_full_01', 'errors_full_02', 'errors_full_03')}}
    actual = {str(p.relative_to(tmp_path)) for p in tmp_path.glob('*/*.png')}
    assert actual == expected
    assert not list(tmp_path.rglob('*.tex'))
    with np.load(RESULTS / 'digits/scientific.npz') as data:
        assert len(drawn[0]) == 6
        np.testing.assert_array_equal(np.concatenate(drawn[1:]), data['test_errors'])
