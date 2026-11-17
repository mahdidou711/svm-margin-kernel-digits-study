import copy
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

from verify_reproducibility import compare, scientific_fields


RESULTS = Path(__file__).resolve().parents[1] / 'results'


def test_explicit_selection_of_scientific_fields():
    run = json.loads((RESULTS / 'polynomial_svm/run.json').read_text())
    modified = copy.deepcopy(run)
    modified['visual_inspection'] = 'Modified presentation'
    modified['versions'] = {'python': 'another environment'}
    assert scientific_fields(run, 'poly') == scientific_fields(modified, 'poly')
    modified['search']['best_score'] += 1e-10
    assert scientific_fields(run, 'poly') != scientific_fields(modified, 'poly')


def test_a_cv_score_difference_fails_the_comparison(tmp_path):
    original = RESULTS / 'polynomial_svm'
    for name in ('run.json', 'scientific.npz', 'cv_results.csv'):
        shutil.copy2(original / name, tmp_path / name)
    table = tmp_path / 'cv_results.csv'
    # Modify a fold score, not only the summary score stored in the JSON.

    frame = pd.read_csv(table, float_precision='round_trip')
    frame.loc[0, 'split0_test_score'] += 1e-10
    frame.to_csv(table, index=False)
    with pytest.raises(AssertionError):
        compare(original, tmp_path, 'poly')
