"""Exactly compare the scientific data of a fresh run with the saved results.

Presentation fields, timings and environment versions are excluded.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PARTS = {'linear': 'linear_svm', 'poly': 'polynomial_svm', 'digits': 'digits'}
SCRIPTS = {'linear': 'linear_svm', 'poly': 'polynomial_svm', 'digits': 'digits_classification'}
RUN_FIELDS = {
    'linear': ('seed', 'params', 'support_count'),
    'poly': ('seed', 'probability_seed', 'params', 'estimator_params', 'classes', 'extent',
             'selection_plateau', 'grid_disagreements', 'training_disagreements'),
    'digits': ('dataset', 'shapes', 'classes', 'train_indices', 'test_indices', 'cv_splits',
               'estimator_params', 'params', 'reference_params', 'kernel_scores', 'report',
               'reference_report', 'confused_pairs', 'error_count'),
}


def scientific_fields(run, part):
    result = {key: run[key] for key in RUN_FIELDS[part]}
    if part != 'linear':
        result['search'] = {key: run['search'][key] for key in ('grid', 'best_params', 'best_score')}
        result['cv'] = run['cv']
    if part == 'poly':
        result['splits'] = run['splits']
    return result


def compare(reference, actual, part):
    a = json.loads((reference / 'run.json').read_text())
    b = json.loads((actual / 'run.json').read_text())
    science_a, science_b = scientific_fields(a, part), scientific_fields(b, part)
    assert science_a == science_b, f'{part}: scientific fields of run.json differ'
    fingerprints = {}
    with np.load(reference / 'scientific.npz') as first, np.load(actual / 'scientific.npz') as second:
        assert set(first.files) == set(second.files)
        for key in first.files:
            assert first[key].dtype == second[key].dtype, key
            np.testing.assert_array_equal(first[key], second[key], err_msg=f'{part}.{key}')
            fingerprints[key] = hashlib.sha256(first[key].tobytes()).hexdigest()
    evidence = {'status': 'passed', 'equality': 'exact, no tolerance',
                'run_fields': list(science_a), 'sha256_identical_arrays': fingerprints,
                'reference_versions': a['versions'], 'current_versions': b['versions']}
    if part != 'linear':
        parameter = 'param_degree' if part == 'poly' else 'param_kernel'
        columns = ['param_C', parameter, 'params', *[f'split{i}_test_score' for i in range(5)],
                   'mean_test_score', 'std_test_score', 'rank_test_score']
        first = pd.read_csv(reference / 'cv_results.csv', float_precision='round_trip')
        second = pd.read_csv(actual / 'cv_results.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(first[columns], second[columns], check_exact=True)
        evidence.update(cv_rows=len(first), cv_columns=columns,
                        best_params=science_b['search']['best_params'],
                        best_score=science_b['search']['best_score'])
    if part == 'digits':
        names = ('errors.csv', 'report_selected.txt', 'report_reference.txt')
        for name in names:
            assert (reference / name).read_bytes() == (actual / name).read_bytes(), name
        evidence['identical_files'] = list(names)
    return evidence


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = ROOT / 'results' / 'repro' / 'comparison.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('{"status": "attempted"}\n')
    evidence = {}
    for part, name in PARTS.items():
        baseline = ROOT / 'results' / name
        again = ROOT / 'results' / 'repro' / name
        initial = json.loads((baseline / 'run.json').read_text())
        cmd = [sys.executable, str(ROOT / 'src' / f'{SCRIPTS[part]}.py'), '--output-dir', str(again)]
        if part in ('linear', 'poly'):
            cmd += ['--seed', str(initial['seed'])]
        if part == 'poly':
            cmd += ['--probability-seed', str(initial['probability_seed'])]
        subprocess.run(cmd, cwd=ROOT, check=True)
        evidence[part] = compare(baseline, again, part)
        print(f'{name}: data, parameters and scientific results exactly identical')
    report.write_text(json.dumps({
        'status': 'passed', 'parts': evidence,
        'excluded': ['CV timings', 'versions (recorded separately)', 'figures', 'logs'],
    }, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
