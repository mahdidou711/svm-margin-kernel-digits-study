"""Experiment 1: maximum-margin linear SVM on two Gaussian clouds."""
import argparse

import numpy as np
from sklearn.svm import SVC

from common import save_results, versions
from plotting import figures_linear


def generate_clouds(n1=100, n2=50, mu1=(0, 3), mu2=(3, 0), var1=0.15, var2=0.2, seed=0):
    """Two Gaussian clouds; var1 and var2 are the variances of each coordinate."""
    rng = np.random.default_rng(seed)
    X = np.concatenate((rng.multivariate_normal(mu1, np.eye(2) * var1, n1),
                        rng.multivariate_normal(mu2, np.eye(2) * var2, n2)))
    return X, np.r_[np.ones(n1), -np.ones(n2)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='results/linear_svm')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)

    X, Y = generate_clouds(seed=args.seed)
    model = SVC(kernel='linear').fit(X, Y)
    run = {'versions': versions(), 'seed': args.seed,
           'params': model.get_params(), 'support_count': len(model.support_)}
    save_results(args.output_dir, run, X=X, Y=Y,
                 decision=model.decision_function(X), prediction=model.predict(X),
                 support=model.support_, coef=model.coef_, intercept=model.intercept_)
    figures_linear(args.output_dir, show=args.show)
    print('Linear SVM: support vectors =', len(model.support_))


if __name__ == '__main__':
    main()
