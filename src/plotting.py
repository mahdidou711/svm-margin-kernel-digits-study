"""Figures, regenerated from the saved numerical archives without any training."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.mplconfig'))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from common import bounds


PLUM, INK, GREY = '#63003C', '#313E48', '#67757F'
BLUE, GREEN, RULE = '#004E7D', '#006F69', '#D6DBDF'
PROBABILITY = LinearSegmentedColormap.from_list('probability', ['#8FBBD9', '#FFFFFF', '#E0A9C6'])
COUNTS = LinearSegmentedColormap.from_list('counts', ['#FFFFFF', '#E5CEDD', PLUM])


def configure_style(show=False):
    if not show:
        plt.switch_backend('Agg')
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Open Sans', 'DejaVu Sans'],
        'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': RULE,
        'xtick.color': GREY, 'ytick.color': GREY,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.8, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })


def save_figure(fig, out, name, show=False):
    for fmt in ('pdf', 'png'):
        fig.savefig(Path(out) / f'{name}.{fmt}', dpi=300, bbox_inches='tight', pad_inches=0.12)
    if show:
        plt.show()
    plt.close(fig)


def line_points(w, b, level, lo, hi):
    """Two points of w.x + b = level, including for a vertical line."""
    if np.all(w == 0):
        raise ValueError('Zero normal vector')
    if abs(w[1]) >= abs(w[0]):
        x = np.array([lo[0], hi[0]])
        return x, (level - b - w[0] * x) / w[1]
    y = np.array([lo[1], hi[1]])
    return (level - b - w[1] * y) / w[0], y


def plot_classes(ax, X, Y):
    for label, color, marker in ((1, 'red', 'o'), (-1, 'blue', '^')):
        ax.scatter(*X[Y == label].T, c=color, marker=marker, s=23,
                   edgecolors='white', linewidths=0.6, zorder=4,
                   label=f'Class {label:+d}'.replace('-', '−'))
    ax.set(xlabel=r'$x_1$', ylabel=r'$x_2$')


def linear_figure(X, Y, w, b, support):
    fig, ax = plt.subplots(figsize=(6.2, 5.4), layout='constrained')
    lo, hi = bounds(X)
    plot_classes(ax, X, Y)
    ax.scatter(*X[support].T, s=100, facecolors='none', edgecolors='black',
               linewidths=1.2, zorder=5, label='Support vectors')
    center = (lo + hi) / 2
    foot = center - (w @ center + b) * w / (w @ w)
    for level in (-1, 0, 1):
        x, y = line_points(w, b, level, lo, hi)
        ax.plot(x, y, color='black' if level == 0 else 'green',
                ls='-' if level == 0 else '--', lw=1.6, zorder=2)
        point = foot + level * w / (w @ w)
        # The label is shifted along the line, away from the arrow.
        tangent = np.array([-w[1], w[0]]) / np.linalg.norm(w)
        point = point + 0.9 * tangent
        ax.text(*point, f'$f={level:+d}$' if level else '$f=0$',
                color='black' if level == 0 else 'green', fontsize=10,
                ha='center', va='center',
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.9, 'pad': 2})
    p, q = foot - w / (w @ w), foot + w / (w @ w)
    ax.annotate('', xy=q, xytext=p, arrowprops={'arrowstyle': '<->', 'color': PLUM, 'lw': 1.6})
    ax.annotate(r'$2/\|w\|$' + f' = {2 / np.linalg.norm(w):.3f}', xy=foot,
                xytext=(12, 18), textcoords='offset points', color=PLUM, zorder=6,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 1})
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect='equal',
           title='Linear separation and margin width')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    return fig, ax


def figures_linear(out, show=False):
    configure_style(show)
    with np.load(Path(out) / 'scientific.npz') as data:
        fig, _ = linear_figure(data['X'], data['Y'], data['coef'][0],
                               data['intercept'][0], data['support'])
    save_figure(fig, out, 'svm_linear_margin', show)


def contours_svm(ax, xx, yy, decision, labels=True):
    cs = ax.contour(xx, yy, decision, levels=[-1, 0, 1],
                    colors=['blue', 'black', 'red'], linestyles=['--', '-', '--'],
                    linewidths=[1.5, 2, 1.5], zorder=3)
    if labels:
        ax.clabel(cs, fmt={-1: '$f=-1$', 0: '$f=0$', 1: '$f=+1$'}, fontsize=9)
    return cs


def poly_cv_curves(frame, run):
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 7.4), layout='constrained')
    colors = [PLUM, BLUE, GREEN, '#A3214A', '#8A6500', GREY]
    # The last (grey) series is wide and set back: a series drawn over it stays visible.
    styles = [{'ls': '-', 'marker': 'o'}, {'ls': '-', 'marker': 's'}, {'ls': '-', 'marker': '^'},
              {'ls': '-', 'marker': 'v'}, {'ls': '--', 'marker': 'D', 'lw': 2.2, 'zorder': 3},
              {'ls': '-', 'marker': 'o', 'lw': 6, 'alpha': 0.45, 'ms': 8, 'zorder': 1}]
    for ax, key, label in ((axes[0], 'param_degree', 'd = {:g}'), (axes[1], 'param_C', 'C = {:g}')):
        x = 'param_C' if key == 'param_degree' else 'param_degree'
        for (value, rows), color, style in zip(frame.groupby(key), colors, styles):
            ax.plot(rows[x], rows.mean_test_score, color=color, label=label.format(value),
                    **{'lw': 1.8, 'ms': 5, 'zorder': 2, **style})
    axes[0].set(xscale='log', xlabel='$C$', title='Effect of regularisation')
    axes[1].set(xlabel='Polynomial degree', xticks=sorted(frame.param_degree.unique()),
                title='Effect of the degree')
    tied = frame[frame.rank_test_score == 1]
    best = run['search']['best_params']
    for ax, col, selected in ((axes[0], 'param_C', best['C']),
                              (axes[1], 'param_degree', best['degree'])):
        ax.scatter(tied[col], tied.mean_test_score, marker='o', s=65,
                   facecolors='none', edgecolors=INK, linewidths=0.7, zorder=4)
        ax.scatter([selected], [run['search']['best_score']], marker='*', s=140,
                   color='black', zorder=5)
        ax.set(ylabel='Mean CV accuracy', ylim=(0.94, 1.003))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, ncol=2, loc='lower right')
    fig.suptitle(f'5-fold cross-validation: {len(tied)} tied settings out of {len(frame)}\n'
                 'Circles: best scores; star: selected setting', fontsize=12)
    return fig


def label_contours(ax, cs, x_target):
    """Put each label on the contour point closest to x = x_target."""
    positions = []
    for paths in cs.allsegs:
        vertices = np.vstack(paths)
        positions.append(tuple(vertices[np.argmin(np.abs(vertices[:, 0] - x_target))]))
    ax.clabel(cs, fmt={-1: '$f=-1$', 0: '$f=0$', 1: '$f=+1$'}, fontsize=9,
              manual=positions, inline_spacing=6)


def probability_figure(X, Y, xx, yy, decision, probability, extent):
    fig, ax = plt.subplots(figsize=(6.2, 5.3), layout='constrained')
    image = ax.imshow(probability, extent=extent, origin='lower',
                      interpolation='nearest', vmin=0, vmax=1, cmap=PROBABILITY, aspect='auto')
    cs = contours_svm(ax, xx, yy, decision, labels=False)
    label_contours(ax, cs, x_target=1.2)
    plot_classes(ax, X, Y)
    ax.set_title('Polynomial SVM: decision function and probability')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.colorbar(image, ax=ax, label=r'$P(Y=+1\mid x)$', shrink=0.85)
    return fig


def figures_poly(out, show=False):
    configure_style(show)
    out = Path(out)
    run = json.loads((out / 'run.json').read_text())
    with np.load(out / 'scientific.npz') as d:
        X, Y, xx, yy = d['X'], d['Y'], d['xx'], d['yy']
        decision, probability = d['decision'], d['probability']
    save_figure(probability_figure(X, Y, xx, yy, decision, probability, run['extent']),
                out, 'svm_poly_probability', show)

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 4.8), sharex=True, sharey=True, layout='constrained')
    lo, hi = bounds(X)
    x = np.linspace(lo[0], hi[0], 500)
    for ax in axes:
        plot_classes(ax, X, Y)
        ax.plot(x, x * (x - 1) * (x + 1), color=PLUM, ls=':', label='Generating cubic')
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
        ax.grid(alpha=0.15)
    axes[0].set_title('Data shifted by ±δ')
    contours_svm(axes[1], xx, yy, decision, labels=False)
    axes[1].set_title('Learned boundary and ±1 levels')
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color='black'))
    labels.append('Learned boundary (right)')
    handles.extend([Line2D([], [], color='blue', ls='--'),
                    Line2D([], [], color='red', ls='--')])
    labels.extend(['Level −1', 'Level +1'])
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    save_figure(fig, out, 'data_and_boundary', show)
    save_figure(poly_cv_curves(pd.read_csv(out / 'cv_results.csv'), run), out, 'cv_selection', show)


def kernel_cv_curves(frame, run):
    fig, ax = plt.subplots(figsize=(6.2, 4.4), layout='constrained')
    names = {'poly': 'Polynomial', 'rbf': 'RBF', 'sigmoid': 'Sigmoid'}
    for kernel, color, marker in (('poly', PLUM, 's'), ('rbf', BLUE, 'o'), ('sigmoid', GREEN, '^')):
        rows = frame[frame.param_kernel == kernel]
        ax.errorbar(rows.param_C, rows.mean_test_score, yerr=rows.std_test_score,
                    color=color, marker=marker, capsize=3, label=names[kernel])
    best = run['search']['best_params']
    ax.scatter([best['C']], [run['search']['best_score']], marker='*', s=160,
               c='black', zorder=5, label='Selected setting')
    ax.set(xscale='log', xlabel='$C$', ylabel='Mean CV accuracy', ylim=(0, 1.03),
           title='Kernel selection: γ = 0.001, raw pixel values')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc='lower right')
    fig.supxlabel('Bars: ±1 standard deviation across the 5 folds (not a confidence interval)', fontsize=10)
    return fig


def confusion_figure(matrix, off_diagonal=False):
    values = matrix.copy()
    if off_diagonal:
        np.fill_diagonal(values, 0)
    fig, ax = plt.subplots(figsize=(6.2, 5.3), layout='constrained')
    image = ax.imshow(values, cmap=COUNTS, vmin=0, vmax=max(1, values.max()))
    for (i, j), value in np.ndenumerate(values):
        if value:
            ax.text(j, i, str(value), ha='center', va='center', fontsize=10,
                    color='white' if value > values.max() * 0.55 else INK)
    ax.set(xticks=range(10), yticks=range(10), xlabel='Predicted class', ylabel='True class',
           title='Off-diagonal confusions' if off_diagonal else 'Confusion matrix of the selected model')
    cbar = fig.colorbar(image, ax=ax, shrink=0.85)
    cbar.set_label('Errors (diagonal masked)' if off_diagonal else 'Number of images')
    cbar.ax.yaxis.get_major_locator().set_params(integer=True)
    return fig


def gallery(images, y, prediction, positions, test_indices, title, ncols=3):
    rows = max(1, (len(positions) + ncols - 1) // ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(6.2, 2.25 * rows),
                             squeeze=False, layout='constrained')
    for ax in axes.flat:
        ax.axis('off')
    for ax, pos in zip(axes.flat, positions):
        idx = test_indices[pos]
        ax.imshow(images[idx], cmap='gray_r', vmin=0, vmax=16, interpolation='nearest')
        ax.set_title(f'{y[pos]} $\\to$ {prediction[pos]}\nindex {idx}', fontsize=11)
    fig.suptitle(title, fontsize=12)
    return fig


def representative_errors(y, prediction, positions, n=6):
    """One case per confusion pair, by frequency then classes; first index of each pair."""
    pairs, counts = np.unique(np.column_stack((y[positions], prediction[positions])),
                              axis=0, return_counts=True)
    order = sorted(range(len(pairs)), key=lambda i: (-counts[i], *pairs[i]))
    return np.array([next(p for p in positions if (y[p], prediction[p]) == tuple(pairs[i]))
                     for i in order[:n]], dtype=int)


def comparison_figure(y, prediction, reference):
    e, er = prediction != y, reference != y
    table = np.array([[(~e & ~er).sum(), (~e & er).sum()],
                      [(e & ~er).sum(), (e & er).sum()]])
    fig, ax = plt.subplots(figsize=(6.2, 3.3), layout='constrained')
    ax.imshow([[0, 1], [1, 2]], cmap=LinearSegmentedColormap.from_list(
        'comparison', ['#EAF5F3', '#EAF2F7', '#F3E7EE']), vmin=0, vmax=2)
    descriptions = [['Both correct', 'Only reference wrong'],
                    ['Only selected wrong', 'Both wrong']]
    for (i, j), value in np.ndenumerate(table):
        ax.text(j, i, f'{value}\n{descriptions[i][j]}', ha='center', va='center', fontsize=10)
    ax.set(xticks=[0, 1], xticklabels=['Correct', 'Wrong'], yticks=[0, 1],
           yticklabels=['Correct', 'Wrong'], xlabel='Reference model', ylabel='Selected model',
           title=f'Same test set: {e.sum()} errors versus {er.sum()} for the reference', aspect='auto')
    return fig


def divergences_figure(images, y, prediction, reference, test_idx):
    positions = np.flatnonzero((prediction != y) != (reference != y))
    columns = min(3, max(1, len(positions)))
    rows = max(1, (len(positions) + columns - 1) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6.2, 2.7 * rows + 0.4),
                             squeeze=False, layout='constrained')
    for ax in axes.flat:
        ax.axis('off')
    for ax, pos in zip(axes.flat, positions):
        ax.axis('on')
        ax.imshow(images[test_idx[pos]], cmap='gray_r', vmin=0, vmax=16, interpolation='nearest')
        ax.set_title(f'Target {y[pos]}\nindex {test_idx[pos]}', fontsize=11)
        ax.set_xlabel(f'Selected: {prediction[pos]}\nRef.: {reference[pos]}', fontsize=10)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f'{len(positions)} images where only one of the two models is correct', fontsize=12)
    return fig


def figures_digits(out, show=False):
    configure_style(show)
    out = Path(out)
    run = json.loads((out / 'run.json').read_text())
    with np.load(out / 'scientific.npz') as d:
        images = d['X'].reshape(-1, 8, 8)
        y_full, test_idx = d['y'], d['test_indices']
        y, prediction, reference = y_full[test_idx], d['prediction'], d['reference_prediction']
        positions, matrix = d['test_errors'], d['confusion']
    fig, axes = plt.subplots(1, 4, figsize=(6.2, 2), layout='constrained')
    for i, ax in enumerate(axes):
        ax.imshow(images[i], cmap='gray_r', vmin=0, vmax=16, interpolation='nearest')
        ax.set_title(f'Target {y_full[i]}', fontsize=11)
        ax.axis('off')
    fig.suptitle('An 8 × 8 image becomes a vector of 64 features', fontsize=12)
    save_figure(fig, out, 'examples', show)
    save_figure(kernel_cv_curves(pd.read_csv(out / 'cv_results.csv'), run), out, 'cv_kernels', show)
    save_figure(confusion_figure(matrix), out, 'confusion_matrix', show)
    save_figure(confusion_figure(matrix, True), out, 'confusion_off_diagonal', show)

    # Remove only the previous gallery pages so that no stale case remains.
    for pattern in ('errors_full_*.png', 'errors_full_*.pdf', 'errors.png', 'errors.pdf'):
        for path in out.glob(pattern):
            path.unlink()
    if len(positions):
        selection = representative_errors(y, prediction, positions)
        save_figure(gallery(images, y, prediction, selection, test_idx,
                            'Frequent confusions: one example per pair'), out, 'errors', show)
        for page, start in enumerate(range(0, len(positions), 9), 1):
            selected = positions[start:start + 9]
            title = f'Test errors: {start + 1} to {start + len(selected)} of {len(positions)}'
            save_figure(gallery(images, y, prediction, selected, test_idx, title),
                        out, f'errors_full_{page:02d}', show)
    save_figure(comparison_figure(y, prediction, reference), out, 'reference_comparison', show)
    save_figure(divergences_figure(images, y, prediction, reference, test_idx),
                out, 'reference_divergences', show)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    for name, draw in (('linear_svm', figures_linear), ('polynomial_svm', figures_poly),
                       ('digits', figures_digits)):
        draw(args.results_dir / name, show=args.show)
        print(f'Figures {name}: regenerated from the numerical archives only')


if __name__ == '__main__':
    main()
