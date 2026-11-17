"""Shared helpers: plot bounds, environment versions and result archives."""
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np


def bounds(X):
    """Bounding box of the data, enlarged by 5 % on each side."""
    lo, hi = X.min(axis=0), X.max(axis=0)
    margin = (hi - lo) * 0.05
    return lo - margin, hi + margin


def versions():
    """Python and package versions used for a run."""
    packages = ('numpy', 'scipy', 'scikit-learn', 'matplotlib', 'pandas')
    return {'python': platform.python_version(), **{p: version(p) for p in packages}}


def save_results(out, run, **arrays):
    """Write the numerical arrays (npz) and the run description (json)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'scientific.npz', **arrays)
    (out / 'run.json').write_text(json.dumps(
        run, indent=2, ensure_ascii=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
    ) + '\n')
