"""Shared by all experiments: single-threaded BLAS, a parallel map, saving, and averaging.

Import this module before numpy: the thread settings are read when numpy loads."""
import os

for _library in ("OMP", "OPENBLAS", "MKL"):               # one thread per process, one process per core
    os.environ.setdefault(f"{_library}_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def n_arenas(default=40):
    """Number of random arenas: the first command-line argument, or `default`."""
    return int(sys.argv[1]) if len(sys.argv) > 1 else default


def run_jobs(job, args, name):
    """Run job(*a) for every a in `args` on all cores; save the rows as results/<name>.json.

    Each job returns a dict (one row), with one entry per trial where a readout is per trial."""
    with ProcessPoolExecutor() as pool:
        rows = [f.result() for f in [pool.submit(job, *a) for a in args]]        # in the order of `args`
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, default=lambda x: x.tolist()))  # arrays -> lists
    return rows


def mean_sem(rows, key):
    """'mean +- standard error' of a readout, with the arena as the unit.

    Trials in one arena differ only in noise, so they are averaged first, not counted as samples."""
    x = np.array([np.mean(r[key]) for r in rows])
    return f"{x.mean():.3f}+-{x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan:.3f}"
