"""Shared by all experiments: single-threaded BLAS, a parallel map, saving, and averaging.

Import this module before numpy: the thread settings are read when numpy loads."""
import os

for _library in ("OMP", "OPENBLAS", "MKL"):               # one thread per process, one process per core
    os.environ.setdefault(f"{_library}_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def n_arenas(default=40):
    """Number of random arenas: the first command-line argument, or `default`."""
    return int(sys.argv[1]) if len(sys.argv) > 1 else default


def run_jobs(job, args, name):
    """Run job(*a) for every a in `args` on all cores; return the rows in the order of `args`.

    Each job returns a dict (one row), with one entry per trial where a readout is per trial. A row is
    appended to results/<name>.jsonl as soon as it is finished, and a job found there is not run again,
    so an interrupted sweep resumes. Delete the file after a change to the model or to the job."""
    path = RESULTS / f"{name}.jsonl"
    RESULTS.mkdir(exist_ok=True)
    keys = [json.dumps([getattr(x, "name", x) for x in a]) for a in args]                # a world counts as its name
    rows = {r["key"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
    with ProcessPoolExecutor() as pool, path.open("a") as file:
        todo = {pool.submit(job, *a): key for key, a in zip(keys, args) if key not in rows}
        for future in as_completed(todo):
            line = json.dumps(dict(key=todo[future], **future.result()), default=lambda x: x.tolist())
            rows[todo[future]] = json.loads(line)         # the same types whether a row is new or read back
            file.write(line + "\n")
            file.flush()
    return [rows[key] for key in keys]


def mean_sem(rows, key):
    """'mean +- standard error' of a readout, with the arena as the unit.

    Trials in one arena differ only in noise, so they are averaged first, not counted as samples."""
    x = np.array([np.mean(r[key]) for r in rows])
    return f"{x.mean():.3f}+-{x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan:.3f}"


def ratio(rows, hit, among, n_boot=1000, seed=0):
    """'fraction [95% interval] (arenas)': how often `hit` holds among the trials in which `among` holds.

    `hit` and `among` map a row to one boolean per trial. The interval resamples arenas, not trials."""
    arenas = sorted({r["arena"] for r in rows})
    counts = np.zeros((len(arenas), 2))                      # per arena: hits, trials that count
    for r in rows:
        ok = np.asarray(among(r), bool)
        counts[arenas.index(r["arena"])] += (np.asarray(hit(r), bool) & ok).sum(), ok.sum()
    counts = counts[counts[:, 1] > 0]
    if not len(counts):
        return "-"
    draws = counts[np.random.default_rng(seed).integers(len(counts), size=(n_boot, len(counts)))].sum(1)
    low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    return f"{counts[:, 0].sum() / counts[:, 1].sum():.2f} [{low:.2f}, {high:.2f}] ({len(counts)})"
