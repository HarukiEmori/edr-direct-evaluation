#!/usr/bin/env python
"""Run data sets on a local backend and store the results as JSON.

    python scripts/run_simulation.py                         # all data sets, noiseless shot simulation, 500 shots
    python scripts/run_simulation.py --sets strength --reps 2000

Backends: ``sim`` (shots sampled from the exact outcome distributions) and ``exact`` (no sampling).  With
``--reps`` the data set is repeated that many times and the mean and the standard deviation of the estimates
over the repetitions are stored, for the statistics of the estimators.
Output: ``results/<backend>/<set>.json`` and a run record ``results/<backend>/<set>.record.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from edur import provenance, run as R
from edur.design import DATASETS, HARDWARE_SETS, dataset


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(DATASETS), help="names of data sets (see edur.design)")
    ap.add_argument("--backend", default="sim", choices=("sim", "exact"))
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--out", default=None, help="output directory (default results/<backend>)")
    a = ap.parse_args(argv)
    out_dir = a.out or os.path.join(provenance.ROOT, "results", a.backend)
    for i, name in enumerate(a.sets):
        if name not in DATASETS and name not in HARDWARE_SETS:
            raise SystemExit(f"unknown data set {name}")
        started, t0 = provenance.now(), time.time()
        res = R.run_local(dataset(name), shots=a.shots, backend=a.backend, seed=a.seed + i, reps=a.reps, name=name)
        path = os.path.join(out_dir, f"{name}.json")
        R.save(res, path)
        record = dict(task=f"local run of the data set {name}", entry="scripts/run_simulation.py",
                      program=provenance.program_info(), environment=provenance.environment_info(),
                      backend=dict(kind=a.backend, device="local"), parameters=dict(shots=a.shots, reps=a.reps, seed=a.seed + i),
                      points=res["meta"]["n_points"], circuits=res["meta"]["n_circuits"], started=started,
                      finished=provenance.now(), duration_s=round(time.time() - t0, 2), output=provenance.relative(path))
        with open(path.replace(".json", ".record.json"), "w") as f:
            json.dump(record, f, indent=1)
        provenance.show(record)


if __name__ == "__main__":
    main()
