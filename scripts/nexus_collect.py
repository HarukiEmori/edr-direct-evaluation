#!/usr/bin/env python
"""Status of the submitted jobs, download of the finished ones, and evaluation of the data sets.

    python scripts/nexus_collect.py --campaign reimei                       # status and download
    python scripts/nexus_collect.py --campaign reimei --sets hw-core hw-tilted   # also evaluate these sets
    python scripts/nexus_collect.py --campaign reimei --status-only

For every data set whose circuits are all stored, the estimates are written to ``results/<campaign>/<set>.json``
(same layout as the local results) together with a run record.  Requires ``qnx login`` unless ``--offline``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from edur import nexus, provenance, run as R
from edur.design import circuits_of, dataset


def evaluate_set(out_dir: str, name: str) -> dict | None:
    pts = dataset(name)
    counts, missing = nexus.counts_of(out_dir, pts)
    if missing:
        print(f"{name}: {len(missing)} of {len(pts)} points lack results; not evaluated")
        return None
    recs = R.evaluate(pts, counts)
    for rec, p in zip(recs, pts):
        rec["var_terms"] = R.per_shot_variance(p)
    index = nexus._load_index(out_dir)
    job_ids = sorted({index[s.key]["job_id"] for s in circuits_of(pts)})
    jobs = []
    for path in sorted(glob.glob(os.path.join(out_dir, "manifest-*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m["job_id"] in job_ids:
            jobs.append(dict(name=m["job_name"], id=m["job_id"], device=m["device"], shots=m["shots"],
                             programs=m["n_programs"], circuits=m["n_circuits"], submitted=m["submitted"],
                             queued=m.get("queued"), running=m.get("running"), completed=m.get("completed"),
                             cost_hqc=m.get("cost"), commit=m["program"]["commit"], modified=bool(m["program"]["modified"])))
    devices = sorted({j["device"] for j in jobs})
    shots = sorted({int(np.sum(c)) for c in counts.values()})
    meta = dict(name=name, backend="nexus", device=devices[0] if len(devices) == 1 else devices, shots=shots[0] if len(shots) == 1 else shots,
                n_points=len(pts), n_circuits=len(counts), created=provenance.now(), jobs=jobs, versions=R.versions())
    res = dict(meta=meta, counts={k: np.asarray(v).tolist() for k, v in counts.items()}, points=recs)
    path = os.path.join(out_dir, f"{name}.json")
    R.save(res, path)
    record = dict(task=f"evaluation of the data set {name}", entry="scripts/nexus_collect.py",
                  program=provenance.program_info(), environment=provenance.environment_info(),
                  backend=dict(kind="Quantinuum Nexus", device=meta["device"]), jobs=jobs, output=provenance.relative(path),
                  evaluated=provenance.now())
    with open(path.replace(".json", ".record.json"), "w") as f:
        json.dump(record, f, indent=1)
    provenance.show(record)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True, help="sub-directory of results/")
    ap.add_argument("--sets", nargs="*", default=[])
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--offline", action="store_true", help="do not contact Nexus; evaluate what is stored")
    a = ap.parse_args(argv)
    out_dir = os.path.join(provenance.ROOT, "results", a.campaign)
    if not a.offline:
        rows = nexus.status(out_dir) if a.status_only else nexus.collect(out_dir)
        for r in rows:
            print(", ".join(f"{k}={v}" for k, v in r.items()))
    for name in a.sets:
        evaluate_set(out_dir, name)


if __name__ == "__main__":
    main()
