"""Execution of data sets on local backends and evaluation of the estimators.

Backends
--------
``exact``   outcome distributions from the circuit unitaries (no sampling; estimates are the infinite-shot values)
``sim``     shots sampled from the exact distributions (noiseless shot simulation)

Results of all backends, including the Quantinuum Nexus backend of :mod:`edur.nexus`, have the same
layout (a dictionary that is stored as JSON):

``meta``     name, backend, shots, seed, versions, provenance
``counts``   {circuit key: counts with the shape of the outcome distribution}
``points``   one record per data point: settings, exact value, estimate, standard error
``reps``     optional {point id: estimates of independent repetitions} (local backends, on request)
"""
from __future__ import annotations

import datetime as _dt
import json
import os

import numpy as np

from . import estimators as Es
from .circuits import exact_distribution
from .design import circuits_of

__all__ = ["run_local", "evaluate", "save", "load", "per_shot_variance", "versions"]


def versions() -> dict:
    import platform

    import pytket

    return dict(python=platform.python_version(), numpy=np.__version__, pytket=pytket.__version__)


def per_shot_variance(point, dist=exact_distribution) -> list:
    """[w_k^2 Var(f_k)] of the circuits of a point; Var(estimate) = sum_k of these / (shots of circuit k)."""
    return Es.exact_variance_terms(point.specs, dist, point.mean_o)


def evaluate(points: list, counts: dict) -> list:
    """Records of the points with estimates and standard errors from ``counts``."""
    out = []
    for p in points:
        est, se = Es.estimate_from_counts(p.specs, counts, p.mean_o)
        rec = p.as_dict()
        rec.update(exact=p.exact, estimate=est, se=se, n_circuits=len(p.specs),
                   shots=[int(np.sum(counts[s.key])) for s in p.specs])
        out.append(rec)
    return out


def run_local(points: list, shots: int, backend: str = "sim", seed: int = 0, reps: int = 0, name: str = "",
              keep_reps: bool = False) -> dict:
    """Run the points on a local backend.

    Every distinct circuit is executed once with ``shots`` shots; points that share a circuit share its counts.
    With ``reps > 0`` the whole data set is repeated ``reps`` more times with independent samples; the mean and
    the standard deviation of the estimates over the repetitions are stored in the records (``rep_mean``,
    ``rep_sd``), and with ``keep_reps`` all estimates are returned in ``reps``.
    """
    if backend not in ("exact", "sim"):
        raise ValueError(backend)
    dist = exact_distribution
    specs = circuits_of(points)
    meta = dict(name=name, backend=backend, shots=shots, seed=seed, n_points=len(points), n_circuits=len(specs),
                created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), versions=versions())
    if backend == "exact":
        counts = {s.key: dist(s) for s in specs}
        recs = []
        for p in points:
            rec = p.as_dict()
            rec.update(exact=p.exact, estimate=Es.exact_value(p.specs, dist, p.mean_o), se=0.0,
                       n_circuits=len(p.specs), var_terms=per_shot_variance(p, dist))
            recs.append(rec)
        return dict(meta=meta, counts={k: np.asarray(v).tolist() for k, v in counts.items()}, points=recs)
    rng = np.random.default_rng(seed)
    counts = {s.key: Es.sample_counts(dist(s), shots, rng) for s in specs}
    recs = evaluate(points, counts)
    for rec, p in zip(recs, points):
        rec["var_terms"] = per_shot_variance(p)
    res = dict(meta=meta, counts={k: v.tolist() for k, v in counts.items()}, points=recs)
    if reps:
        est = {p.id: [] for p in points}
        for _ in range(reps):
            c = {s.key: Es.sample_counts(dist(s), shots, rng) for s in specs}
            for p in points:
                est[p.id].append(Es.estimate_from_counts(p.specs, c, p.mean_o)[0])
        for rec, p in zip(recs, points):
            e = np.asarray(est[p.id])
            rec.update(rep_mean=float(e.mean()), rep_sd=float(e.std(ddof=1)))
        if keep_reps:
            res["reps"] = est
        meta["reps"] = reps
    return res


def save(res: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
