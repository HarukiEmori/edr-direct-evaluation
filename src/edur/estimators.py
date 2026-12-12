"""Estimators of the squared qrms error and disturbance for dichotomic observables.

All estimators are exact at any coupling strength ``theta_w``: evaluated with the exact outcome
distributions of the circuits they reproduce the operator definitions (see ``tests``).

Notation: a measured bit 0 is the value +1 and a bit 1 the value -1.  ``o`` is the value of the
meter (error) or of the final measurement of B (disturbance); ``x`` is the value of the weak
probe read out in the X basis.

* TSM    ``2 + <o>_rho + <o>_{O rho O} - 2 (1 + <O>_rho) <o>_{O = +1}``
* WMM    ``2 - 2 <x o> / sin(2 theta_w)``
* WMMP   ``4 [ <x 1(o = -1)>_{v = +1} + <x 1(o = +1)>_{v = -1} ] / sin(2 theta_w)``
* PDM    ``(1 - <x>) / (sin^2(2 theta_w) / 2)``
* TOMO   ``<o>`` (expectation value of a Pauli observable in the prepared state)

Each estimator is a linear combination ``c0 + sum_k w_k mean(f_k)`` of sample means of functions
``f_k`` of the outcomes of circuit ``k``.  The same representation gives the estimate from counts,
its standard error, the exact variance per shot, and the estimates of blocks of shots.
"""
from __future__ import annotations

import numpy as np

from .circuits import CircuitSpec

__all__ = ["terms", "exact_value", "exact_variance_terms", "estimate_from_counts", "estimate_blocks",
           "counts_from_shots", "sample_counts"]

_SIGN = np.array([1.0, -1.0])


def _f_values(spec: CircuitSpec) -> np.ndarray:
    """Values of the function f over the outcomes of the circuit, same shape as its distribution."""
    if spec.method in ("tsm", "pdm", "tomo"):
        return _SIGN.copy()                                   # o or x
    xo = np.multiply.outer(_SIGN, _SIGN)                      # axes: probe, o
    if spec.method == "wmm":
        return xo
    out = np.zeros((2, 2))
    col = 1 if spec.role == "+" else 0                        # v = +1 pairs with o = -1 (bit 1) and vice versa
    out[:, col] = _SIGN
    return out


def terms(specs: list, mean_o: float = 0.0) -> tuple:
    """(c0, [(spec, weight, f values), ...]) of the estimator built from the circuits ``specs``.

    ``mean_o`` is <O>_rho of the evaluated observable (A for the error, B for the disturbance); it enters only
    the weight of the eigenstate circuit of the TSM.
    """
    method = specs[0].method
    if method == "tomo":
        return 0.0, [(specs[0], 1.0, _f_values(specs[0]))]
    if method == "tsm":
        by_role = {s.role: s for s in specs}
        w = {"rho": 1.0, "orho": 1.0, "eig": -2.0 * (1.0 + mean_o)}
        return 2.0, [(by_role[r], w[r], _f_values(by_role[r])) for r in ("rho", "orho", "eig")]
    s2 = np.sin(2 * specs[0].theta_w)
    if method == "wmm":
        return 2.0, [(specs[0], -2.0 / s2, _f_values(specs[0]))]
    if method == "wmmp":
        return 0.0, [(s, 4.0 / s2, _f_values(s)) for s in specs]
    if method == "pdm":
        return 2.0 / s2 ** 2, [(specs[0], -2.0 / s2 ** 2, _f_values(specs[0]))]
    raise ValueError(method)


def exact_value(specs: list, dist, mean_o: float = 0.0) -> float:
    """Value of the estimator in the limit of infinitely many shots; ``dist(spec)`` is the outcome distribution."""
    c0, ts = terms(specs, mean_o)
    return float(c0 + sum(w * np.sum(f * dist(s)) for s, w, f in ts))


def exact_variance_terms(specs: list, dist, mean_o: float = 0.0) -> list:
    """[w_k^2 Var(f_k)] per circuit: the variance of the estimate is sum_k of these divided by the shots of circuit k."""
    _, ts = terms(specs, mean_o)
    out = []
    for s, w, f in ts:
        p = dist(s)
        mean = np.sum(f * p)
        out.append(float(w ** 2 * (np.sum(f ** 2 * p) - mean ** 2)))
    return out


def estimate_from_counts(specs: list, counts: dict, mean_o: float = 0.0) -> tuple:
    """(estimate, standard error) from ``counts[spec.key]`` = array of counts with the shape of the distribution."""
    c0, ts = terms(specs, mean_o)
    est, var = c0, 0.0
    for s, w, f in ts:
        n = np.asarray(counts[s.key], dtype=float)
        tot = n.sum()
        mean = np.sum(f * n) / tot
        second = np.sum(f ** 2 * n) / tot
        est += w * mean
        var += w ** 2 * (second - mean ** 2) / max(tot - 1, 1)
    return float(est), float(np.sqrt(max(var, 0.0)))


def counts_from_shots(spec: CircuitSpec, shots: np.ndarray) -> np.ndarray:
    """Counts with the shape of the distribution from a (n_shots, n_bits) table of measured bits."""
    shots = np.asarray(shots, dtype=np.int64).reshape(len(shots), -1)
    nb = shots.shape[1]
    idx = shots @ (1 << np.arange(nb - 1, -1, -1))
    return np.bincount(idx, minlength=2 ** nb).reshape((2,) * nb)


def estimate_blocks(specs: list, shots: dict, n_blocks: int, mean_o: float = 0.0) -> np.ndarray:
    """Estimates from ``n_blocks`` consecutive blocks of the shot tables ``shots[spec.key]`` (independent repetitions)."""
    out = []
    for b in range(n_blocks):
        counts = {}
        for s in specs:
            table = np.asarray(shots[s.key])
            per = len(table) // n_blocks
            counts[s.key] = counts_from_shots(s, table[b * per:(b + 1) * per])
        out.append(estimate_from_counts(specs, counts, mean_o)[0])
    return np.array(out)


def sample_counts(p: np.ndarray, n_shots: int, rng: np.random.Generator) -> np.ndarray:
    """Multinomial counts with the shape of the distribution ``p``."""
    flat = np.clip(np.asarray(p, dtype=float).ravel(), 0, None)
    return rng.multinomial(n_shots, flat / flat.sum()).reshape(np.shape(p))
