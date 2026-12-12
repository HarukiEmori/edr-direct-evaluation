"""Sampling: estimates scatter around the exact values with the predicted variance."""
import numpy as np

from edur import circuits as C, estimators as Es, run as R
from edur.design import Point, strength


def test_shot_simulation_is_unbiased_with_the_predicted_variance():
    pts = strength(theta_as=(np.pi / 4,), theta_ws=(0.3, np.pi / 4), methods=("wmm", "wmmp", "pdm"))
    pts += [Point("tsm", q, theta_a=np.pi / 4) for q in ("err", "dist")]
    shots, reps = 400, 1500
    res = R.run_local(pts, shots=shots, backend="sim", seed=3, reps=reps, keep_reps=True)
    for p, rec in zip(pts, res["points"]):
        est = np.array(res["reps"][p.id])
        var = sum(rec["var_terms"]) / shots
        assert abs(est.mean() - p.exact) < 5 * np.sqrt(var / reps)
        assert abs(est.var() / var - 1) < 0.15
        assert abs(rec["estimate"] - p.exact) < 6 * np.sqrt(var)


def test_standard_error_from_counts_matches_the_scatter():
    p = Point("pdm", "dist", theta_a=0.3, theta_w=0.3)
    rng = np.random.default_rng(0)
    ests, ses = [], []
    for _ in range(600):
        counts = {s.key: Es.sample_counts(C.exact_distribution(s), 500, rng) for s in p.specs}
        e, se = Es.estimate_from_counts(p.specs, counts)
        ests.append(e)
        ses.append(se)
    assert abs(np.mean(ses) / np.std(ests) - 1) < 0.1


def test_blocks():
    p = Point("wmm", "err", theta_a=0.8, theta_w=0.5)
    rng = np.random.default_rng(1)
    spec = p.specs[0]
    prob = C.exact_distribution(spec).ravel()
    idx = rng.choice(4, size=1000, p=prob)
    table = np.stack([idx >> 1, idx & 1], axis=1)
    blocks = Es.estimate_blocks(p.specs, {spec.key: table}, 10)
    whole = Es.estimate_from_counts(p.specs, {spec.key: Es.counts_from_shots(spec, table)})[0]
    assert len(blocks) == 10 and abs(blocks.mean() - whole) < 1e-9
