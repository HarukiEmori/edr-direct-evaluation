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


def test_printed_numbers_are_rounded_half_up():
    """The numbers of the paper are rounded half up in decimal arithmetic, also on a rounding boundary."""
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "paper_numbers.py")
    spec = importlib.util.spec_from_file_location("paper_numbers", path)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    # means of sixteen estimates that are multiples of 2/500: multiples of 1/4000, so that half of them end in 5
    assert P.fx(sum([0.004] * 2) / 16) == "0.001"                 # 1/2000 = 0.0005
    assert P.fx(0.0004999999999999449) == "0.001" and P.fx(0.01849999999999996) == "0.019"
    assert P.fx(0.03750000000000009) == "0.038" and P.fx(0.0314577707837884) == "0.031"
    assert P.fx(0.0004999) == "0.000" and P.fx(-0.0005) == "-0.001"
    assert [P.fx(v, 0) for v in (0.5, 1.5, 2.5, 12.5)] == ["1", "2", "3", "13"]
    assert P.fx(0.125, 2) == "0.13" and P.fx(1.25, 1) == "1.3" and P.fx(0.068, 3, sign=True) == "+0.068"
    assert P.pm(0.0005, 0.0165) == r"0.001\pm0.017"
    assert P.sig2(2849.999) == 2800.0 and P.sig2(2850.0) == 2900.0 and P.sig2(0.00125) == 0.0013
    assert P.sci(11449.0) == r"1.1\times10^{4}" and P.sci(0.0012) == r"1.2\times10^{-3}"
