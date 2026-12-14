"""Circuits: the infinite-shot value of every estimator equals the operator definition."""
import numpy as np
import pytest

from edur import circuits as C, estimators as Es, theory as T
from edur.design import Point, circuits_of, dataset

RNG = np.random.default_rng(5)


def _cases(n):
    out = []
    for _ in range(n):
        corr = RNG.choice(["opt", "anti", "none"]) if RNG.random() < 0.7 else float(RNG.uniform(-3, 3))
        out.append(dict(alpha=float(RNG.choice([0.0, 0.5, 1.0, RNG.uniform(0, 1)])), axis=str(RNG.choice(["x", "y", "z"])),
                        theta_a=float(RNG.uniform(0, 2 * np.pi)), theta_b=float(RNG.uniform(0.1, 3.0)), correction=corr,
                        phi=float(RNG.choice([0.0, RNG.uniform(-np.pi, np.pi)])), theta_w=float(RNG.uniform(0.05, 1.45))))
    return out


@pytest.mark.parametrize("method", C.METHODS)
@pytest.mark.parametrize("quantity", C.QUANTITIES)
def test_estimator_is_exact_at_any_coupling(method, quantity):
    for kw in _cases(25):
        tw = None if method == "tsm" else kw["theta_w"]
        p = Point(method, quantity, kw["alpha"], kw["axis"], kw["theta_a"], kw["theta_b"], kw["correction"], kw["phi"], tw)
        val = Es.exact_value(p.specs, C.exact_distribution, p.mean_o)
        assert abs(val - p.exact) < 1e-8
        eps2, eta2 = T.qrms_heisenberg(p.setting)
        assert abs(p.exact - (eps2 if quantity == "err" else eta2)) < 1e-10


def test_native_circuits_reproduce_the_distributions():
    for kw in _cases(6):
        for method in C.METHODS:
            for q in C.QUANTITIES:
                tw = None if method == "tsm" else kw["theta_w"]
                p = Point(method, q, kw["alpha"], kw["axis"], kw["theta_a"], kw["theta_b"], kw["correction"], kw["phi"], tw)
                for spec in p.specs:
                    assert np.allclose(C.exact_distribution(spec), C.exact_distribution(spec, True), atol=1e-12)
                    counts = C.gate_counts(spec)
                    assert counts["n2"] <= 4


def test_native_angles_are_reduced():
    from pytket import OpType

    for name in ("hw-core", "hw-weak", "hw-states", "hw-tilted", "hw-pure", "hw-pure-anti", "hw-half", "hw-arcs",
                 "hw-states-half"):
        for spec in circuits_of(dataset(name)):
            for cmd in C.native_circuit(spec).get_commands():
                if cmd.op.type == OpType.ZZPhase:
                    assert 0.0 < float(cmd.op.params[0]) <= 0.5 + 1e-12
                elif cmd.op.type == OpType.PhasedX:
                    assert 0.0 <= float(cmd.op.params[0]) <= 1.0 + 1e-12
            assert np.allclose(C.exact_distribution(spec), C.exact_distribution(spec, True), atol=1e-12)


def test_number_of_circuits_per_method():
    kw = dict(alpha=0.5, axis="x", theta_a=0.4, theta_b=1.2, correction="opt", phi=0.0)
    for method, n in C.N_CIRCUITS.items():
        tw = None if method == "tsm" else 0.3
        assert len(Point(method, "err", theta_w=tw, **kw).specs) == n


def test_shared_circuits():
    # the circuits of the error depend neither on B nor on the correction; the eigenstate circuits not on the state
    a = Point("pdm", "err", 0.5, "x", 0.4, 1.2, "opt", 0.0, 0.3).specs[0]
    b = Point("pdm", "err", 0.5, "x", 0.4, 0.7, "anti", 0.0, 0.3).specs[0]
    assert a.key == b.key
    e1 = Point("tsm", "dist", 0.0, "x", 0.4, 1.2, "opt").specs[2]
    e2 = Point("tsm", "dist", 1.0, "z", 0.4, 1.2, "opt").specs[2]
    assert e1.key == e2.key
    # the disturbance circuits do not depend on the meter angle
    d1 = Point("wmm", "dist", 0.0, "x", 0.4, 1.2, "opt", 0.0, 0.3).specs[0]
    d2 = Point("wmm", "dist", 0.0, "x", 0.4, 1.2, "opt", 0.9, 0.3).specs[0]
    assert d1.key == d2.key


def test_state_verification_circuits():
    for alpha, axis in ((0.0, "x"), (1.0, "x"), (0.5, "y"), (0.5, "z"), (0.3, "x")):
        for basis in ("x", "y", "z"):
            p = Point("tomo", basis, alpha=alpha, axis=axis)
            val = Es.exact_value(p.specs, C.exact_distribution)
            assert abs(val - (alpha if basis == axis else 0.0)) < 1e-9
            assert abs(val - np.trace({"x": T.X, "y": T.Y, "z": T.Z}[basis] @ T.bloch_state(alpha, axis)).real) < 1e-9
            assert np.allclose(C.exact_distribution(p.specs[0]), C.exact_distribution(p.specs[0], True), atol=1e-12)


def test_datasets_build():
    for name in ("circle", "circle-weak", "tilted", "strength", "hw-core", "hw-tilted", "hw-weak", "hw-pure",
                 "hw-states", "hw-pure-anti", "hw-half", "hw-arcs", "hw-states-half"):
        pts = dataset(name)
        assert pts and len({p.id for p in pts}) == len(pts)
        assert circuits_of(pts)


def test_hardware_sets_share_circuits():
    keys = lambda name: {s.key for s in circuits_of(dataset(name))}
    # the anti-optimal correction changes the disturbance circuits only; the eigenstate circuits do not depend on the state
    new = keys("hw-pure-anti") - keys("hw-pure") - keys("hw-core")
    assert len(new) == 20 and all(k.split("|")[1] == "dist" and k.split("|")[2] != "eig" for k in new)
    assert len(keys("hw-half") - keys("hw-core")) == 60
    assert keys("hw-tilted") <= keys("hw-arcs")
    for name in ("hw-pure-anti", "hw-half", "hw-arcs"):          # every point reproduces its exact value
        for p in dataset(name):
            assert abs(Es.exact_value(p.specs, C.exact_distribution, p.mean_o) - p.exact) < 1e-9


def test_arcs_attain_the_bound_for_dichotomic_observables():
    def gap(p):
        eps2, eta2 = T.qrms_closed_form(p.setting)
        et, nt = eps2 * (1 - eps2 / 4), eta2 * (1 - eta2 / 4)
        lhs = et + nt + 2 * np.sqrt(max(et, 0.0) * max(nt, 0.0)) * abs(np.cos(p.theta_b))
        return lhs - np.sin(p.theta_b) ** 2

    pts = dataset("hw-arcs")
    assert len({(round(p.theta_a, 9), p.correction) for p in pts}) == 12
    assert max(abs(gap(p)) for p in pts) < 1e-12
    for ta in (np.pi / 2, 2 * np.pi / 3, 1.6 * np.pi):        # outside the arcs the measurement is not optimal
        for corr in ("opt", "anti"):
            assert gap(Point("pdm", "err", 0.0, "x", ta, np.pi / 3, corr, 0.0, np.pi / 4)) > 1e-2
