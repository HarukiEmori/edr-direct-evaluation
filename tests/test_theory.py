"""Operator-level checks: definitions, constants, relations."""
import numpy as np
import pytest

from edur import theory as T

RNG = np.random.default_rng(11)


def _random_setting():
    corr = RNG.choice(["opt", "anti", "none"]) if RNG.random() < 0.7 else float(RNG.uniform(-3, 3))
    return T.Setting(alpha=float(RNG.uniform(0, 1)), axis=str(RNG.choice(["x", "y", "z"])),
                     theta_a=float(RNG.uniform(0, 2 * np.pi)), theta_b=float(RNG.uniform(0.1, 3.0)),
                     correction=corr, phi=float(RNG.uniform(-np.pi, np.pi)))


def test_three_evaluations_agree():
    for _ in range(300):
        s = _random_setting()
        h, o, c = T.qrms_heisenberg(s), T.qrms_operators(s), T.qrms_closed_form(s)
        assert np.allclose(h, o, atol=1e-12) and np.allclose(h, c, atol=1e-12)


def test_measurement_operators_are_complete():
    for _ in range(50):
        s = _random_setting()
        ops = T.measurement_operators(s.theta_a, s.gamma, s.phi)
        assert set(ops) == {1, -1}
        assert np.allclose(sum(m.conj().T @ m for m in ops.values()), np.eye(2), atol=1e-12)


def test_disturbance_does_not_depend_on_the_meter():
    s = T.Setting(alpha=0.4, theta_a=0.7, theta_b=1.1, correction="none")
    ref = T.qrms_operators(s)[1]
    for phi in np.linspace(-3, 3, 13):
        assert abs(T.qrms_operators(s.with_(phi=phi))[1] - ref) < 1e-12


@pytest.mark.parametrize("axis,nx", [("x", 1.0), ("y", 0.0), ("z", 0.0)])
def test_constants(axis, nx):
    for alpha in np.linspace(0, 1, 6):
        for tb in np.linspace(0.2, 2.9, 5):
            rho, a, b = T.bloch_state(alpha, axis), T.obs_a(), T.obs_b(tb)
            assert abs(T.c_ab(a, b, rho) - alpha * nx * abs(np.sin(tb))) < 1e-12
            assert abs(T.d_ab(a, b, rho) - abs(np.sin(tb)) * np.sqrt(1 - alpha ** 2 * (1 - nx))) < 1e-9


def test_relations_hold_and_optimal_correction_saturates():
    for _ in range(500):
        s = _random_setting()
        eps2, eta2 = T.qrms_operators(s)
        rho, a, b = s.rho, T.obs_a(), T.obs_b(s.theta_b)
        d = T.d_ab(a, b, rho)
        assert T.relation_lhs("branciard", np.sqrt(eps2), np.sqrt(eta2), T.std(a, rho), T.std(b, rho), d) > -1e-9
        if s.axis == "x":
            assert T.relation_lhs("binary", np.sqrt(eps2), np.sqrt(eta2), 1, 1, d) > -1e-9
    for tb in (np.pi / 2, np.pi / 3, np.pi / 6):
        for ta in np.linspace(0, tb, 7):
            eps2, eta2 = T.qrms_operators(T.Setting(alpha=0.3, theta_a=ta, theta_b=tb))
            assert abs(T.relation_lhs("binary", np.sqrt(eps2), np.sqrt(eta2), 1, 1, np.sin(tb))) < 1e-9


def test_circle_and_boundaries():
    for ta in np.linspace(0, 2 * np.pi, 17):
        for c in ("opt", "anti"):
            assert abs(T.disc_violation(*T.qrms_operators(T.Setting(theta_a=ta, correction=c)))) < 1e-9
    for c in (0.3, 0.8, 1.0):
        for x, y in T.boundary_binary(c):
            lhs = [T.relation_lhs("binary", a, b, 1, 1, c) for a, b in zip(x, y)]
            assert np.allclose(lhs, 0, atol=1e-9)
        x, y = T.boundary_general(c)
        assert np.allclose([T.relation_lhs("branciard", a, b, 1, 1, c) for a, b in zip(x, y)], 0, atol=1e-9)
        x, y = T.boundary_ozawa(c)
        assert np.allclose([T.relation_lhs("ozawa", a, b, 1, 1, c) for a, b in zip(x, y)], 0, atol=1e-9)
