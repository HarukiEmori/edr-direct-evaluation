#!/usr/bin/env python
"""Checks of the formulas used in the paper.  Every check prints PASS or FAIL.

    python scripts/verify_theory.py

The checks compare (1) the three evaluations of the qrms error and disturbance (Heisenberg operators,
measurement operators, closed forms), (2) the infinite-shot values of the estimators of the three methods,
computed from the exact outcome distributions of the circuits, with the operator definitions, (3) the
constants C_AB and D_AB and the error-disturbance relations on the model, (4) the variance formulas of the
estimators, and (5) the general finite-strength identities for random instruments.
"""
from __future__ import annotations

import sys

import numpy as np

from edur import circuits as C, estimators as Es, theory as T
from edur.design import Point

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILED.append(name)


def random_setting(rng) -> T.Setting:
    corr = rng.choice(["opt", "anti", "none"]) if rng.random() < 0.7 else float(rng.uniform(-3, 3))
    return T.Setting(alpha=float(rng.uniform(0, 1)), axis=str(rng.choice(["x", "y", "z"])),
                     theta_a=float(rng.uniform(0, 2 * np.pi)), theta_b=float(rng.uniform(0.1, np.pi - 0.1)),
                     correction=corr, phi=float(rng.uniform(-np.pi, np.pi)))


def main() -> int:
    rng = np.random.default_rng(20261119)

    # 1. definitions
    worst = 0.0
    for _ in range(2000):
        s = random_setting(rng)
        h, o, c = T.qrms_heisenberg(s), T.qrms_operators(s), T.qrms_closed_form(s)
        worst = max(worst, np.abs(np.subtract(h, o)).max(), np.abs(np.subtract(h, c)).max())
    check("qrms error and disturbance: Heisenberg operators = measurement operators = closed forms", worst < 1e-12,
          f"max difference {worst:.1e}")

    # 2. estimators at infinite shots
    worst = {}
    for _ in range(150):
        s = random_setting(rng)
        tw = float(rng.uniform(0.05, 1.45))
        eps2, eta2 = T.qrms_operators(s)
        for method in C.METHODS:
            for q, target in (("err", eps2), ("dist", eta2)):
                p = Point(method, q, s.alpha, s.axis, s.theta_a, s.theta_b, s.correction, s.phi,
                          None if method == "tsm" else tw)
                val = Es.exact_value(p.specs, C.exact_distribution, p.mean_o)
                worst[method] = max(worst.get(method, 0.0), abs(val - target))
    for method, w in worst.items():
        check(f"estimator of the {method.upper()} equals the definition at any coupling strength (random states, "
              f"angles, corrections, meter angles)", w < 1e-8, f"max difference {w:.1e}")

    # native circuits
    worst = 0.0
    for _ in range(40):
        s = random_setting(rng)
        for method in C.METHODS:
            for q in ("err", "dist"):
                p = Point(method, q, s.alpha, s.axis, s.theta_a, s.theta_b, s.correction, s.phi,
                          None if method == "tsm" else 0.3)
                for spec in p.specs:
                    worst = max(worst, np.abs(C.exact_distribution(spec) - C.exact_distribution(spec, True)).max())
    check("circuits in native gates (PhasedX, Rz, ZZPhase) give the same outcome distributions", worst < 1e-12,
          f"max difference {worst:.1e}")

    # 3. constants and relations
    ok, ok_d = True, True
    for axis in "xyz":
        for alpha in np.linspace(0, 1, 6):
            for tb in np.linspace(0.2, np.pi - 0.2, 5):
                rho, a, b = T.bloch_state(alpha, axis), T.obs_a(), T.obs_b(tb)
                nx = 1.0 if axis == "x" else 0.0
                ok &= abs(T.c_ab(a, b, rho) - alpha * nx * abs(np.sin(tb))) < 1e-12
                ok_d &= abs(T.d_ab(a, b, rho) - abs(np.sin(tb)) * np.sqrt(1 - alpha ** 2 * (1 - nx))) < 1e-9
    check("C_AB = alpha n_x |sin theta_B|", ok)
    check("D_AB = |sin theta_B| sqrt(1 - alpha^2 (1 - n_x^2))", ok_d)
    worst_bin, worst_gen, sat = 0.0, 0.0, 0.0
    for _ in range(4000):
        s = random_setting(rng)
        eps2, eta2 = T.qrms_operators(s)
        rho, a, b = s.rho, T.obs_a(), T.obs_b(s.theta_b)
        d = T.d_ab(a, b, rho)
        gen = T.relation_lhs("branciard", np.sqrt(eps2), np.sqrt(eta2), T.std(a, rho), T.std(b, rho), d)
        worst_gen = min(worst_gen, gen)
        if s.axis == "x":                      # zero means: the dichotomic relation applies
            worst_bin = min(worst_bin, T.relation_lhs("binary", np.sqrt(eps2), np.sqrt(eta2), 1.0, 1.0, d))
    check("mixed-state relation with D_AB holds for the model (all states, corrections, meter angles)", worst_gen > -1e-9,
          f"min lhs - rhs {worst_gen:.1e}")
    check("dichotomic mixed-state relation with D_AB holds for the model (states with zero means)", worst_bin > -1e-9,
          f"min lhs - rhs {worst_bin:.1e}")
    for alpha in (0.0, 0.3, 1.0):
        for tb in (np.pi / 2, np.pi / 3, np.pi / 6):
            for ta in np.linspace(0, tb, 9):
                s = T.Setting(alpha=alpha, theta_a=ta, theta_b=tb, correction="opt")
                eps2, eta2 = T.qrms_operators(s)
                sat = max(sat, abs(T.relation_lhs("binary", np.sqrt(eps2), np.sqrt(eta2), 1, 1, np.sin(tb))))
    check("optimal correction saturates the dichotomic relation for 0 <= theta_A <= theta_B and every alpha", sat < 1e-9,
          f"max |lhs - rhs| {sat:.1e}")
    disc = max(abs(T.disc_violation(*T.qrms_operators(T.Setting(alpha=a, theta_a=ta, correction=c))))
               for a in (0, 0.5, 1) for ta in np.linspace(0, 2 * np.pi, 25) for c in ("opt", "anti"))
    check("theta_B = pi/2: optimal and anti-optimal corrections lie on the circle (eps^2-2)^2 + (eta^2-2)^2 = 4", disc < 1e-9)
    md = max(abs(T.mean_disturbance(T.Setting(alpha=a, theta_a=ta, theta_b=tb, correction=c)))
             for a in (0, 0.5, 1) for ta in np.linspace(0, 6, 13) for tb in (0.5, 1.0, np.pi / 2) for c in ("opt", "anti", "none"))
    check("mean disturbance vanishes for the x-polarized states", md < 1e-12)

    # 4. variance formulas
    w_wmm = w_pdm = w_tsm = 0.0
    for _ in range(300):
        s = random_setting(rng)
        tw = float(rng.uniform(0.05, 1.45))
        s2 = np.sin(2 * tw) ** 2
        for q, x in zip(("err", "dist"), T.qrms_operators(s)):
            v = Es.exact_variance_terms(Point("wmm", q, s.alpha, s.axis, s.theta_a, s.theta_b, s.correction, s.phi, tw).specs,
                                        C.exact_distribution)[0]
            w_wmm = max(w_wmm, abs(v - (4 / s2 - (2 - x) ** 2)) / (4 / s2))
            v = Es.exact_variance_terms(Point("pdm", q, s.alpha, s.axis, s.theta_a, s.theta_b, s.correction, s.phi, tw).specs,
                                        C.exact_distribution)[0]
            w_pdm = max(w_pdm, abs(v - (4 * x / s2 - x ** 2)) / (4 / s2))
        sx = s.with_(axis="x", phi=float(rng.uniform(-1.5, 1.5)))
        for q, x in zip(("err", "dist"), T.qrms_operators(sx)):
            p = Point("tsm", q, sx.alpha, "x", sx.theta_a, sx.theta_b, sx.correction, sx.phi)
            w_tsm = max(w_tsm, abs(sum(Es.exact_variance_terms(p.specs, C.exact_distribution)) - (2 + 4 * x - x ** 2)))
    check("variance per shot of the WMM estimator = 4/sin^2(2 theta_W) - (2 - x)^2", w_wmm < 1e-7, f"relative {w_wmm:.1e}")
    check("variance per shot of the PDM estimator = 4x/sin^2(2 theta_W) - x^2", w_pdm < 1e-7, f"relative {w_pdm:.1e}")
    check("variance of the TSM estimator (equal shots per circuit, x-polarized states) = 2 + 4x - x^2", w_tsm < 1e-7,
          f"{w_tsm:.1e}")

    # 5. general identities for random instruments
    def random_instrument(dim, n_out, rng):
        g = rng.normal(size=(dim * n_out, dim)) + 1j * rng.normal(size=(dim * n_out, dim))
        v, _ = np.linalg.qr(g)                       # isometry: sum_k M_k^dag M_k = 1
        return [v[k * dim:(k + 1) * dim, :] for k in range(n_out)]

    def random_state(dim, rng):
        g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = g @ g.conj().T
        return rho / np.trace(rho).real

    def random_dichotomic(dim, rng):
        g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        u, _ = np.linalg.qr(g)
        signs = rng.choice([1.0, -1.0], size=dim)
        if abs(signs.sum()) == dim:
            signs[0] *= -1
        return (u * signs) @ u.conj().T

    def expm_h(b, t):                                # exp(i t B) for Hermitian B
        w, v = np.linalg.eigh(b)
        return (v * np.exp(1j * t * w)) @ v.conj().T

    w_dist = w_err = w_wm = 0.0
    for _ in range(300):
        dim = int(rng.choice([2, 3, 4]))
        rho, b = random_state(dim, rng), random_dichotomic(dim, rng)
        tw = float(rng.uniform(0.05, 1.5))
        ms = random_instrument(dim, int(rng.choice([2, 3, 4])), rng)
        eta2 = sum(np.trace((m @ b - b @ m) @ rho @ (m @ b - b @ m).conj().T).real for m in ms)
        # probe off-diagonal element: X_out = Re sum_k Tr[M_k(theta) rho M_k(-theta)^dag]
        x_out = sum(np.trace(expm_h(b, tw) @ m @ expm_h(b, -tw) @ rho @ (expm_h(b, -tw) @ m @ expm_h(b, tw)).conj().T)
                    for m in ms).real
        w_dist = max(w_dist, abs((1 - x_out) - 0.5 * np.sin(2 * tw) ** 2 * eta2))
        # error: two outcomes +1, -1 (group the Kraus operators into two outcomes)
        ms2 = random_instrument(dim, 4, rng)
        outcome = [1, 1, -1, -1]
        a = random_dichotomic(dim, rng)
        eps2 = sum(np.trace(m @ (a - x * np.eye(dim)) @ rho @ (a - x * np.eye(dim)) @ m.conj().T).real
                   for m, x in zip(ms2, outcome))
        rt = expm_h(a, -tw) @ rho @ expm_h(a, -tw)
        x_out = sum(np.exp(2j * tw * x) * np.trace(m @ rt @ m.conj().T) for m, x in zip(ms2, outcome)).real
        w_err = max(w_err, abs((1 - x_out) - 0.5 * np.sin(2 * tw) ** 2 * eps2))
        # weak measurement of the observable: sum_x (x / sin 2theta) K_x rho K_x^dag = {A, rho} / 2
        c_, s_ = np.cos(tw), np.sin(tw)
        acc = sum(x * (c_ * np.eye(dim) + x * s_ * a) @ rho @ (c_ * np.eye(dim) + x * s_ * a) / 2 for x in (1, -1))
        w_wm = max(w_wm, np.abs(acc / np.sin(2 * tw) - (a @ rho + rho @ a) / 2).max())
    check("exact finite-strength identity of the PDM for the disturbance (random instruments, dimensions 2-4)",
          w_dist < 1e-9, f"{w_dist:.1e}")
    check("exact finite-strength identity of the PDM for the error (random two-outcome instruments, dimensions 2-4)",
          w_err < 1e-9, f"{w_err:.1e}")
    check("weak measurement of a dichotomic observable with rescaled outcomes gives the anticommutator at any strength",
          w_wm < 1e-9, f"{w_wm:.1e}")

    print(f"\n{'ALL CHECKS PASSED' if not FAILED else str(len(FAILED)) + ' CHECK(S) FAILED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
