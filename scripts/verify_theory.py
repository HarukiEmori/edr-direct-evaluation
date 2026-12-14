#!/usr/bin/env python
"""Checks of the formulas used in the paper.  Every check prints PASS or FAIL.

    python scripts/verify_theory.py

The checks compare (1) the three evaluations of the qrms error and disturbance (Heisenberg operators,
measurement operators, closed forms), (2) the infinite-shot values of the estimators of the three methods,
computed from the exact outcome distributions of the circuits, with the operator definitions, (3) the
constants C_AB and D_AB and the error-disturbance relations on the model, (4) the variance formulas of the
estimators, (5) the general finite-strength identities for random instruments, and (6) the optimal and the
anti-optimal correction, the distance from the boundary of the dichotomic relation, the weak joint distribution of
the model, the effect of an asymmetric readout error, the relations governed by C_AB on the exact pairs, and the
uncertainty of a root-mean-square error.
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

    # weak joint distribution nu(u, v) = Tr[sum_k M_k^dag P(u) M_k P(v) rho] of B after and before a measurement, for a
    # general observable B and a density operator rho:
    #     sum_u sum_k || [P(u), M_k] sqrt(rho) ||^2 = 2 Re sum_{u != v} nu(u, v).
    # The left-hand side is linear in rho with nonnegative terms, and it vanishes if and only if nu vanishes off the
    # diagonal, so that the condition for rho is the condition for every vector state in the support of rho.
    def projections(b):
        w, v = np.linalg.eigh(b)
        return [np.outer(v[:, i], v[:, i].conj()) for i in range(len(w))]

    def wjd_sides(ms, ps, rho):
        w, v = np.linalg.eigh(rho)
        root = (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T
        lhs = sum(np.linalg.norm((p @ m - m @ p) @ root) ** 2 for p in ps for m in ms)
        nu = np.array([[np.trace(sum(m.conj().T @ pu @ m for m in ms) @ pv @ rho) for pv in ps] for pu in ps])
        return lhs, nu

    w_id, w_supp, w_out = 0.0, 0.0, np.inf
    for _ in range(300):
        dim = int(rng.choice([2, 3, 4]))
        g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        ps = projections(g + g.conj().T)
        rho = random_state(dim, rng)
        if rng.random() < 0.3:                          # a state that is not of full rank
            vec = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            rho = np.outer(vec, vec.conj()) / np.vdot(vec, vec).real
        lhs, nu = wjd_sides(random_instrument(dim, int(rng.choice([2, 3, 4])), rng), ps, rho)
        w_id = max(w_id, abs(lhs - 2 * (nu.sum() - np.trace(nu)).real))
    for _ in range(100):                                # instruments that commute with B on a subspace S only
        g = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        basis, _ = np.linalg.qr(g)                      # eigenbasis of B; S is spanned by the first two eigenvectors
        ps = [np.outer(basis[:, i], basis[:, i].conj()) for i in range(4)]
        n_out = int(rng.choice([2, 3]))
        weights = rng.dirichlet(np.ones(n_out), size=2).T          # diagonal on S: phases times square roots of probabilities
        blocks = random_instrument(2, n_out, rng)
        ms = []
        for k in range(n_out):
            inner = np.zeros((4, 4), dtype=complex)
            inner[:2, :2] = np.diag(np.sqrt(weights[k]) * np.exp(1j * rng.uniform(0, 2 * np.pi, size=2)))
            inner[2:, 2:] = blocks[k]
            ms.append(basis @ inner @ basis.conj().T)
        assert np.allclose(sum(m.conj().T @ m for m in ms), np.eye(4))
        mix = rng.dirichlet(np.ones(2))
        inside = basis[:, :2] @ random_state(2, rng) @ basis[:, :2].conj().T           # supported on S
        lhs, nu = wjd_sides(ms, ps, inside)
        w_supp = max(w_supp, abs(lhs), np.abs(nu - np.diag(np.diag(nu))).max())
        lhs, nu = wjd_sides(ms, ps, mix[0] * inside + mix[1] * random_state(4, rng))    # support beyond S
        w_out = min(w_out, np.abs(nu - np.diag(np.diag(nu))).max())
    check("weak joint distribution of a general observable in a mixed state: sum of || [P(u), M_k] sqrt(rho) ||^2 = twice the "
          "real part of its off-diagonal sum", w_id < 1e-10, f"{w_id:.1e}")
    check("it vanishes off the diagonal for states supported where the measurement operators commute with B, and not beyond",
          w_supp < 1e-10 and w_out > 1e-4, f"{w_supp:.1e}, {w_out:.1e}")

    # 6. optimal and anti-optimal corrections, the distance from the boundary, and the weak joint distribution
    w_role, w_tilde, w_delta, w_sign, w_wjd, w_zero = 0.0, 0.0, 0.0, True, 0.0, True
    for _ in range(4000):
        alpha, ta = float(rng.uniform(0, 1)), float(rng.uniform(0, 2 * np.pi))
        tb = float(rng.uniform(0.05, np.pi / 2))
        u, v = ta, tb - ta
        pair = {c: T.qrms_operators(T.Setting(alpha=alpha, theta_a=ta, theta_b=tb, correction=c)) for c in ("opt", "anti")}
        etas = sorted(e for _, e in pair.values())
        w_role = max(w_role, abs(etas[0] - (2 - 2 * abs(np.cos(v)))), abs(etas[1] - (2 + 2 * abs(np.cos(v)))))
        for c, (eps2, eta2) in pair.items():
            et, ht = eps2 * (1 - eps2 / 4), eta2 * (1 - eta2 / 4)            # squares of the transformed measures
            w_tilde = max(w_tilde, abs(et - np.sin(u) ** 2), abs(ht - np.sin(v) ** 2))
            dist = T.relation_lhs("binary", np.sqrt(eps2), np.sqrt(eta2), 1, 1, np.sin(tb))
            closed = 2 * (abs(np.sin(u) * np.sin(v)) - np.sin(u) * np.sin(v)) * np.cos(tb)
            w_delta = max(w_delta, abs(dist - closed))
            inside = (ta % np.pi) <= tb                                    # theta_A in [0, theta_B] or [pi, pi + theta_B]
            w_sign &= (dist < 1e-9) if inside else (dist > -1e-9)
            # weak joint distribution of B(tau) and B(0): Tr[Pi^B_{b'} P_B(b) rho]
            gamma = T.correction_angle(ta, tb, c)
            ms = T.measurement_operators(ta, gamma)
            rho, b_obs = T.bloch_state(alpha, "x"), T.obs_b(tb)
            kappa = np.cos(tb - ta + gamma)
            off = 0.0
            for bp in (1, -1):
                eff = sum(m.conj().T @ ((np.eye(2) + bp * b_obs) / 2) @ m for m in ms.values())
                for b in (1, -1):
                    nu = np.trace(eff @ ((np.eye(2) + b * b_obs) / 2) @ rho)
                    w_wjd = max(w_wjd, abs(nu - (1 + bp * b * kappa * (np.cos(v) - 1j * alpha * np.sin(v))) / 4))
                    if bp != b:
                        off = max(off, abs(nu))
            w_zero &= (off < 1e-9) == (eta2 < 1e-9)
    check("optimal and anti-optimal corrections give eta^2 = 2 -+ 2|cos(theta_B - theta_A)|", w_role < 1e-9, f"{w_role:.1e}")
    check("transformed measures of both corrections: |sin theta_A| and |sin(theta_B - theta_A)|", w_tilde < 1e-9,
          f"{w_tilde:.1e}")
    check("distance from the boundary of the dichotomic relation = 2(|sin u sin v| - sin u sin v) cos theta_B", w_delta < 1e-9,
          f"{w_delta:.1e}")
    check("the distance vanishes for theta_A in [0, theta_B] or [pi, pi + theta_B] and is nonnegative elsewhere", bool(w_sign))
    check("weak joint distribution of B(tau) and B(0) of the model = closed form", w_wjd < 1e-9, f"{w_wjd:.1e}")
    check("the weak joint distribution vanishes for unequal values if and only if the disturbance vanishes", bool(w_zero))
    w_edge = 0.0
    for tb in (np.pi / 2, np.pi / 3, np.pi / 6):                           # the disturbance vanishes at theta_A = theta_B
        for c in ("opt", "anti"):
            for ta in (tb, tb + np.pi):
                gamma = T.correction_angle(ta, tb, c)
                eta2 = T.qrms_operators(T.Setting(alpha=0.4, theta_a=ta, theta_b=tb, correction=c))[1]
                ms = T.measurement_operators(ta, gamma)
                b_obs, rho = T.obs_b(tb), T.bloch_state(0.4, "x")
                off = max(abs(np.trace(sum(m.conj().T @ ((np.eye(2) + bp * b_obs) / 2) @ m for m in ms.values())
                                       @ ((np.eye(2) - bp * b_obs) / 2) @ rho)) for bp in (1, -1))
                w_edge = max(w_edge, abs(off) if eta2 < 1e-9 else 0.0)
    check("at a vanishing disturbance the weak joint distribution is concentrated on equal values", w_edge < 1e-9, f"{w_edge:.1e}")
    # a common reduction of the expectation values by 1 - delta moves a pair on the circle to the distance 2 delta - delta^2
    w_red = 0.0
    for delta in (0.006, 0.016, 0.05):
        for ta in np.linspace(0, np.pi, 9):
            for sgn in (1, -1):
                q = np.array([2 - 2 * np.cos(ta), 2 - 2 * sgn * np.sin(ta)])
                e2, h2 = q + delta * (2 - q)
                w_red = max(w_red, abs(T.relation_lhs("binary", np.sqrt(e2), np.sqrt(h2), 1, 1, 1.0) - (2 * delta - delta ** 2)))
    check("reduction 1 - delta of the expectation values: distance 2 delta - delta^2 in the standard configuration",
          w_red < 1e-9, f"{w_red:.1e}")
    # readout that misreads the outcome +1 with the probability p0 and the outcome -1 with p1 (independently for every
    # measured bit): PDM  <q> = q + (p0 + p1)(2/s2^2 - q) - 2 (p1 - p0)/s2^2;  WMM  both readouts have zero mean in the
    # x-polarized states, so that <q> = q + [1 - (1 - p0 - p1)^2](2 - q) - 2 (p1 - p0)^2 / s2
    def misread(dist: np.ndarray, p0: float, p1: float) -> np.ndarray:
        flip = np.array([[1 - p0, p0], [p1, 1 - p1]])                     # flip[true bit, read bit]
        for axis in range(dist.ndim):
            dist = np.moveaxis(np.tensordot(dist, flip, axes=([axis], [0])), -1, axis)
        return dist

    w_read, w_marg, w_ends = 0.0, 0.0, 0.0
    for _ in range(200):
        s = random_setting(rng).with_(axis="x", phi=0.0, correction=str(rng.choice(["opt", "anti"])))
        tw, p0, p1 = float(rng.uniform(0.1, 1.4)), float(rng.uniform(0, 0.02)), float(rng.uniform(0, 0.02))
        s2 = np.sin(2 * tw)
        for q, exact in zip(("err", "dist"), T.qrms_operators(s)):
            for method in ("pdm", "wmm"):
                p = Point(method, q, s.alpha, s.axis, s.theta_a, s.theta_b, s.correction, s.phi, tw)
                const, terms = Es.terms(p.specs, p.mean_o)
                ideal = [C.exact_distribution(sp) for sp, _, _ in terms]
                value = const + sum(w * float(np.sum(f * misread(d, p0, p1))) for (sp, w, f), d in zip(terms, ideal))
                if method == "pdm":
                    model = exact + (p0 + p1) * (2 / s2 ** 2 - exact) - 2 * (p1 - p0) / s2 ** 2
                else:
                    sign = np.array([1.0, -1.0])
                    w_marg = max(w_marg, *(abs(float(sign @ ideal[0].sum(axis=ax))) for ax in (0, 1)))
                    model = exact + (1 - (1 - p0 - p1) ** 2) * (2 - exact) - 2 * (p1 - p0) ** 2 / s2
                w_read = max(w_read, abs(value - model))
    for ta, q, exact, wrong in ((0.0, "err", 0.0, 0), (np.pi, "err", 4.0, 1)):   # theta_W = pi/4: shifts 4 p0 and 4 p1 toward 2
        p = Point("pdm", q, 0.0, "x", ta, np.pi / 2, "opt", 0.0, np.pi / 4)
        const, terms = Es.terms(p.specs, p.mean_o)
        value = const + sum(w * float(np.sum(f * misread(C.exact_distribution(sp), 0.003, 0.011))) for sp, w, f in terms)
        w_ends = max(w_ends, abs(abs(value - exact) - 4 * (0.003, 0.011)[wrong]))
    check("asymmetric readout: shift of the PDM = (p0 + p1)(2/s2^2 - q) - 2 (p1 - p0)/s2^2, of the WMM to second order in the offsets",
          w_read < 1e-8, f"{w_read:.1e}")       # the circuits round their angles to ten digits
    check("WMM: both readouts have zero mean for the x-polarized states (every angle, correction and coupling strength)",
          w_marg < 1e-12, f"{w_marg:.1e}")
    check("PDM at theta_W = pi/4: shift toward 2 of 4 p0 at q = 0 and of 4 p1 at q = 4", w_ends < 1e-12, f"{w_ends:.1e}")
    # relations governed by C_AB = alpha < 1 on the exact pairs of the standard configuration (sigma = 1, D_AB = 1):
    # Ozawa's and Branciard's relations hold strictly, the general relation with D_AB is not attained, the dichotomic
    # one is attained; Heisenberg's relation with C_AB = 0.5 fails only where the error or the disturbance vanishes
    strict, attained, general, heis = np.inf, 0.0, np.inf, []
    for alpha in (0.0, 0.25, 0.5, 0.75, 0.99):
        for ta in np.linspace(0, 2 * np.pi, 721):
            for sgn in (1, -1):
                e, h = np.sqrt(2 - 2 * np.cos(ta)), np.sqrt(max(2 - 2 * sgn * abs(np.sin(ta)), 0.0))
                strict = min(strict, *(T.relation_lhs(name, e, h, 1, 1, alpha) - (0 if alpha else 1e-9)
                                       for name in ("ozawa", "branciard")), T.relation_lhs("binary", e, h, 1, 1, alpha) if alpha else np.inf)
                attained = max(attained, abs(T.relation_lhs("binary", e, h, 1, 1, 1.0)))
                general = min(general, T.relation_lhs("branciard", e, h, 1, 1, 1.0))
    for ta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi):
        for c in ("opt", "anti"):
            eps2, eta2 = T.qrms_operators(T.Setting(alpha=0.5, theta_a=ta, theta_b=np.pi / 2, correction=c))
            if T.relation_lhs("heisenberg", np.sqrt(max(eps2, 0.0)), np.sqrt(max(eta2, 0.0)), 1, 1, 0.5) < 0:
                heis.append((round(ta, 6), c, min(eps2, eta2) < 1e-12))
    check("alpha < 1, exact pairs: Ozawa's and Branciard's relations with C_AB = alpha hold strictly, and only the dichotomic "
          "relation with D_AB = 1 is attained", strict > 1e-3 and attained < 1e-9 and general > 0.1,
          f"smallest margins {strict:.3f} and {general:.3f}")
    check("alpha = 0.5, settings of the demonstration: Heisenberg's relation fails only at theta_A = 0 and at theta_A = pi/2 with "
          "the optimal correction, where the error or the disturbance vanishes",
          sorted(heis) == [(0.0, "anti", True), (0.0, "opt", True), (round(np.pi / 2, 6), "opt", True)], str(heis))
    # sum of the squared deviations of correlated normal estimates, and the uncertainty of the root-mean-square error
    w_sum, w_rel = 0.0, 0.0
    for n, reps in ((12, 400000), (200, 40000)):
        a_mat = rng.normal(size=(n, n)) / np.sqrt(n)
        cov = a_mat @ a_mat.T * 0.01 + 0.002 * np.eye(n)
        dev = rng.multivariate_normal(np.zeros(n), cov, size=reps)
        total = (dev ** 2).sum(axis=1)
        w_sum = max(w_sum, abs(total.mean() / np.trace(cov) - 1), abs(total.var() / (2 * np.trace(cov @ cov)) - 1))
        if n == 200:                                    # first order: accurate when the relative uncertainty is small
            rmse = np.sqrt(total / n)
            predicted = np.sqrt(2 * np.trace(cov @ cov)) / (2 * np.trace(cov))
            w_rel = abs(rmse.std() / rmse.mean() / predicted - 1)
    check("sum of the squared deviations of correlated normal estimates: mean tr C and variance 2 tr C^2", w_sum < 0.02,
          f"relative {w_sum:.1e}")
    check("relative uncertainty of the RMSE = sqrt(2 tr C^2) / (2 tr C) to first order (200 data points)", w_rel < 0.02,
          f"relative {w_rel:.1e}")

    print(f"\n{'ALL CHECKS PASSED' if not FAILED else str(len(FAILED)) + ' CHECK(S) FAILED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
