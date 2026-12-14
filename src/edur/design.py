"""Data points and data sets of the study.

A :class:`Point` is one evaluation of one quantity (squared error or squared disturbance) by one
method at one setting.  A data set is a list of points.  Different points may share circuits (for
instance the eigenstate circuits of the TSM do not depend on the input state, and the circuits that
evaluate the error depend neither on B nor on the correction), so a data set is executed through
its list of distinct circuits, see :func:`circuits_of`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from . import theory as T
from .circuits import CircuitSpec, specs_for

__all__ = ["Point", "circuits_of", "dataset", "DATASETS", "HARDWARE_SETS", "PI", "arcs"]

PI = np.pi
THETA_W_WEAK = 0.3
THETA_W_STRONG = PI / 4


@dataclass(frozen=True)
class Point:
    method: str                    # tsm | wmm | wmmp | pdm
    quantity: str                  # err | dist
    alpha: float = 0.0
    axis: str = "x"
    theta_a: float = 0.0
    theta_b: float = PI / 2
    correction: str | float = "opt"
    phi: float = 0.0
    theta_w: float | None = None

    @property
    def setting(self) -> T.Setting:
        return T.Setting(self.alpha, self.axis, self.theta_a, self.theta_b, self.correction, self.phi)

    @property
    def specs(self) -> list:
        return specs_for(self.method, self.quantity, alpha=self.alpha, axis=self.axis, theta_a=self.theta_a,
                         theta_b=self.theta_b, correction=self.correction, phi=self.phi, theta_w=self.theta_w)

    @property
    def exact(self) -> float:
        if self.method == "tomo":                      # expectation value of the Pauli observable self.quantity
            return float(self.alpha) if self.quantity == self.axis else 0.0
        eps2, eta2 = T.qrms_closed_form(self.setting)
        return eps2 if self.quantity == "err" else eta2

    @property
    def mean_o(self) -> float:
        """<O>_rho of the evaluated observable, the only property of the state that enters an estimator (TSM)."""
        if self.method == "tomo":
            return 0.0
        obs = T.obs_a() if self.quantity == "err" else T.obs_b(self.theta_b)
        return float(np.trace(obs @ self.setting.rho).real)

    @property
    def id(self) -> str:
        c = self.correction if isinstance(self.correction, str) else f"{self.correction:.6g}"
        tw = "-" if self.theta_w is None else f"{self.theta_w:.6g}"
        return (f"{self.method}|{self.quantity}|a={self.alpha:.6g}|{self.axis}|ta={self.theta_a:.6g}"
                f"|tb={self.theta_b:.6g}|{c}|phi={self.phi:.6g}|tw={tw}")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["id"] = self.id
        return d


def circuits_of(points: list) -> list:
    """Distinct circuits of the points, in order of first appearance."""
    seen, out = set(), []
    for p in points:
        for s in p.specs:
            if s.key not in seen:
                seen.add(s.key)
                out.append(s)
    return out


def _both(method: str, theta_w, **kw) -> list:
    """Error and disturbance points of one method at one setting."""
    tw = None if method == "tsm" else theta_w
    return [Point(method, q, theta_w=tw, **kw) for q in ("err", "dist")]


def _settings(methods, theta_ws, **kw) -> list:
    out = []
    for m in methods:
        for tw in ((None,) if m == "tsm" else theta_ws):
            out += _both(m, tw, **kw)
    return out


# ----------------------------------------------------------------------------- data sets (full sweeps, simulation)
def circle(alphas=(0.0, 0.5, 1.0), n_theta: int = 13, corrections=("opt", "anti", "none"),
           methods=("tsm", "wmm", "pdm"), theta_ws=(THETA_W_STRONG,)) -> list:
    """theta_B = pi/2: the standard configuration A = Z, B = Y; theta_A from 0 to pi."""
    return [p for a in alphas for c in corrections for ta in np.linspace(0, PI, n_theta)
            for p in _settings(methods, theta_ws, alpha=a, theta_a=ta, correction=c)]


def tilted(theta_bs=(PI / 3, PI / 6), alphas=(1.0, 0.5, 0.0), n_theta: int = 4,
           methods=("tsm", "wmm", "pdm"), theta_ws=(THETA_W_STRONG,)) -> list:
    """Non-maximally incompatible B with the optimal correction.

    theta_A takes ``n_theta * len(alphas)`` equidistant values from 0 to theta_B, which are assigned cyclically
    to the mixtures: every mixture is evaluated at ``n_theta`` values, and the data of different mixtures do not
    coincide in the plane of the error and the disturbance.
    """
    out = []
    for tb in theta_bs:
        for k, ta in enumerate(np.linspace(0, tb, n_theta * len(alphas))):
            out += _settings(methods, theta_ws, alpha=alphas[k % len(alphas)], theta_a=ta, theta_b=tb, correction="opt")
    return out


def arcs(theta_b: float = PI / 3, alpha: float = 0.0, n_arc: int = 3, methods=("tsm", "wmm", "pdm"),
         theta_ws=(THETA_W_STRONG,)) -> list:
    """Non-maximally incompatible B: settings on the four arcs on which the bound for dichotomic observables is attained.

    For ``0 < theta_B < pi`` the projective measurement of the detuned observable attains the bound if
    ``theta_A`` lies in ``[0, theta_B]`` or in ``[pi, pi + theta_B]``, with the optimal as well as with the
    anti-optimal correction.  In the plane of the error and the disturbance these four arcs are the boundaries of
    the four parts of the forbidden region, one at each corner of the square ``[0, 2] x [0, 2]``.  Each arc is
    evaluated at ``n_arc`` equidistant angles.
    """
    out = []
    for shift in (0.0, PI):
        for ta in shift + np.linspace(0, theta_b, n_arc):
            for c in ("opt", "anti"):
                out += _settings(methods, theta_ws, alpha=alpha, theta_a=float(ta), theta_b=theta_b, correction=c)
    return out


def strength(theta_as=(0.0, PI / 4, PI / 2), theta_ws=(0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, PI / 4),
             methods=("wmm", "wmmp", "pdm"), alpha: float = 0.0) -> list:
    """Dependence on the coupling strength at fixed settings (optimal correction)."""
    return [p for ta in theta_as for p in _settings(methods, theta_ws, alpha=alpha, theta_a=ta)]


DATASETS = {
    "circle": lambda: circle(),
    "circle-weak": lambda: circle(methods=("wmm", "wmmp", "pdm"), theta_ws=(THETA_W_WEAK,)),
    "tilted": lambda: tilted(),
    "strength": lambda: strength(),
}


# ----------------------------------------------------------------------------- hardware subsets
def _hw_core() -> list:
    """Maximally mixed state, B = Y, five detuning angles, optimal and anti-optimal correction."""
    return circle(alphas=(0.0,), n_theta=5, corrections=("opt", "anti"))


def _hw_tilted() -> list:
    return tilted(theta_bs=(PI / 3,), alphas=(0.0,), n_theta=3)


def _hw_weak() -> list:
    """Weak coupling theta_w = 0.3 at three detuning angles, and theta_w = 0.15 at one."""
    return (strength(theta_as=(0.0, PI / 4, PI / 2), theta_ws=(THETA_W_WEAK,), methods=("wmm", "pdm"))
            + strength(theta_as=(PI / 4,), theta_ws=(0.15,), methods=("wmm", "pdm")))


def _hw_pure() -> list:
    """Pure state |+>, five detuning angles, optimal correction."""
    return circle(alphas=(1.0,), n_theta=5, corrections=("opt",))


def _hw_pure_anti() -> list:
    """Pure state |+>, five detuning angles, anti-optimal correction (the error circuits are those of hw-pure)."""
    return circle(alphas=(1.0,), n_theta=5, corrections=("anti",))


def _hw_half() -> list:
    """Mixture alpha = 0.5, B = Y, five detuning angles, optimal and anti-optimal correction."""
    return circle(alphas=(0.5,), n_theta=5, corrections=("opt", "anti"))


def _hw_arcs() -> list:
    """Maximally mixed state, theta_B = pi/3: three detuning angles on each of the four arcs of the boundary."""
    return arcs(theta_b=PI / 3, alpha=0.0, n_arc=3)


def _hw_states() -> list:
    """Pauli expectation values of the four input states used on the device."""
    states = ((0.0, "x"), (1.0, "x"), (0.5, "y"), (0.5, "z"))
    return [Point("tomo", basis, alpha=a, axis=ax) for a, ax in states for basis in ("x", "y", "z")]


def _hw_states_half() -> list:
    """Pauli expectation values of the mixture alpha = 0.5 polarized along x."""
    return [Point("tomo", basis, alpha=0.5, axis="x") for basis in ("x", "y", "z")]


HARDWARE_SETS = {
    "hw-core": _hw_core,
    "hw-tilted": _hw_tilted,
    "hw-weak": _hw_weak,
    "hw-pure": _hw_pure,
    "hw-states": _hw_states,
    "hw-pure-anti": _hw_pure_anti,
    "hw-half": _hw_half,
    "hw-arcs": _hw_arcs,
    "hw-states-half": _hw_states_half,
}


def dataset(name: str) -> list:
    if name in DATASETS:
        return DATASETS[name]()
    if name in HARDWARE_SETS:
        return HARDWARE_SETS[name]()
    raise KeyError(name)
