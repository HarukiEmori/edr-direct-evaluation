"""pytket circuits of the three evaluation methods and their exact outcome distributions.

Qubits (one register ``q``): ``q[0] = E`` purification ancilla of the state preparation,
``q[1] = S`` system, ``q[2] = P`` weak probe (P' in the paper), ``q[3] = M`` probe of the
measuring apparatus (its meter is read out in the computational basis after a rotation by the
meter angle ``phi``).  A measured bit 0 means the outcome +1 and a bit 1 the outcome -1.

Building blocks (angles in radians, ``Rx(t) = exp(-i t X / 2)``)

* state preparation   ``Ry(arccos(alpha))`` on E, ``H`` on S, ``CZ(E, S)`` gives ``(1 + alpha X) / 2`` on S;
  a fixed rotation of S turns the polarization to the y or z axis; for ``alpha = 1`` E is not used.
* measuring apparatus ``Rx(theta_a)`` on S, ``CX(S, M)``, ``Rx(gamma - theta_a)`` on S: a projective
  measurement of ``A' = cos(theta_a) Z + sin(theta_a) Y`` followed by the correction ``Rx(gamma)``.
  The last rotation is omitted in the circuits that evaluate the error, because the meter statistics
  do not depend on it.
* frame of B          ``B = Rx(-theta_b) Z Rx(theta_b)``: couplings to B and measurements of B are done
  between ``Rx(theta_b)`` and ``Rx(-theta_b)``.

Methods (see :mod:`edur.estimators` for the estimators)

* ``tsm``   three-state method: input states rho, O rho O and the eigenstate ``|O = +1>`` with O = A or B.
* ``wmm``   weak measurement method with the coupling ``exp(-i theta_w O (x) Y_P)`` to the observable itself.
* ``wmmp``  weak measurement method with the coupling ``exp(-i theta_w P_O(v) (x) Y_P)`` to one spectral
            projection (two circuits, v = +1 and v = -1), reconstructing the weak joint distribution.
* ``pdm``   probe decoherence method: ``exp(-i theta_w O (x) Z_P)``, the apparatus, and the compensation
            ``exp(+i theta_w M_phi (x) Z_P)`` (error) or ``exp(+i theta_w B (x) Z_P)`` (disturbance).
* ``tomo``  verification of the input state: the prepared state is measured in the X, Y or Z basis
            (the "quantity" of these circuits is the basis x, y or z).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pytket import Circuit, OpType

from .theory import correction_angle

__all__ = ["CircuitSpec", "specs_for", "logical_circuit", "native_circuit", "exact_distribution",
           "gate_counts", "E", "S", "P", "M", "METHODS", "QUANTITIES", "N_CIRCUITS", "TOMO_BASES"]

E, S, P, M = 0, 1, 2, 3
METHODS = ("tsm", "wmm", "wmmp", "pdm")
QUANTITIES = ("err", "dist")
N_CIRCUITS = {"tsm": 3, "wmm": 1, "wmmp": 2, "pdm": 1}
TOMO_BASES = ("x", "y", "z")
NATIVE = {OpType.PhasedX, OpType.Rz, OpType.ZZPhase}


def _r(x):
    """Canonical rounding of an angle or a polarization (identical settings give identical keys)."""
    return None if x is None else round(float(x), 10) + 0.0


@dataclass(frozen=True)
class CircuitSpec:
    """One circuit.  Fields that do not influence the circuit are ``None``, so that equal circuits are equal specs."""
    method: str                   # tsm | wmm | wmmp | pdm | tomo
    quantity: str                 # err | dist (tomo: measured basis x | y | z)
    role: str = ""                # tsm: rho | orho | eig ; wmmp: + | - ; otherwise ""
    alpha: float | None = None    # polarization of the input state (None for the eigenstate circuits)
    axis: str | None = None       # x | y | z
    theta_a: float = 0.0
    theta_b: float | None = None  # None in the error circuits
    gamma: float | None = None    # correction angle (None in the error circuits)
    phi: float | None = None      # meter angle (None in the disturbance circuits)
    theta_w: float | None = None  # coupling strength (None for the tsm)
    readout: str = "x"            # basis in which the weak probe of the pdm is read out: x | y

    @property
    def key(self) -> str:
        f = lambda v: "-" if v is None else (v if isinstance(v, str) else f"{v:.10g}")
        return "|".join([self.method, self.quantity, self.role or "-", f(self.alpha), f(self.axis), f(self.theta_a),
                         f(self.theta_b), f(self.gamma), f(self.phi), f(self.theta_w), self.readout])

    @property
    def measured(self) -> tuple:
        """Qubits that are read out, in the order of the classical bits."""
        if self.method == "tomo":
            return (S,)
        if self.method == "tsm":
            return (M,) if self.quantity == "err" else (S,)
        if self.method in ("wmm", "wmmp"):
            return (P, M) if self.quantity == "err" else (P, S)
        return (P,)

    @property
    def qubits(self) -> tuple:
        """Qubits used by the circuit."""
        used = {S} if self.method == "tomo" else {S, M}
        if self.method not in ("tsm", "tomo"):
            used.add(P)
        if self.role != "eig" and self.alpha is not None and abs(self.alpha) < 1:
            used.add(E)
        return tuple(sorted(used))


def specs_for(method: str, quantity: str, *, alpha: float, axis: str = "x", theta_a: float, theta_b: float = np.pi / 2,
              correction="opt", phi: float = 0.0, theta_w: float | None = None, readout: str = "x") -> list:
    """The circuits needed by ``method`` to evaluate ``quantity`` (err or dist) at one setting."""
    if method == "tomo":
        if quantity not in TOMO_BASES:
            raise ValueError((method, quantity))
        return [CircuitSpec(method="tomo", quantity=quantity, alpha=_r(alpha), axis=axis)]
    if method not in METHODS or quantity not in QUANTITIES:
        raise ValueError((method, quantity))
    common = dict(method=method, quantity=quantity, theta_a=_r(theta_a))
    if quantity == "err":
        common.update(phi=_r(phi))
    else:
        common.update(theta_b=_r(theta_b), gamma=_r(correction_angle(theta_a, theta_b, correction)))
    state = dict(alpha=_r(alpha), axis=axis)
    if method == "tsm":
        return [CircuitSpec(role="rho", **state, **common), CircuitSpec(role="orho", **state, **common),
                CircuitSpec(role="eig", **common)]
    if theta_w is None:
        raise ValueError("theta_w is required for the wmm and the pdm")
    common.update(theta_w=_r(theta_w))
    if method == "wmm":
        return [CircuitSpec(**state, **common)]
    if method == "wmmp":
        return [CircuitSpec(role="+", **state, **common), CircuitSpec(role="-", **state, **common)]
    return [CircuitSpec(**state, **common, readout=readout)]


# ----------------------------------------------------------------------------- building blocks
def _t(angle: float) -> float:
    return angle / np.pi          # pytket angles are in half-turns


def _prepare(c: Circuit, alpha: float, axis: str) -> None:
    if abs(alpha) < 1:
        c.Ry(_t(np.arccos(alpha)), E)
        c.H(S)
        c.CZ(E, S)
    else:
        c.H(S)
        if alpha < 0:
            c.Z(S)
    if axis == "y":
        c.Rz(_t(np.pi / 2), S)       # x -> y
    elif axis == "z":
        c.Ry(_t(-np.pi / 2), S)      # x -> z
    elif axis != "x":
        raise ValueError(axis)


def _apparatus(c: Circuit, theta_a: float, gamma: float | None) -> None:
    c.Rx(_t(theta_a), S)
    c.CX(S, M)
    if gamma is not None:
        c.Rx(_t(gamma - theta_a), S)


def _zz(c: Circuit, theta: float, q1: int, q2: int) -> None:
    """exp(-i theta Z (x) Z)."""
    c.ZZPhase(_t(2 * theta), q1, q2)


def _zy(c: Circuit, theta: float, q1: int, q2: int) -> None:
    """exp(-i theta Z_q1 (x) Y_q2) = Rx(-pi/2)_q2 exp(-i theta Z (x) Z) Rx(pi/2)_q2."""
    c.Rx(0.5, q2)
    _zz(c, theta, q1, q2)
    c.Rx(-0.5, q2)


def _controlled_ry(c: Circuit, theta: float, value: int) -> None:
    """exp(-i theta P_Z(value) (x) Y_P) with the projection of S onto the eigenvalue ``value`` of Z."""
    if value == +1:
        c.X(S)
    c.CRy(_t(2 * theta), S, P)
    if value == +1:
        c.X(S)


@lru_cache(maxsize=None)
def logical_circuit(spec: CircuitSpec) -> Circuit:
    """Gate sequence of ``spec`` without the final measurements (4 qubits; unused qubits stay idle)."""
    c = Circuit(4)
    if spec.method == "tomo":
        _prepare(c, spec.alpha, spec.axis)
        if spec.quantity == "x":
            c.H(S)
        elif spec.quantity == "y":
            c.Rx(0.5, S)                         # the computational basis now reads Y
        return c
    err = spec.quantity == "err"
    tb = spec.theta_b
    # ---- input state
    if spec.role == "eig":
        if not err:
            c.Rx(_t(-tb), S)                     # |B = +1> = Rx(-theta_b)|0>
    else:
        _prepare(c, spec.alpha, spec.axis)
        if spec.role == "orho":                  # O rho O with O = A = Z or O = B = Rx(-theta_b) Z Rx(theta_b)
            if err:
                c.Z(S)
            else:
                c.Rx(_t(tb), S)
                c.Z(S)
                c.Rx(_t(-tb), S)
    # ---- interaction with the weak probe before the measurement
    if spec.method in ("wmm", "wmmp", "pdm"):
        if not err:
            c.Rx(_t(tb), S)
        if spec.method == "wmm":
            _zy(c, spec.theta_w, S, P)
        elif spec.method == "wmmp":
            _controlled_ry(c, spec.theta_w, +1 if spec.role == "+" else -1)
        else:
            c.H(P)
            _zz(c, spec.theta_w, S, P)
        if not err:
            c.Rx(_t(-tb), S)
    # ---- measuring apparatus
    _apparatus(c, spec.theta_a, None if err else spec.gamma)
    if err and spec.phi:
        c.Ry(_t(-spec.phi), M)                   # the computational basis of M now reads cos(phi) Z + sin(phi) X
    # ---- compensation and readout rotations
    if spec.method == "pdm":
        if err:
            _zz(c, -spec.theta_w, M, P)
        else:
            c.Rx(_t(tb), S)
            _zz(c, -spec.theta_w, S, P)
        if spec.readout == "x":
            c.H(P)
        elif spec.readout == "y":
            c.Rx(0.5, P)
        else:
            raise ValueError(spec.readout)
    elif spec.method in ("wmm", "wmmp"):
        c.H(P)
        if not err:
            c.Rx(_t(tb), S)
    elif not err:
        c.Rx(_t(tb), S)
    return c


@lru_cache(maxsize=None)
def native_circuit(spec: CircuitSpec) -> Circuit:
    """The circuit rebased to the native gates PhasedX, Rz and ZZPhase (no measurements)."""
    from pytket.passes import AutoRebase, AutoSquash, RemoveRedundancies, SequencePass

    c = logical_circuit(spec).copy()
    squash = SequencePass([AutoSquash({OpType.PhasedX, OpType.Rz}), RemoveRedundancies()])
    SequencePass([AutoRebase(NATIVE), squash]).apply(c)
    c = _normalize_angles(c)
    squash.apply(c)
    c = _normalize_angles(c)                       # the squash may leave one-qubit angles outside the reduced range
    bad = {cmd.op.type for cmd in c.get_commands()} - NATIVE
    if bad:
        raise RuntimeError(f"non-native gates left after rebasing: {bad}")
    return c


def _normalize_angles(c: Circuit) -> Circuit:
    """Reduce the gate angles (half-turns) to the smallest equivalent rotations, up to a global phase.

    ``ZZPhase(t)`` has period 2 and ``ZZPhase(t +- 1) = ZZPhase(t) (Z (x) Z)``, so every angle is brought into
    ``-1/2 < t <= 1/2`` at the cost of virtual Z rotations; a negative angle is realized with the positive one
    between two X gates on one of the qubits, so that ``0 < t <= 1/2``.  ``PhasedX(a, b)`` has period 2 in ``a`` and
    ``PhasedX(a, b) = PhasedX(2 - a, b + 1)``, so ``0 <= a <= 1``.  The error of the two-qubit gate of the device
    grows with the magnitude of its angle, which is why the reduction matters.
    """
    out = Circuit(4)
    for cmd in c.get_commands():
        qs = [q.index[0] for q in cmd.qubits]
        kind = cmd.op.type
        if kind == OpType.ZZPhase:
            t = (float(cmd.op.params[0]) + 1.0) % 2.0 - 1.0          # in [-1, 1)
            flip = False
            if t > 0.5 + 1e-12:
                t, flip = t - 1.0, True
            elif t <= -0.5 + 1e-12:
                t, flip = t + 1.0, True
            if t < -1e-12:                                            # ZZPhase(-t) = (X (x) 1) ZZPhase(t) (X (x) 1)
                out.add_gate(OpType.PhasedX, [1.0, 0.0], [qs[0]])
                out.ZZPhase(-t, qs[0], qs[1])
                out.add_gate(OpType.PhasedX, [1.0, 0.0], [qs[0]])
            elif t > 1e-12:
                out.ZZPhase(t, qs[0], qs[1])
            if flip:
                out.Rz(1.0, qs[0])
                out.Rz(1.0, qs[1])
        elif kind == OpType.PhasedX:
            a, b = float(cmd.op.params[0]) % 2.0, float(cmd.op.params[1])
            if a > 1.0 + 1e-12:
                a, b = 2.0 - a, b + 1.0
            if abs(a) > 1e-12:
                out.add_gate(OpType.PhasedX, [a, b % 2.0], qs)
        elif kind == OpType.Rz:
            t = float(cmd.op.params[0]) % 2.0
            if abs(t) > 1e-12 and abs(t - 2.0) > 1e-12:
                out.Rz(t, qs[0])
        else:
            out.add_gate(cmd.op, qs)
    return out


def gate_counts(spec: CircuitSpec) -> dict:
    """Numbers of native gates: PhasedX (n1), Rz (nz, virtual), ZZPhase (n2)."""
    c = native_circuit(spec)
    return dict(n1=c.n_gates_of_type(OpType.PhasedX), nz=c.n_gates_of_type(OpType.Rz),
                n2=c.n_gates_of_type(OpType.ZZPhase))


@lru_cache(maxsize=None)
def exact_distribution(spec: CircuitSpec, native: bool = False) -> np.ndarray:
    """Exact probabilities of the measured bits, shape (2,) * len(spec.measured), from the circuit unitary."""
    c = native_circuit(spec) if native else logical_circuit(spec)
    psi = c.get_unitary()[:, 0].reshape(2, 2, 2, 2)          # axes: q[0], q[1], q[2], q[3]
    prob = np.abs(psi) ** 2
    keep = spec.measured
    drop = tuple(q for q in range(4) if q not in keep)
    prob = prob.sum(axis=drop)                                # remaining axes are in increasing qubit order
    order = sorted(keep)
    return np.transpose(prob, [order.index(q) for q in keep])
