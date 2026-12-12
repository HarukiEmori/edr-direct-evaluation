"""Operator-level theory of the qubit model used in the paper.

Everything in this module is computed from the definitions (operators, traces); no circuit and
no sampling is involved.  It provides

* the states ``rho = (1 + alpha n.sigma) / 2`` and the observables ``A = Z``,
  ``B = cos(theta_b) Z + sin(theta_b) Y``;
* the indirect measurement model of the experiment (probe qubit, unitary, meter observable),
  its measurement operators, and the operator-based quantum root-mean-square (qrms) error and
  disturbance evaluated in three independent ways (Heisenberg operators, measurement operators,
  closed forms);
* the constants ``C_AB`` and ``D_AB`` and the boundaries of the error-disturbance relations
  (Heisenberg, Ozawa, Branciard, and their mixed-state strengthening by Ozawa).

Conventions
-----------
The composite Hilbert space is ordered probe (x) system, as in the paper.  Angles are in
radians.  ``Rx(t) = exp(-i t X / 2)``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = [
    "I2", "X", "Y", "Z", "rx", "ry", "rz", "bloch_state", "obs_a", "obs_b", "obs_a_detuned",
    "Setting", "correction_angle", "model_unitary", "meter_observable", "measurement_operators",
    "qrms_heisenberg", "qrms_operators", "qrms_closed_form", "mean_disturbance", "povm_first_moment",
    "c_ab", "d_ab", "std", "relation_lhs", "boundary_general", "boundary_binary", "boundary_heisenberg",
    "boundary_ozawa", "disc_violation",
]

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULI = {"x": X, "y": Y, "z": Z}


def rx(t: float) -> np.ndarray:
    return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * X


def ry(t: float) -> np.ndarray:
    return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * Y


def rz(t: float) -> np.ndarray:
    return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * Z


def bloch_state(alpha: float, axis: str = "x") -> np.ndarray:
    """rho = (1 + alpha sigma_axis) / 2 with -1 <= alpha <= 1."""
    return 0.5 * (I2 + alpha * _PAULI[axis])


def obs_a() -> np.ndarray:
    return Z.copy()


def obs_b(theta_b: float) -> np.ndarray:
    return np.cos(theta_b) * Z + np.sin(theta_b) * Y


def obs_a_detuned(theta_a: float) -> np.ndarray:
    """A' = cos(theta_a) Z + sin(theta_a) Y, the observable projectively measured by the apparatus."""
    return np.cos(theta_a) * Z + np.sin(theta_a) * Y


# ----------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Setting:
    """One experimental setting.

    alpha, axis : input state rho = (1 + alpha sigma_axis) / 2
    theta_a     : detuning angle of the apparatus (it measures A' = cos(theta_a) Z + sin(theta_a) Y)
    theta_b     : B = cos(theta_b) Z + sin(theta_b) Y
    correction  : "opt" (gamma = theta_a - theta_b, minimal disturbance),
                  "anti" (gamma = theta_a - theta_b + pi, maximal disturbance),
                  "none" (gamma = 0), or a number (gamma in radians)
    phi         : meter angle; the meter observable is cos(phi) Z + sin(phi) X on the probe qubit
    """
    alpha: float = 0.0
    axis: str = "x"
    theta_a: float = 0.0
    theta_b: float = np.pi / 2
    correction: str | float = "opt"
    phi: float = 0.0

    @property
    def gamma(self) -> float:
        return correction_angle(self.theta_a, self.theta_b, self.correction)

    @property
    def rho(self) -> np.ndarray:
        return bloch_state(self.alpha, self.axis)

    def with_(self, **kw) -> "Setting":
        return replace(self, **kw)


def correction_angle(theta_a: float, theta_b: float, correction) -> float:
    if correction == "opt":
        return theta_a - theta_b
    if correction == "anti":
        return theta_a - theta_b + np.pi
    if correction == "none":
        return 0.0
    return float(correction)


# ----------------------------------------------------------------------------- measurement model
_CNOT_SM = np.zeros((4, 4), dtype=complex)        # probe (x) system, control = system, target = probe
for _m in (0, 1):
    for _s in (0, 1):
        _CNOT_SM[2 * (_m ^ _s) + _s, 2 * _m + _s] = 1.0


def model_unitary(theta_a: float, gamma: float) -> np.ndarray:
    """U on probe (x) system: Rx(theta_a) on S, CNOT (S controls the probe), Rx(gamma - theta_a) on S."""
    return np.kron(I2, rx(gamma - theta_a)) @ _CNOT_SM @ np.kron(I2, rx(theta_a))


def meter_observable(phi: float = 0.0) -> np.ndarray:
    return np.cos(phi) * Z + np.sin(phi) * X


def measurement_operators(theta_a: float, gamma: float, phi: float = 0.0) -> dict:
    """{m: M_m} with M_m = <m_phi| U |0>, the probe starting in |0>, for the outcomes m = +1, -1."""
    U = model_unitary(theta_a, gamma).reshape(2, 2, 2, 2)      # indices: probe', system', probe, system
    vals, vecs = np.linalg.eigh(meter_observable(phi))
    out = {}
    for val, vec in zip(vals, vecs.T):
        out[int(round(val))] = np.einsum("p,psq->sq", vec.conj(), U[:, :, 0, :])
    return out


def qrms_heisenberg(s: Setting) -> tuple:
    """(eps^2, eta^2) from the error and disturbance operators in the Heisenberg picture."""
    U = model_unitary(s.theta_a, s.gamma)
    xi = np.array([[1, 0], [0, 0]], dtype=complex)
    state = np.kron(xi, s.rho)
    m_tau = U.conj().T @ np.kron(meter_observable(s.phi), I2) @ U
    a0 = np.kron(I2, obs_a())
    b0 = np.kron(I2, obs_b(s.theta_b))
    b_tau = U.conj().T @ b0 @ U
    e, d = m_tau - a0, b_tau - b0
    return float(np.trace(e @ e @ state).real), float(np.trace(d @ d @ state).real)


def qrms_operators(s: Setting) -> tuple:
    """(eps^2, eta^2) from the measurement operators: sum ||M (A - m) sqrt(rho)||^2 and sum ||[M, B] sqrt(rho)||^2."""
    ops = measurement_operators(s.theta_a, s.gamma, s.phi)
    a, b, rho = obs_a(), obs_b(s.theta_b), s.rho
    eps2 = sum(np.trace(M @ (a - m * I2) @ rho @ (a - m * I2).conj().T @ M.conj().T).real for m, M in ops.items())
    eta2 = sum(np.trace((M @ b - b @ M) @ rho @ (M @ b - b @ M).conj().T).real for M in ops.values())
    return float(eps2), float(eta2)


def qrms_closed_form(s: Setting) -> tuple:
    """Closed forms: eps^2 = 2 - 2 cos(phi) cos(theta_a), eta^2 = 2 - 2 cos(theta_b - theta_a + gamma) cos(theta_b - theta_a)."""
    eps2 = 2 - 2 * np.cos(s.phi) * np.cos(s.theta_a)
    eta2 = 2 - 2 * np.cos(s.theta_b - s.theta_a + s.gamma) * np.cos(s.theta_b - s.theta_a)
    return float(eps2), float(eta2)


def mean_disturbance(s: Setting) -> float:
    """<D(B)> = Tr[B T(rho)] - Tr[B rho] with the nonselective operation T."""
    ops = measurement_operators(s.theta_a, s.gamma, s.phi)
    b, rho = obs_b(s.theta_b), s.rho
    out = sum(M @ rho @ M.conj().T for M in ops.values())
    return float(np.trace(b @ out).real - np.trace(b @ rho).real)


def povm_first_moment(s: Setting) -> np.ndarray:
    """O_A = sum_m m M_m^dag M_m."""
    ops = measurement_operators(s.theta_a, s.gamma, s.phi)
    return sum(m * M.conj().T @ M for m, M in ops.items())


# ----------------------------------------------------------------------------- constants of the relations
def std(obs: np.ndarray, rho: np.ndarray) -> float:
    mean = np.trace(obs @ rho).real
    return float(np.sqrt(max(np.trace(obs @ obs @ rho).real - mean ** 2, 0.0)))


def c_ab(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> float:
    """C_AB = |Tr([A, B] rho)| / 2."""
    return float(abs(np.trace((a @ b - b @ a) @ rho)) / 2)


def _sqrtm_psd(rho: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(rho)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def d_ab(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> float:
    """D_AB = Tr|sqrt(rho) [A, B] sqrt(rho)| / 2 (trace norm)."""
    r = _sqrtm_psd(rho)
    k = r @ (a @ b - b @ a) @ r
    return float(np.sum(np.linalg.svd(k, compute_uv=False)) / 2)


def relation_lhs(name: str, eps: float, eta: float, sa: float, sb: float, bound: float) -> float:
    """Left-hand side minus right-hand side of a relation; nonnegative when the relation holds.

    name : "heisenberg"  eps eta >= c
           "ozawa"       eps eta + eps sb + sa eta >= c
           "branciard"   eps^2 sb^2 + sa^2 eta^2 + 2 eps eta sqrt(sa^2 sb^2 - c^2) >= c^2
           "binary"      (dichotomic observables and meter, zero means)
                         e^2 + h^2 + 2 e h sqrt(1 - c^2) >= c^2 with e = eps sqrt(1 - eps^2/4), h likewise
    ``bound`` is C_AB or D_AB.
    """
    c = bound
    if name == "heisenberg":
        return eps * eta - c
    if name == "ozawa":
        return eps * eta + eps * sb + sa * eta - c
    if name == "branciard":
        return eps ** 2 * sb ** 2 + sa ** 2 * eta ** 2 + 2 * eps * eta * np.sqrt(max(sa ** 2 * sb ** 2 - c ** 2, 0.0)) - c ** 2
    if name == "binary":
        e = eps * np.sqrt(max(1 - eps ** 2 / 4, 0.0))
        h = eta * np.sqrt(max(1 - eta ** 2 / 4, 0.0))
        return e ** 2 + h ** 2 + 2 * e * h * np.sqrt(max(1 - c ** 2, 0.0)) - c ** 2
    raise ValueError(name)


def disc_violation(eps2: float, eta2: float) -> float:
    """(eps^2 - 2)^2 + (eta^2 - 2)^2 - 4; nonpositive inside the allowed disc of the binary relation with D_AB = 1."""
    return (eps2 - 2) ** 2 + (eta2 - 2) ** 2 - 4


# ----------------------------------------------------------------------------- boundaries for the figures
def boundary_heisenberg(c: float, sa: float = 1.0, sb: float = 1.0, eps_max: float = 2.2, n: int = 400):
    """eps eta = c (the standard deviations do not enter)."""
    if c <= 0:
        return np.array([]), np.array([])
    eps = np.linspace(c / eps_max, eps_max, n)
    return eps, c / eps


def boundary_ozawa(c: float, sa: float = 1.0, sb: float = 1.0, n: int = 400):
    """eps eta + eps sb + sa eta = c, from (0, c/sa) to (c/sb, 0)."""
    if c <= 0:
        return np.array([]), np.array([])
    eps = np.linspace(0.0, c / sb, n)
    return eps, (c - eps * sb) / (eps + sa)


def boundary_general(c: float, sa: float = 1.0, sb: float = 1.0, n: int = 400):
    """Boundary of eps^2 sb^2 + sa^2 eta^2 + 2 eps eta sqrt(sa^2 sb^2 - c^2) = c^2.

    With eps = sa sin(u), eta = sb sin(u0 - u), sin(u0) = c / (sa sb), 0 <= u <= u0 (Branciard's parametrization).
    """
    if c <= 0:
        return np.array([]), np.array([])
    u0 = np.arcsin(min(c / (sa * sb), 1.0))
    u = np.linspace(0.0, u0, n)
    return sa * np.sin(u), sb * np.sin(u0 - u)


def boundary_binary(c: float, n: int = 400) -> list:
    """The four boundary arcs of the binary relation in the (eps, eta) plane, each an (eps, eta) pair of arrays.

    With eps = 2 sin(a/2), eta = 2 sin(b/2), 0 <= a, b <= pi, the relation reads
    sin^2 a + sin^2 b + 2 cos(u0) sin a sin b >= sin^2 u0 with sin(u0) = c, and its boundary consists of the
    arcs (a, b) = (u, u0 - u), (pi - u, u0 - u), (u, pi - u0 + u), (pi - u, pi - u0 + u), 0 <= u <= u0.
    The first arc bounds the forbidden region at the origin; the other three bound the forbidden regions at
    the corners (2, 0), (0, 2) and (2, 2).  For c = 1 the arcs join into a closed curve, the image of the circle
    (eps^2 - 2)^2 + (eta^2 - 2)^2 = 4.
    """
    if c <= 0:
        return []
    u0 = np.arcsin(min(c, 1.0))
    u = np.linspace(0.0, u0, n)
    arcs = []
    for a, b in ((u, u0 - u), (np.pi - u, u0 - u), (u, np.pi - u0 + u), (np.pi - u, np.pi - u0 + u)):
        arcs.append((2 * np.sin(a / 2), 2 * np.sin(b / 2)))
    return arcs
