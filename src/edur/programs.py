"""Packing of circuits into programs for a trapped-ion device with mid-circuit measurement and reset.

A program runs several circuits one after another on the same four qubits.  After each circuit the
qubits that carry its outcome are measured into their own classical bits, and all qubits used by the
circuit are reset before the next circuit starts (qubit reuse).  One shot of a program therefore gives
one outcome for each of its circuits.  Packing reduces the number of programs and with it the fixed
cost per program.  The circuits are written in the native gates ``PhasedX``, ``Rz`` and ``ZZPhase``,
so that no compilation job is needed.

Cost model (hardware quantum credits of Quantinuum systems)::

    HQC = 5 + C (N_1q + 10 N_2q + 5 N_m) / 5000

for a program with C shots, N_1q one-qubit gates, N_2q two-qubit gates, and N_m state preparations,
measurements and resets.  ``Rz`` gates are counted as one-qubit gates, which makes the estimate an
upper bound if the device does not charge for them.
"""
from __future__ import annotations

import numpy as np
from pytket import Bit, Circuit, OpType, Qubit

from .circuits import CircuitSpec, native_circuit

__all__ = ["MAX_REGISTER_WIDTH", "pack", "build_program", "program_bits", "program_cost", "parse_shots",
           "run_program_aer", "circuit_cost_per_shot"]

MAX_REGISTER_WIDTH = 64      # wider classical registers are rejected by the backend


def pack(specs: list, segments: int, seed: int | None = 0) -> list:
    """Split the circuits into programs of at most ``segments`` circuits, in a random order (fixed by ``seed``).

    The random order spreads the circuits of the different methods and settings over the programs, so that a
    slow drift of the device does not act on one method or one setting only.
    """
    order = list(range(len(specs)))
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    return [[specs[i] for i in order[s:s + segments]] for s in range(0, len(order), segments)]


def program_bits(specs: list) -> list:
    """Classical bits of a program in measurement order, spread over registers of at most 64 bits."""
    total = sum(len(s.measured) for s in specs)
    return [Bit(f"c{i // MAX_REGISTER_WIDTH}", i % MAX_REGISTER_WIDTH) for i in range(total)]


def build_program(specs: list, name: str = "program") -> Circuit:
    """pytket circuit that runs ``specs`` one after another with measurements and resets in between."""
    c = Circuit(4, name=name)
    bits = program_bits(specs)
    for r in range((len(bits) + MAX_REGISTER_WIDTH - 1) // MAX_REGISTER_WIDTH):
        c.add_c_register(f"c{r}", min(MAX_REGISTER_WIDTH, len(bits) - r * MAX_REGISTER_WIDTH))
    pos = 0
    for i, spec in enumerate(specs):
        for cmd in native_circuit(spec).get_commands():
            c.add_gate(cmd.op, [q.index[0] for q in cmd.qubits])
        for q in spec.measured:
            c.Measure(Qubit(q), bits[pos])
            pos += 1
        if i < len(specs) - 1:
            for q in spec.qubits:
                c.add_gate(OpType.Reset, [q])
    return c


def _counts(spec: CircuitSpec) -> tuple:
    c = native_circuit(spec)
    n1 = c.n_gates_of_type(OpType.PhasedX) + c.n_gates_of_type(OpType.Rz)
    n2 = c.n_gates_of_type(OpType.ZZPhase)
    return n1, n2


def circuit_cost_per_shot(spec: CircuitSpec) -> float:
    """Variable cost of one circuit inside a program, per shot (its gates, measurements, and the reset of its qubits)."""
    n1, n2 = _counts(spec)
    nm = len(spec.measured) + len(spec.qubits)
    return (n1 + 10 * n2 + 5 * nm) / 5000.0


def program_cost(specs: list, shots: int) -> float:
    """HQC estimate of one program (see the module docstring)."""
    n1 = n2 = nm = 0
    used = set()
    for i, s in enumerate(specs):
        a, b = _counts(s)
        n1, n2 = n1 + a, n2 + b
        nm += len(s.measured)
        if i < len(specs) - 1:
            nm += len(s.qubits)
        used |= set(s.qubits)
    nm += len(used)                                 # initial preparation of the qubits of the program
    return 5.0 + shots * (n1 + 10 * n2 + 5 * nm) / 5000.0


def parse_shots(specs: list, table: np.ndarray) -> dict:
    """{circuit key: (n_shots, n_bits) table} from the (n_shots, total bits) table of a program."""
    table = np.asarray(table, dtype=np.uint8)
    out, pos = {}, 0
    for s in specs:
        n = len(s.measured)
        out[s.key] = table[:, pos:pos + n].copy()
        pos += n
    if pos != table.shape[1]:
        raise ValueError(f"program returned {table.shape[1]} bits, expected {pos}")
    return out


def run_program_aer(specs: list, shots: int, seed: int = 0) -> dict:
    """Run a packed program on the noiseless Aer simulator (offline check of the program path)."""
    from pytket.extensions.qiskit import AerBackend

    backend = AerBackend()
    prog = backend.get_compiled_circuit(build_program(specs), optimisation_level=0)
    res = backend.run_circuit(prog, n_shots=shots, seed=seed)
    table = np.asarray(res.get_shots(cbits=program_bits(specs)), dtype=np.uint8)
    return parse_shots(specs, table)
