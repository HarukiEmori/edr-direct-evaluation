"""Programs: packing with mid-circuit measurement and reset, parsing, cost, and the Nexus workflow (offline)."""
import json
import os
import sys
import types

import numpy as np

from edur import circuits as C, estimators as Es, programs as Pg
from edur.design import circuits_of, dataset


def test_packed_programs_on_aer_match_the_exact_distributions():
    specs = circuits_of(dataset("hw-weak") + dataset("hw-tilted"))[:20]
    progs = Pg.pack(specs, 10, seed=0)
    assert sum(len(p) for p in progs) == len(specs)
    shots = 3000
    for prog in progs:
        tables = Pg.run_program_aer(prog, shots, seed=7)
        for s in prog:
            freq = Es.counts_from_shots(s, tables[s.key]) / shots
            exact = C.exact_distribution(s)
            assert np.all(np.abs(freq - exact) < 5.5 * np.sqrt(np.maximum(exact * (1 - exact), 1e-4) / shots))


def test_program_structure_and_cost():
    specs = circuits_of(dataset("hw-core"))[:30]
    prog = Pg.build_program(specs)
    names = {cmd.op.type.name for cmd in prog.get_commands()}
    assert names <= {"PhasedX", "Rz", "ZZPhase", "Measure", "Reset"}
    assert all(r.size <= Pg.MAX_REGISTER_WIDTH for r in prog.c_registers)
    assert len(Pg.program_bits(specs)) == sum(len(s.measured) for s in specs)
    c1, c2 = Pg.program_cost(specs, 100), Pg.program_cost(specs, 200)
    assert c1 > 5 and abs((c2 - 5) - 2 * (c1 - 5)) < 1e-9


def test_parse_shots_roundtrip():
    specs = circuits_of(dataset("hw-weak"))[:5]
    total = sum(len(s.measured) for s in specs)
    table = np.random.default_rng(0).integers(0, 2, size=(50, total))
    parts = Pg.parse_shots(specs, table)
    assert np.array_equal(np.concatenate([parts[s.key] for s in specs], axis=1), table)


class _FakeNexus:
    """Minimal stand-in for qnexus: jobs complete immediately with shots sampled from the exact distributions."""

    def __init__(self):
        self.programs, self.jobs = {}, {}
        ns = types.SimpleNamespace
        self.projects = ns(get_or_create=lambda name: ns(name=name), get_all=lambda: ns(count=lambda: 1))
        self.context = ns(set_active_project=lambda p: None)
        self.circuits = ns(upload=self._upload)
        self.jobs_api = None
        self.QuantinuumConfig = lambda device_name: ns(device_name=device_name)

    def _upload(self, circuit, name, project):
        ref = types.SimpleNamespace(id=f"ref-{len(self.programs)}")
        self.programs[ref.id] = circuit
        return ref

    def start_execute_job(self, programs, n_shots, backend_config, name, project, max_cost):
        job = types.SimpleNamespace(id=f"job-{len(self.jobs)}")
        self.jobs[job.id] = dict(refs=programs, shots=n_shots, name=name)
        return job


def test_submit_and_collect_with_a_fake_service(tmp_path, monkeypatch):
    from pytket.extensions.qiskit import AerBackend

    from edur import nexus

    fake = _FakeNexus()
    backend = AerBackend()

    def results(job):
        out = []
        for ref, shots in zip(fake.jobs[job.id]["refs"], fake.jobs[job.id]["shots"]):
            circ = backend.get_compiled_circuit(fake.programs[ref.id], optimisation_level=0)
            res = backend.run_circuit(circ, n_shots=shots, seed=1)
            out.append(types.SimpleNamespace(get_input=lambda ref=ref: ref, download_result=lambda res=res: res))
        return out

    status = types.SimpleNamespace(status="JobStatusEnum.COMPLETED", queued_time=None, running_time=None, completed_time=None)
    fake.jobs_ns = types.SimpleNamespace(get=lambda id: types.SimpleNamespace(id=id), status=lambda job: status,
                                         results=results, cost=lambda job: 12.5)
    module = types.ModuleType("qnexus")
    for attr in ("projects", "context", "circuits", "QuantinuumConfig", "start_execute_job"):
        setattr(module, attr, getattr(fake, attr))
    module.jobs = fake.jobs_ns
    monkeypatch.setitem(sys.modules, "qnexus", module)

    pts = dataset("hw-weak")[:6]
    out_dir = str(tmp_path / "campaign")
    plan = nexus.plan(pts, 200, out_dir)
    assert plan["n_submit"] == len(circuits_of(pts)) and plan["cost_estimate"] > 0
    manifest = nexus.submit(pts, 200, "reimei-E", out_dir, name="test")
    assert manifest["state"] == "submitted" and manifest["n_circuits"] == plan["n_submit"]
    assert nexus.submit(pts, 200, "reimei-E", out_dir, name="test") is None          # pending: nothing is resubmitted
    rows = nexus.collect(out_dir)
    assert rows[0]["state"] == "collected" and rows[0]["cost"] == 12.5
    counts, missing = nexus.counts_of(out_dir, pts)
    assert not missing
    for p in pts:
        est, se = Es.estimate_from_counts(p.specs, counts, p.mean_o)
        assert abs(est - p.exact) < 6 * se + 0.05
    assert nexus.plan(pts, 200, out_dir)["n_submit"] == 0                             # stored: nothing left to submit
    log = [json.loads(line) for line in open(os.path.join(out_dir, "jobs.jsonl"))]
    assert [r["event"] for r in log] == ["submitted", "completed"]
