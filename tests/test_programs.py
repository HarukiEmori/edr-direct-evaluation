"""Programs: packing with mid-circuit measurement and reset, parsing, cost, and the Nexus workflow (offline)."""
import json
import os
import sys
import types

import numpy as np
import pytest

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
        self.QuantinuumConfig = lambda device_name, **options: ns(device_name=device_name, **options)
        info = ns(n_nodes=56, version="0", gate_set=[ns(name="PhasedX"), ns(name="ZZPhase")],
                  misc=dict(system_type="emulator", connectivity="all-to-all", n_gate_zones="4",
                            noise_specs=dict(date="2026-09-10", p2=1.2e-3)))
        self.devices = ns(IssuerEnum=ns(QUANTINUUM="quantinuum"),
                          get_all=lambda issuers: [ns(device_name="reimei-E", backend_info=info)],
                          status=lambda config: "DeviceStateEnum.ONLINE")

    def _upload(self, circuit, name, project):
        ref = types.SimpleNamespace(id=f"ref-{len(self.programs)}")
        self.programs[ref.id] = circuit
        return ref

    def start_execute_job(self, programs, n_shots, backend_config, name, project, max_cost):
        job = types.SimpleNamespace(id=f"job-{len(self.jobs)}")
        self.jobs[job.id] = dict(refs=programs, shots=n_shots, name=name, config=backend_config)
        return job


def _install_fake_service(monkeypatch) -> _FakeNexus:
    """Put the stand-in in the place of qnexus; the shots of a job are sampled with a seed that depends on the job."""
    from pytket.extensions.qiskit import AerBackend

    fake = _FakeNexus()
    backend = AerBackend()

    def results(job):
        out = []
        seed = 1 + sorted(fake.jobs).index(job.id)
        for ref, shots in zip(fake.jobs[job.id]["refs"], fake.jobs[job.id]["shots"]):
            circ = backend.get_compiled_circuit(fake.programs[ref.id], optimisation_level=0)
            res = backend.run_circuit(circ, n_shots=shots, seed=seed)
            out.append(types.SimpleNamespace(get_input=lambda ref=ref: ref, download_result=lambda res=res: res))
        return out

    status = types.SimpleNamespace(status="JobStatusEnum.COMPLETED", queued_time=None, running_time=None, completed_time=None)
    fake.jobs_ns = types.SimpleNamespace(get=lambda id: types.SimpleNamespace(id=id), status=lambda job: status,
                                         results=results, cost=lambda job: 12.5)
    module = types.ModuleType("qnexus")
    for attr in ("projects", "context", "circuits", "devices", "QuantinuumConfig", "start_execute_job"):
        setattr(module, attr, getattr(fake, attr))
    module.jobs = fake.jobs_ns
    monkeypatch.setitem(sys.modules, "qnexus", module)
    return fake


def test_submit_and_collect_with_a_fake_service(tmp_path, monkeypatch):
    from edur import nexus

    fake = _install_fake_service(monkeypatch)

    pts = dataset("hw-weak")[:6]
    out_dir = str(tmp_path / "campaign")
    plan = nexus.plan(pts, 200, out_dir)
    assert plan["n_submit"] == len(circuits_of(pts)) and plan["cost_estimate"] > 0
    manifest = nexus.submit(pts, 200, "reimei-E", out_dir, name="test")
    assert manifest["state"] == "submitted" and manifest["n_circuits"] == plan["n_submit"]
    # the programs consist of native gates: the optimization of the platform is switched off explicitly and recorded
    assert fake.jobs[manifest["job_id"]]["config"].no_opt is True and manifest["no_opt"] is True
    # the record of the device is asked at the start of the submission and stored next to the manifest
    record = json.load(open(os.path.join(out_dir, f"device-{manifest['job_name']}.json")))
    assert record["state"] == "ONLINE" and record["n_qubits"] == 56 and record["noise_specs"]["date"] == "2026-09-10"
    assert manifest["device_state"] == "ONLINE" and manifest["device_noise_date"] == "2026-09-10"
    with pytest.raises(KeyError):
        nexus.device_record("no-such-device")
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


def test_repetition_of_a_job_with_a_fake_service(tmp_path, monkeypatch):
    """A repetition sends the programs of the recorded job again and is evaluated with the circuits it shares."""
    import importlib.util

    from edur import nexus

    fake = _install_fake_service(monkeypatch)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    spec = importlib.util.spec_from_file_location("nexus_collect", os.path.join(root, "scripts", "nexus_collect.py"))
    collect_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collect_script)
    monkeypatch.setattr(collect_script.provenance, "show", lambda *a, **k: None)

    pts = dataset("hw-pure-anti")
    earlier = [p for p in pts if p.quantity == "err"] + [p for p in dataset("hw-core")
                                                         if (p.method, p.quantity, p.correction) == ("tsm", "dist", "anti")]
    first_dir, repeat_dir, shots = str(tmp_path / "first"), str(tmp_path / "repeat"), 200
    nexus.submit(earlier, shots, "reimei-E", first_dir, name="earlier")
    nexus.collect(first_dir)
    original = nexus.submit(pts, shots, "reimei-E", first_dir, name="hw-pure-anti")
    nexus.collect(first_dir)
    assert original["n_circuits"] == 20 and original["n_programs"] == 2    # the disturbance circuits of the pure state
    original = json.load(open(os.path.join(first_dir, f"manifest-{original['job_name']}.json")))

    plan = nexus.plan(pts, shots, repeat_dir, repeat=original)
    assert [[s.key for s in prog] for prog in plan["programs"]] == [prog["keys"] for prog in original["programs"]]
    assert plan["cost_estimate"] == pytest.approx(original["cost_estimate"])
    assert nexus.plan(pts, shots, first_dir, repeat=original)["n_submit"] == 0    # stored there: not in the same campaign
    with pytest.raises(ValueError):
        nexus.plan(dataset("hw-weak"), shots, repeat_dir, repeat=original)         # the job is not part of that data set
    before = len(fake.programs)
    manifest = nexus.submit(pts, shots, "reimei-E", repeat_dir, name="hw-pure-anti", repeat=original)
    assert manifest["repeat_of"] == dict(job_name=original["job_name"], job_id=original["job_id"])
    assert [prog["keys"] for prog in manifest["programs"]] == [prog["keys"] for prog in original["programs"]]
    assert (manifest["segments"], manifest["seed"]) == (original["segments"], original["seed"])
    sent = list(fake.programs.values())[before:]                                   # gate for gate the recorded programs
    recorded = [fake.programs[prog["ref_id"]] for prog in original["programs"]]
    assert [[str(c) for c in p.get_commands()] for p in sent] == [[str(c) for c in p.get_commands()] for p in recorded]
    assert nexus.submit(pts, shots, "reimei-E", repeat_dir, name="hw-pure-anti", repeat=original) is None   # pending
    assert nexus.collect(repeat_dir)[0]["state"] == "collected"

    assert collect_script.evaluate_set(repeat_dir, "hw-pure-anti") is None         # the shared circuits are not there
    res = collect_script.evaluate_set(repeat_dir, "hw-pure-anti", first_dir)
    assert res["meta"]["n_points"] == 15 and res["meta"]["n_circuits"] == 25 and res["meta"]["base"] == "first"
    assert {r["quantity"] for r in res["points"]} == {"dist"}
    assert sorted(j.get("repeat_of", "") for j in res["meta"]["jobs"]) == ["", original["job_name"]]
    first, _ = nexus.counts_of(first_dir, pts)
    own, _ = nexus.counts_of(repeat_dir, pts)
    repeated = {key for prog in original["programs"] for key in prog["keys"]}
    assert set(own) == repeated
    for key, n in res["counts"].items():                   # the repeated circuits from the repetition, the rest from the base
        assert np.array_equal(n, own[key] if key in repeated else first[key])
    assert any(not np.array_equal(own[key], first[key]) for key in repeated)       # a new execution, not a copy
    for r, p in zip(res["points"], [p for p in pts if p.quantity == "dist"]):
        assert abs(r["estimate"] - p.exact) < 6 * r["se"] + 0.05
