"""Submission of data sets to Quantinuum devices and emulators through Quantinuum Nexus (``qnexus``).

The work is split into two steps, because a job may wait in the queue of a device for a long time:

``submit``   packs the distinct circuits of a data set into programs, uploads them, starts ONE execute
             job, and writes a manifest (job identifier, programs, circuit keys, shots, device, time,
             commit of this repository) to the campaign directory.  Circuits whose shots are already
             stored in the campaign directory are not submitted again.
``collect``  asks for the status of the jobs of the manifests; for every completed job it downloads the
             shots, stores one table per circuit, and records the cost and the times.

A campaign directory (``results/<campaign>/``) holds

``manifest-*.json``   one per job
``device-*.json``     record of the device asked from the platform when a job is submitted (state, qubits,
                      error rates with their date, benchmarks)
``backend-*.json``    snapshot of the device returned with the results of a job (error rates, gate set)
``shots/<hash>.npz``  shot table (n_shots, n_bits) of one circuit; ``index.json`` maps circuit keys to files
``jobs.jsonl``        log of submissions and completions

Logging in (``qnx login``) is done by the user in a terminal; this module never handles credentials.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

from . import provenance
from .circuits import CircuitSpec
from .design import circuits_of
from .estimators import counts_from_shots
from .programs import build_program, pack, parse_shots, program_bits, program_cost

__all__ = ["login_status", "device_record", "plan", "submit", "status", "collect", "refresh_backends", "load_shots",
           "counts_of", "programs_of", "REAL_DEVICES"]

REAL_DEVICES = ("reimei",)       # devices that are quantum processors (everything else here is an emulator or checker)


def login_status() -> str:
    """Whether the stored Nexus login works, as a sentence.  The account is not shown."""
    try:
        import qnexus as qnx

        qnx.projects.get_all().count()
    except Exception as exc:
        return f"Nexus login: NOT valid ({type(exc).__name__}).  Run `qnx login` in a terminal."
    return "Nexus login: valid"


def device_record(device: str) -> dict:
    """Record of ``device`` as the platform reports it now: state, qubits, gate zones, error rates and benchmarks.

    The error rates carry the date of the calibration they come from (``noise_specs["date"]``), which can be
    older than the day of the request.  The record is asked at the start of every submission, see :func:`submit`.
    """
    import qnexus as qnx

    found = [d for d in qnx.devices.get_all(issuers=[qnx.devices.IssuerEnum.QUANTINUUM]) if d.device_name == device]
    if not found:
        raise KeyError(f"device {device!r} is not listed by the platform")
    info = found[0].backend_info
    misc = dict(info.misc or {})
    try:
        state = str(qnx.devices.status(qnx.QuantinuumConfig(device_name=device))).split(".")[-1]
    except Exception as exc:                       # the state is informative only
        state = f"unavailable ({type(exc).__name__})"
    keys = ("system_type", "connectivity", "n_gate_zones", "max_n_shots", "max_classical_register_width", "batching",
            "emulator", "syntax_checker", "noise_specs", "benchmarks")
    return dict(device=device, asked=provenance.now(), state=state, n_qubits=int(info.n_nodes),
                gate_set=sorted(g.name for g in info.gate_set), backend_version=info.version,
                **{k: misc[k] for k in keys if k in misc})


def _hash(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:20]


def _index_path(out_dir: str) -> str:
    return os.path.join(out_dir, "shots", "index.json")


def _load_index(out_dir: str) -> dict:
    path = _index_path(out_dir)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _log(out_dir: str, record: dict) -> None:
    with open(os.path.join(out_dir, "jobs.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def _pending_keys(out_dir: str) -> set:
    """Circuit keys of the manifests whose job has not been collected (and has not failed)."""
    keys = set()
    for path in glob.glob(os.path.join(out_dir, "manifest-*.json")):
        with open(path) as f:
            m = json.load(f)
        if m.get("state") in ("submitted",):
            for prog in m["programs"]:
                keys.update(prog["keys"])
    return keys


def programs_of(manifest: dict) -> list:
    """The programs of a recorded job, each as the list of its circuits in the recorded order."""
    return [[_spec_from(manifest["specs"][k]) for k in prog["keys"]] for prog in manifest["programs"]]


def plan(points: list, shots: int, out_dir: str, segments: int = 12, seed: int = 0, like: str | None = None,
         repeat: dict | None = None) -> dict:
    """What a submission would contain: programs, circuits, shots and the cost estimate (nothing is sent).

    With ``like`` (another campaign directory) the circuits stored there are left out as well, so that a checker
    or an emulator receives exactly the programs that a submission to that campaign would contain.

    With ``repeat`` (the manifest of an earlier job of the data set) the submission consists of the programs of
    that job, circuit for circuit in the recorded order, and of nothing else.  A repetition belongs in a campaign
    directory of its own: nothing is planned if one of its circuits is already stored or pending in ``out_dir``.
    """
    specs = circuits_of(points)
    done = set(_load_index(out_dir)) if os.path.isdir(out_dir) else set()
    if like is not None:
        done |= set(_load_index(like))
    pending = _pending_keys(out_dir) if os.path.isdir(out_dir) else set()
    if repeat is None:
        todo = [s for s in specs if s.key not in done and s.key not in pending]
        programs = pack(todo, segments, seed)
    else:
        programs = programs_of(repeat)
        todo = [s for prog in programs for s in prog]
        if not {s.key for s in todo} <= {s.key for s in specs}:
            raise ValueError(f"the job {repeat['job_name']} contains circuits that do not belong to the data set")
        if any(s.key in done or s.key in pending for s in todo):
            programs, todo = [], []
    cost = [program_cost(p, shots) for p in programs]
    return dict(n_points=len(points), n_circuits=len(specs), n_stored=sum(s.key in done for s in specs),
                n_pending=sum(s.key in pending for s in specs), n_submit=len(todo), n_programs=len(programs),
                shots=shots, circuit_shots=len(todo) * shots, cost_estimate=float(sum(cost)), programs=programs,
                program_costs=cost)


def submit(points: list, shots: int, device: str, out_dir: str, name: str, project: str = "edur",
           segments: int = 12, seed: int = 0, cost_margin: float = 2.0, allow_dirty: bool = False,
           like: str | None = None, repeat: dict | None = None) -> dict | None:
    """Start one execute job with the circuits of ``points`` that are neither stored nor pending.

    Returns the manifest, or ``None`` if nothing had to be submitted.  For a quantum processor the working
    tree must equal the commit (so that the record identifies the program), unless ``allow_dirty`` is set.
    With ``repeat`` (the manifest of an earlier job) the job consists of the programs of that job, see :func:`plan`.
    """
    import qnexus as qnx

    os.makedirs(os.path.join(out_dir, "shots"), exist_ok=True)
    if repeat is not None:                         # the programs are taken as recorded, so the record keeps their packing
        segments, seed = repeat["segments"], repeat["seed"]
    p = plan(points, shots, out_dir, segments, seed, like, repeat)
    if not p["n_submit"]:
        return None
    prog_info = provenance.program_info()
    if device in REAL_DEVICES and prog_info["modified"] and not allow_dirty:
        raise RuntimeError("uncommitted changes: commit before submitting to a quantum processor "
                           f"({', '.join(prog_info['modified'][:5])})")
    project_ref = qnx.projects.get_or_create(name=project)
    qnx.context.set_active_project(project_ref)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    job_name = f"{name}-{device}-{stamp}"
    record = device_record(device)                 # the device as reported at the start of the run
    with open(os.path.join(out_dir, f"device-{job_name}.json"), "w") as f:
        json.dump(record, f, indent=1, default=str)
    refs = [qnx.circuits.upload(circuit=build_program(prog, f"{job_name}-p{j:03d}"), name=f"{job_name}-p{j:03d}",
                                project=project_ref) for j, prog in enumerate(p["programs"])]
    max_cost = [float(np.ceil(cost_margin * c)) for c in p["program_costs"]]
    # the programs consist of native gates only, so that the platform must not optimize them (``no_opt``)
    job = qnx.start_execute_job(programs=refs, n_shots=[int(shots)] * len(refs),
                                backend_config=qnx.QuantinuumConfig(device_name=device, no_opt=True), name=job_name,
                                project=project_ref, max_cost=max_cost)
    manifest = dict(
        name=name, job_name=job_name, job_id=str(job.id), device=device, project=project, shots=int(shots),
        submitted=provenance.now(), state="submitted", no_opt=True, n_circuits=p["n_submit"], n_programs=p["n_programs"],
        circuit_shots=p["circuit_shots"], cost_estimate=p["cost_estimate"], max_cost=float(sum(max_cost)),
        segments=segments, seed=seed, program=prog_info, environment=provenance.environment_info(),
        device_state=record["state"], device_noise_date=(record.get("noise_specs") or {}).get("date"),
        programs=[dict(ref_id=str(r.id), keys=[s.key for s in prog], cost_estimate=c)
                  for r, prog, c in zip(refs, p["programs"], p["program_costs"])],
        specs={s.key: _spec_dict(s) for prog in p["programs"] for s in prog},
    )
    if repeat is not None:
        manifest["repeat_of"] = dict(job_name=repeat["job_name"], job_id=repeat["job_id"])
    path = os.path.join(out_dir, f"manifest-{job_name}.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1)
    _log(out_dir, dict(event="submitted", job_name=job_name, job_id=manifest["job_id"], device=device, shots=int(shots),
                       programs=p["n_programs"], circuits=p["n_submit"], cost_estimate=p["cost_estimate"],
                       commit=prog_info["commit"], modified=bool(prog_info["modified"]), time=manifest["submitted"],
                       device_state=manifest["device_state"], device_noise_date=manifest["device_noise_date"],
                       **({"repeat_of": repeat["job_name"]} if repeat is not None else {})))
    return manifest


def _spec_dict(s: CircuitSpec) -> dict:
    from dataclasses import asdict

    return asdict(s)


def _spec_from(d: dict) -> CircuitSpec:
    return CircuitSpec(**d)


def _iso(t):
    return None if t is None else t.isoformat(timespec="seconds")


def status(out_dir: str) -> list:
    """Status of the jobs of all manifests in ``out_dir`` (asks Nexus for the jobs that are not collected)."""
    import qnexus as qnx

    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "manifest-*.json"))):
        with open(path) as f:
            m = json.load(f)
        row = dict(job_name=m["job_name"], device=m["device"], state=m["state"], circuits=m["n_circuits"],
                   shots=m["shots"], cost_estimate=round(m["cost_estimate"], 1), submitted=m["submitted"])
        if m["state"] == "submitted":
            try:
                st = qnx.jobs.status(qnx.jobs.get(id=m["job_id"]))
                row.update(nexus_status=str(st.status).split(".")[-1], queued=_iso(st.queued_time),
                           running=_iso(st.running_time), completed=_iso(st.completed_time))
                pos = getattr(st, "queue_position", None)
                if pos is not None:
                    row["queue_position"] = pos
            except Exception as exc:
                row.update(nexus_status=f"unavailable ({type(exc).__name__})")
        else:
            row.update(nexus_status=m.get("nexus_status"), cost=m.get("cost"), completed=m.get("completed"))
        rows.append(row)
    return rows


def _save_backend(out_dir: str, job_name: str, result) -> dict:
    """Store the device record returned with a result: error rates, gate set, number and connectivity of the qubits."""
    backend = result.download_backend_info()
    info = backend.to_dict()
    arch = info.pop("architecture", None)          # the list of all qubits is replaced by their number
    if isinstance(arch, dict) and "nodes" in arch:
        info["n_qubits"] = len(arch["nodes"])
    info["connectivity"] = type(backend.architecture).__name__
    with open(os.path.join(out_dir, f"backend-{job_name}.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    return info


def refresh_backends(out_dir: str) -> list:
    """Download the device records of all collected jobs again (the shots are not touched)."""
    import qnexus as qnx

    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "manifest-*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m["state"] != "collected":
            continue
        by_input = {str(r.get_input().id): r for r in qnx.jobs.results(qnx.jobs.get(id=m["job_id"]))}
        info = _save_backend(out_dir, m["job_name"], by_input[m["programs"][0]["ref_id"]])
        rows.append((m["job_name"], info.get("n_qubits"), info.get("connectivity")))
    return rows


def collect(out_dir: str) -> list:
    """Download the shots of every completed job that is not collected yet.  Returns the status rows."""
    import qnexus as qnx

    index = _load_index(out_dir)
    for path in sorted(glob.glob(os.path.join(out_dir, "manifest-*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m["state"] != "submitted":
            continue
        job = qnx.jobs.get(id=m["job_id"])
        st = qnx.jobs.status(job)
        state = str(st.status).split(".")[-1]
        if state in ("ERROR", "CANCELLED", "TERMINATED", "DEPLETED"):
            m.update(state="failed", nexus_status=state, finished=provenance.now())
            _log(out_dir, dict(event="failed", job_name=m["job_name"], job_id=m["job_id"], status=state,
                               time=provenance.now()))
        elif state == "COMPLETED":
            by_input = {str(r.get_input().id): r for r in qnx.jobs.results(job)}
            tables = {}                            # every table of the job is checked before any is stored
            for prog in m["programs"]:
                specs = [_spec_from(m["specs"][k]) for k in prog["keys"]]
                res = by_input[prog["ref_id"]].download_result()
                table = np.asarray(res.get_shots(cbits=program_bits(specs)), dtype=np.uint8)
                if table.shape[0] != int(m["shots"]):   # a completed job can still return an incomplete table
                    raise ValueError(f"{m['job_name']}: program {prog['ref_id']} returned {table.shape[0]} shots, "
                                     f"requested {m['shots']}; nothing of this job was stored")
                tables.update(parse_shots(specs, table))
            for key, shots in tables.items():
                fname = _hash(key) + ".npz"
                np.savez_compressed(os.path.join(out_dir, "shots", fname), shots=shots)
                index[key] = dict(file=fname, job_id=m["job_id"], device=m["device"], shots=int(len(shots)))
            try:
                cost = float(qnx.jobs.cost(job))
            except Exception:
                cost = None
            try:                                   # snapshot of the device at execution (error rates, gate set)
                _save_backend(out_dir, m["job_name"], by_input[m["programs"][0]["ref_id"]])
            except Exception as exc:               # the shots are stored; the record can be downloaded again
                print(f"{m['job_name']}: the record of the device was not stored ({type(exc).__name__}: {exc}); "
                      f"download it again with nexus.refresh_backends", file=sys.stderr)
            m.update(state="collected", nexus_status=state, cost=cost, queued=_iso(st.queued_time),
                     running=_iso(st.running_time), completed=_iso(st.completed_time), collected=provenance.now())
            _log(out_dir, dict(event="completed", job_name=m["job_name"], job_id=m["job_id"], cost=cost,
                               queued=m["queued"], running=m["running"], completed=m["completed"], time=provenance.now()))
            with open(_index_path(out_dir), "w") as f:
                json.dump(index, f, indent=1)
        else:
            continue
        with open(path, "w") as f:
            json.dump(m, f, indent=1)
    return status(out_dir)


def load_shots(out_dir: str, spec: CircuitSpec) -> np.ndarray:
    """Stored shot table of one circuit."""
    entry = _load_index(out_dir)[spec.key]
    return np.load(os.path.join(out_dir, "shots", entry["file"]))["shots"]


def counts_of(out_dir: str, points: list) -> tuple:
    """(counts, missing): counts of the stored circuits of ``points`` and the points that lack a circuit."""
    index = _load_index(out_dir)
    counts, missing = {}, []
    for p in points:
        ok = True
        for s in p.specs:
            if s.key in counts:
                continue
            if s.key not in index:
                ok = False
                continue
            counts[s.key] = counts_from_shots(s, np.load(os.path.join(out_dir, "shots", index[s.key]["file"]))["shots"])
        if not ok:
            missing.append(p)
    return counts, missing
