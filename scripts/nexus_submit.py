#!/usr/bin/env python
"""Submit data sets to a Quantinuum device or emulator through Quantinuum Nexus.

    python scripts/nexus_submit.py --sets hw-core --device reimei-E --shots 500                 # dry run: plan and cost
    python scripts/nexus_submit.py --sets hw-core --device reimei-E --shots 500 --submit        # emulator
    python scripts/nexus_submit.py --sets hw-core --device reimei --shots 500 --submit --confirm-hardware
    python scripts/nexus_submit.py --sets hw-pure-anti --device reimei --campaign reimei-repeat \
        --repeat reimei/hw-pure-anti-reimei-20261214-033138 --submit --confirm-hardware      # the same programs again

Each data set becomes one execute job; circuits that are already stored or pending in the campaign directory
``results/<campaign>/`` (default: the device name) are not submitted again.  Without ``--submit`` nothing is sent.
With ``--repeat CAMPAIGN/JOB`` the job consists of the programs of that recorded job, circuit for circuit in the
recorded order; the repetition is kept in a campaign directory of its own (``--campaign``).
A quantum processor additionally requires ``--confirm-hardware``, a clean working tree (the job record stores the
commit), and an estimated cost below ``--max-cost``.  Run ``qnx login`` in a terminal beforehand.
Results are fetched later with ``scripts/nexus_collect.py``.
"""
from __future__ import annotations

import argparse
import json
import os

from edur import nexus, provenance
from edur.design import dataset


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--device", required=True, help="reimei (processor), reimei-E (emulator), reimei-SC (syntax checker)")
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--campaign", default=None, help="sub-directory of results/ (default: the device name)")
    ap.add_argument("--project", default="edur")
    ap.add_argument("--segments", type=int, default=12, help="circuits per program")
    ap.add_argument("--max-cost", type=float, default=600.0, help="refuse a job whose estimate exceeds this many HQC")
    ap.add_argument("--like", default=None, help="also leave out the circuits stored in this campaign, so that a checker "
                                                 "or an emulator receives the programs a submission to it would contain")
    ap.add_argument("--repeat", default=None, metavar="CAMPAIGN/JOB",
                    help="submit the programs of this recorded job again (one data set, a campaign directory of its own)")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--confirm-hardware", action="store_true")
    a = ap.parse_args(argv)
    out_dir = os.path.join(provenance.ROOT, "results", a.campaign or a.device)
    like = os.path.join(provenance.ROOT, "results", a.like) if a.like else None
    repeat = None
    if a.repeat:
        campaign, job = a.repeat.split("/", 1)
        source_dir = os.path.join(provenance.ROOT, "results", campaign)
        with open(os.path.join(source_dir, f"manifest-{job}.json")) as f:
            repeat = json.load(f)
        if len(a.sets) != 1 or a.sets[0] != repeat["name"]:
            raise SystemExit(f"--repeat needs --sets {repeat['name']}, the data set of the repeated job")
        if os.path.abspath(source_dir) == os.path.abspath(out_dir):
            raise SystemExit("--repeat needs a campaign directory other than that of the repeated job (--campaign)")
    if not a.submit and a.device in nexus.REAL_DEVICES + ("reimei-E",):
        try:                                       # the device as the platform reports it now (nothing is sent)
            rec = nexus.device_record(a.device)
            noise = rec.get("noise_specs") or {}
            print(f"{a.device}: state {rec['state']}, {rec['n_qubits']} qubits, error rates dated {noise.get('date')}")
        except Exception as exc:
            print(f"{a.device}: record not available ({type(exc).__name__})")
    total = 0.0
    for name in a.sets:
        pts = dataset(name)
        p = nexus.plan(pts, a.shots, out_dir, a.segments, like=like, repeat=repeat)
        total += p["cost_estimate"]
        print(f"{name}: {p['n_points']} points, {p['n_circuits']} circuits ({p['n_stored']} stored, {p['n_pending']} pending), "
              f"to submit {p['n_submit']} circuits in {p['n_programs']} programs, {p['circuit_shots']} circuit-shots, "
              f"estimated {p['cost_estimate']:.1f} HQC")
        if not a.submit or not p["n_submit"]:
            continue
        if p["cost_estimate"] > a.max_cost:
            raise SystemExit(f"estimate {p['cost_estimate']:.1f} HQC exceeds --max-cost {a.max_cost}")
        if a.device in nexus.REAL_DEVICES and not a.confirm_hardware:
            raise SystemExit("a quantum processor requires --confirm-hardware")
        m = nexus.submit(pts, a.shots, a.device, out_dir, name=name, project=a.project, segments=a.segments, like=like,
                         repeat=repeat)
        provenance.show(dict(task=f"submission of {name}", entry="scripts/nexus_submit.py", program=m["program"],
                             backend=dict(kind="Quantinuum Nexus", device=m["device"], project=m["project"]),
                             device=dict(state=m["device_state"], error_rates_dated=m["device_noise_date"]),
                             job=dict(name=m["job_name"], id=m["job_id"], programs=m["n_programs"], circuits=m["n_circuits"],
                                      shots=m["shots"], cost_estimate_hqc=round(m["cost_estimate"], 1),
                                      max_cost_hqc=m["max_cost"]),
                             submitted=m["submitted"], manifest=provenance.relative(os.path.join(out_dir, f"manifest-{m['job_name']}.json")),
                             **({"repeat_of": m["repeat_of"]["job_name"]} if "repeat_of" in m else {})),
                        title="Submission record")
    print(f"total estimate of the listed sets: {total:.1f} HQC" + ("" if a.submit else "  (dry run: nothing was sent)"))


if __name__ == "__main__":
    main()
