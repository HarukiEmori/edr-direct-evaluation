"""The numbers of the repetition of a job, with stand-in data in the place of the results of the device."""
import datetime as dt
import glob
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest

from edur import circuits as C, nexus, run as R
from edur.design import dataset
from edur.programs import build_program

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIRST = "hw-pure-anti-reimei-20261214-033138"                     # the job that is repeated
TOP = ("pdm", "dist", 1.0, round(np.pi / 2, 6), "anti")           # the group with the largest mean deviation
SHIFT_MAX = 0.0185                                                # largest shift delta (2 - q) of that group
REPEAT_KEYS = ("repeat_", "TEXT_REPEAT", "_repeat")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _numbers():
    return _script("paper_numbers")


def _stand_in(P, dv, rng, keep=(), completed="2026-12-16T09:00:00+00:00"):
    """Evaluation of a repetition whose shots are sampled from the ideal circuits.

    The circuits in ``keep`` take the counts of the first execution, as do the circuits of other jobs.
    """
    man1 = json.load(open(os.path.join(ROOT, "results", "reimei", f"manifest-{FIRST}.json")))
    keys = {k for prog in man1["programs"] for k in prog["keys"]}
    pts = [p for p in dataset("hw-pure-anti") if any(s.key in keys for s in p.specs)]
    counts = {}
    for p in pts:
        for s in p.specs:
            if s.key in keys and s.key not in keep:
                prob = C.exact_distribution(s)
                assert prob.shape == dv.counts[s.key].shape
                counts[s.key] = rng.multinomial(P.SHOTS, prob.ravel() / prob.sum()).reshape(prob.shape)
            else:
                counts[s.key] = dv.counts[s.key]
    recs = R.evaluate(pts, counts)
    for rec, p in zip(recs, pts):
        rec["var_terms"] = R.per_shot_variance(p)
    job = dict(name="stand-in", id="stand-in", device="reimei", shots=P.SHOTS, completed=completed,
               cost_hqc=98.2, repeat_of=FIRST)
    res = dict(meta=dict(base="reimei", jobs=[job]), counts=counts, points=recs)
    manifest = dict(man1, job_id="stand-in", job_name="stand-in", no_opt=True,
                    repeat_of=dict(job_name=FIRST, job_id=man1["job_id"]))
    snapshot = json.load(open(os.path.join(ROOT, "results", "reimei", f"backend-{FIRST}.json")))
    return res, manifest, snapshot


def test_numbers_of_a_repetition_with_stand_in_data():
    P = _numbers()
    dv = P.Data()
    grp, gstat = P.groups_of(dv, dv.evals(P.MAIN_SETS, distinct=False))
    d1, s1, n1 = gstat[TOP]
    assert n1 == 5 and d1 < -3 * s1                               # the group of the first execution
    name = "|".join(str(x) for x in TOP)

    # shots of the ideal circuits: unbiased estimates
    res, manifest, snapshot = _stand_in(P, dv, np.random.default_rng(1))
    out, checks = P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, res, manifest, snapshot)
    assert len(checks) == 6 and all(ok for _, ok, _ in checks)
    rep = out["_repeat"]
    d2, s2 = rep["groups"][name]["repetition"]
    assert rep["groups"][name]["first"] == pytest.approx([d1, s1])
    assert abs(d2) < 3 * s2 and 0.02 < s2 < 0.05
    assert out["repeat_reading"] == rep["reading"] == P.reading(d2, s2)
    assert out["repeat_case"] == rep["case"] == P.repetition_case(d1, s1, d2, s2)
    assert (out["repeat_n_points"], out["repeat_n_circuits"], out["repeat_date"]) == (15, 20, "December 16, 2026")
    assert rep["difference"] == pytest.approx([d1 - d2, np.hypot(s1, s2)])
    assert rep["mean"] == pytest.approx([(d1 + d2) / 2, np.hypot(s1, s2) / 2])
    assert out["repeat_pdm"] == P.pm(d2, s2) and out["repeat_gap"] == P.pm(abs(d1 - d2), np.hypot(s1, s2))
    assert sorted(rep["groups"]) == sorted("|".join(str(x) for x in (m, *TOP[1:])) for m in P.METHODS)
    # two of the fifteen ideal circuits are deterministic (q = 0 or 4 in the WMM and the PDM): without the errors of
    # the device their sample variance vanishes, and the standardized deviation is taken over the other data points
    assert rep["rms_z"][1] == out["repeat_rms_n"] == 13 and 0.5 < rep["rms_z"][0] < 1.6
    # the sentences of the paper are those of the case; every number in them is a number of the dictionary
    text = out["TEXT_REPEAT_APPENDIX"]
    assert out["repeat_case"] == "not reproduced" and "the deviation is not reproduced, and" in text
    assert "did not reproduce" in out["TEXT_REPEAT_MAIN"] and "was not reproduced" in out["TEXT_REPEAT_ACCURACY"]
    assert all(f"${out[k]}$" in text for k in ("repeat_pdm", "repeat_tsm", "repeat_wmm", "repeat_gap"))
    assert out["repeat_date"] in text and "do not determine" in out["TEXT_REPEAT_CLOSING"]

    # the circuits of the PDM with the counts of the first execution: the same deviation, which the rule reads as reproduced
    pdm = {s.key for e in grp[TOP].values() for s in e["point"].specs}
    out, checks = P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, *_stand_in(P, dv, np.random.default_rng(2), keep=pdm))
    assert all(ok for _, ok, _ in checks)
    assert out["_repeat"]["groups"][name]["repetition"] == pytest.approx([d1, s1])
    assert out["repeat_case"] == "reproduced" and out["repeat_diff"].startswith("+0.000")
    assert "the deviation is reproduced, and the mean of the two executions is" in out["TEXT_REPEAT_APPENDIX"]
    assert " reproduced the deviation" in out["TEXT_REPEAT_MAIN"] and "indicate an effect" in out["TEXT_REPEAT_CLOSING"]
    # a shift as large as the deviation itself would leave the sentence on an effect beyond the shift without support
    assert not P.repetition(dv, grp, gstat, TOP, 0.10, *_stand_in(P, dv, np.random.default_rng(2), keep=pdm))[1][4][1]

    # the data of the first execution passed off as a repetition are refused
    every = {k for prog in manifest["programs"] for k in prog["keys"]}
    out, checks = P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, *_stand_in(P, dv, np.random.default_rng(3), keep=every))
    assert not checks[0][1] and checks[1][1]

    # programs in another order are refused as well
    res, manifest, snapshot = _stand_in(P, dv, np.random.default_rng(4))
    swapped = dict(manifest, programs=manifest["programs"][::-1])
    assert not P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, res, swapped, snapshot)[1][0][1]

    # a record of the device that differs from that of the first execution is reported by the last check
    other = json.loads(json.dumps(snapshot))
    other["misc"]["noise_specs"]["date"] = "2026-12-15"
    checks = P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, res, manifest, other)[1]
    assert not checks[-1][1] and all(ok for _, ok, _ in checks[:-1])


def test_day_of_the_repetition_is_the_day_of_completion_in_utc():
    P = _numbers()
    dv = P.Data()
    grp, gstat = P.groups_of(dv, dv.evals(P.MAIN_SETS, distinct=False))
    for completed, expected in (("2026-12-15T23:40:05+00:00", "December 15, 2026"),
                                ("2026-12-16T08:40:05+09:00", "December 15, 2026"),
                                ("2026-12-16T09:00:00+09:00", "December 16, 2026")):
        stand_in = _stand_in(P, dv, np.random.default_rng(5), completed=completed)
        assert P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, *stand_in)[0]["repeat_date"] == expected
    with pytest.raises(SystemExit, match="no time of completion"):        # the day cannot be written without it
        P.repetition(dv, grp, gstat, TOP, SHIFT_MAX, *_stand_in(P, dv, np.random.default_rng(5), completed=None))


def test_reading_of_the_repetition_follows_the_rule_fixed_before_the_submission():
    P = _numbers()
    assert P.reading(-0.116, 0.032) == "reproduced" and P.reading(-0.0641, 0.032) == "reproduced"
    assert P.reading(-0.064, 0.032) == "not reproduced" and P.reading(0.0, 0.032) == "not reproduced"
    assert P.reading(0.064, 0.032) == "not reproduced" and P.reading(0.07, 0.032) == "above"


def test_wording_of_the_repetition_in_every_case():
    P = _numbers()
    d1, s1 = -0.116, 0.032
    # the reading is the one fixed before the repetition; the wording also tells whether the two executions agree
    assert P.repetition_case(d1, s1, -0.100, 0.032) == "reproduced"
    assert P.repetition_case(d1, s1, 0.004, 0.031) == "not reproduced"
    assert P.repetition_case(d1, s1, -0.050, 0.032) == "not reproduced, compatible"       # 0.066 +- 0.045 apart
    assert P.repetition_case(d1, s1, 0.090, 0.031) == "above"
    for d2 in np.linspace(-0.3, 0.3, 121):
        case = P.repetition_case(d1, s1, float(d2), 0.032)
        assert case in P.REPEAT_CASES and case.split(",")[0] == P.reading(float(d2), 0.032)

    n = dict(date="December 16, 2026", n_word="five", pdm="0.004\\pm0.031", tsm="0.014\\pm0.042", wmm="0.068\\pm0.031",
             gap="0.120\\pm0.044", mean="-0.056\\pm0.022")
    texts = {case: P.repetition_sentences(case, n) for case in P.REPEAT_CASES}
    for case, t in texts.items():
        assert set(t) == {"TEXT_REPEAT_APPENDIX", "TEXT_REPEAT_CLOSING", "TEXT_REPEAT_MAIN", "TEXT_REPEAT_ACCURACY"}
        lines = t["TEXT_REPEAT_APPENDIX"].split("\n")
        assert len(lines) == 3 and all(line.endswith(".") for line in lines)              # three sentences
        assert "December 16, 2026 (UTC)" in lines[0] and "use the first execution" in lines[0]
        assert "more than two standard errors below zero" in lines[1]
        assert all(f"${n[k]}$" in lines[2] for k in ("pdm", "tsm", "wmm"))
        for text in t.values():
            assert text.count("$") % 2 == 0 and "<<" not in text and "  " not in text
    assert len({json.dumps(t, sort_keys=True) for t in texts.values()}) == len(texts)     # no two cases read alike
    r, n1, n2, a = (texts[c] for c in P.REPEAT_CASES)
    assert "is reproduced, and the mean of the two executions is $-0.056\\pm0.022$." in r["TEXT_REPEAT_APPENDIX"]
    assert "exceeds the shift" in r["TEXT_REPEAT_CLOSING"] and n["gap"] not in r["TEXT_REPEAT_APPENDIX"]
    assert "is not reproduced, and the mean deviations of the PDM in the two executions differ by $0.120\\pm0.044$." in n1["TEXT_REPEAT_APPENDIX"]
    assert "by this criterion the deviation is not reproduced, but" in n2["TEXT_REPEAT_APPENDIX"]
    assert "agree within two standard errors." in n2["TEXT_REPEAT_APPENDIX"] and "nor excluded" in n2["TEXT_REPEAT_MAIN"]
    assert "more than two standard errors above zero" in a["TEXT_REPEAT_APPENDIX"] and "reproduced" not in a["TEXT_REPEAT_APPENDIX"].split("\n")[2]
    assert all("on average" in a[k] for k in ("TEXT_REPEAT_MAIN", "TEXT_REPEAT_ACCURACY"))
    # only a reproduced deviation is attributed to the device; in every other case the origin is left open
    assert n1["TEXT_REPEAT_CLOSING"] == n2["TEXT_REPEAT_CLOSING"] == a["TEXT_REPEAT_CLOSING"] != r["TEXT_REPEAT_CLOSING"]
    assert "do not determine" in n1["TEXT_REPEAT_CLOSING"]


def _fake_completion(monkeypatch, manifest: dict, completed, backend_info: bool = True) -> None:
    """A stand-in for the platform that returns shots of the ideal programs for the job of ``manifest``."""
    from pytket.extensions.qiskit import AerBackend

    aer, ns = AerBackend(), types.SimpleNamespace
    snapshot = json.load(open(os.path.join(ROOT, "results", "reimei", f"backend-{FIRST}.json")))

    class Info:
        architecture = ns()

        def to_dict(self):
            return dict(snapshot)

    def info():
        if not backend_info:
            raise RuntimeError("no record of the device")
        return Info()

    def results(job):
        out = []
        for j, prog in enumerate(manifest["programs"]):
            specs = [nexus._spec_from(manifest["specs"][k]) for k in prog["keys"]]
            circ = aer.get_compiled_circuit(build_program(specs, f"p{j}"), optimisation_level=0)
            res = aer.run_circuit(circ, n_shots=manifest["shots"], seed=11 + j)
            ref = ns(id=prog["ref_id"])
            out.append(ns(get_input=lambda ref=ref: ref, download_result=lambda res=res: res, download_backend_info=info))
        return out

    status = ns(status="JobStatusEnum.COMPLETED", queued_time=dt.datetime(2026, 12, 15, 17, 6, tzinfo=dt.timezone.utc),
                running_time=None, completed_time=completed)
    module = types.ModuleType("qnexus")
    module.jobs = ns(get=lambda id: ns(id=id), status=lambda job: status, results=results, cost=lambda job: 95.0)
    monkeypatch.setitem(sys.modules, "qnexus", module)


def _campaign_of_the_repetition(tmp_path) -> tuple:
    """A copy of the record of the submitted repetition, as it stood before the collection: (directory, manifest)."""
    (path,) = glob.glob(os.path.join(ROOT, "results", "reimei-repeat", "manifest-*.json"))
    manifest = json.load(open(path))
    for key in ("nexus_status", "cost", "queued", "running", "completed", "collected"):
        manifest.pop(key, None)
    manifest["state"] = "submitted"
    rep_dir = tmp_path / "reimei-repeat"
    (rep_dir / "shots").mkdir(parents=True)
    with open(rep_dir / os.path.basename(path), "w") as f:
        json.dump(manifest, f)
    return str(rep_dir), manifest


def test_collection_evaluation_and_numbers_of_the_recorded_repetition(tmp_path, monkeypatch, capsys):
    """The path that the results of the device take: collection, evaluation with the base campaign, numbers."""
    P, collect_script = _numbers(), _script("nexus_collect")
    monkeypatch.setattr(collect_script.provenance, "show", lambda *a, **k: None)
    rep_dir, manifest = _campaign_of_the_repetition(tmp_path)
    base, base_checks = P.compute(rep_dir=str(tmp_path / "absent"))          # before the collection: no repetition
    assert not any(k.startswith(REPEAT_KEYS) for k in base) and all(ok for _, ok, _ in base_checks)

    _fake_completion(monkeypatch, manifest, dt.datetime(2026, 12, 15, 23, 40, 5, tzinfo=dt.timezone.utc))
    assert nexus.collect(rep_dir)[0]["state"] == "collected"
    res = collect_script.evaluate_set(rep_dir, "hw-pure-anti", os.path.join(ROOT, "results", "reimei"))
    assert (res["meta"]["n_points"], res["meta"]["n_circuits"], res["meta"]["base"]) == (15, 25, "reimei")
    out, checks = P.compute(rep_dir=rep_dir)
    assert len(checks) == len(base_checks) + 6 and all(ok for _, ok, _ in checks)
    assert out["repeat_date"] == "December 15, 2026" and out["repeat_case"] in P.REPEAT_CASES
    assert out["_repeat"]["job"] == manifest["job_name"] and out["_repeat"]["cost_hqc"] == 95.0
    assert {k for k in out if k.startswith("TEXT_REPEAT")} == {"TEXT_REPEAT_APPENDIX", "TEXT_REPEAT_CLOSING",
                                                               "TEXT_REPEAT_MAIN", "TEXT_REPEAT_ACCURACY",
                                                               "TEXT_REPEAT_JOBS"}
    # the days of completion named in the text and in the reference to the platform include the repetition
    assert "December 15" in out["hw_dates"] and "December 15" not in base["hw_dates"]
    assert "15" in out["hw_dates_bib"].split("December")[-1] and out["repeat_date"] in out["TEXT_REPEAT_JOBS"]
    # no table, figure or other number of the paper depends on the repetition (the list of the checks grows by its six)
    dates = ("hw_dates", "hw_dates_bib")
    rest = lambda numbers: {k: v for k, v in numbers.items()                                         # noqa: E731
                            if not k.startswith(REPEAT_KEYS) and k != "_checks" and k not in dates}
    assert rest(out) == rest(base)
    assert [c for c in out["_checks"] if c["part"] != P.REPETITION] == base["_checks"]
    json.dumps(out)                                                          # the numbers can be stored


def test_a_repetition_without_its_record_of_the_device_or_its_day_stops_with_an_instruction(tmp_path, monkeypatch, capsys):
    P, collect_script = _numbers(), _script("nexus_collect")
    monkeypatch.setattr(collect_script.provenance, "show", lambda *a, **k: None)
    rep_dir, manifest = _campaign_of_the_repetition(tmp_path)
    _fake_completion(monkeypatch, manifest, None, backend_info=False)
    nexus.collect(rep_dir)
    assert "record of the device" in capsys.readouterr().err                 # the collection says what is missing
    collect_script.evaluate_set(rep_dir, "hw-pure-anti", os.path.join(ROOT, "results", "reimei"))
    with pytest.raises(SystemExit, match="refresh_backends"):
        P.compute(rep_dir=rep_dir)
