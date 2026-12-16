#!/usr/bin/env python
"""Numbers and tables of the paper, computed from the stored results.

    python scripts/paper_numbers.py            # prints the numbers and writes results/paper_numbers.json

Sources: ``results/reimei`` (trapped-ion quantum computer) and, for the appendix on the coupling strength,
``results/sim`` and ``results/sim-stat`` (shot-based simulation).  The values are formatted as they are printed
in the paper; the entries ``TABLE_*`` are the LaTeX sources of the tables, the entries ``TEXT_*`` are sentences
that enumerate the stored data sets, and the entries that begin with an underscore are unrounded values.

Data sets.  ``SETS`` lists the stored data sets of the quantum computer (``scripts/nexus_collect.py``); all of
them are required.

Statements of the paper that depend on the data are encoded as checks.  Every check prints PASS or FAIL with
the part of the paper that makes the statement, and the script exits with status 1 if a check fails.

Statistics.  Different evaluations can use the same circuit (the circuits of the error depend neither on B nor
on the correction, and the eigenstate circuits of the TSM do not depend on the input state).  Evaluations with
identical circuits are counted once ("data points"), and the standard error of every aggregate is obtained by
writing the aggregate as a linear combination of the sample means of the distinct circuits (``Data.linear``).
The accuracy of a method is summarized by the root-mean-square error (RMSE) of its data points, the root of the
mean squared deviation of the estimates from the exact values, which contains both the statistical error and
the systematic shifts.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy.special import erf, erfinv

from edur import design as D, estimators as Es, figures as F, nexus, provenance, run as R

ROOT = provenance.ROOT
PI = np.pi
FOLDER = "reimei"
SETS = ("hw-core", "hw-tilted", "hw-weak", "hw-states", "hw-pure", "hw-pure-anti", "hw-half", "hw-states-half",
        "hw-arcs")                                                                 # data sets reported in the paper
STATE_SETS = tuple(n for n in SETS if n.startswith("hw-states"))                   # verification of the input states
DATA_SETS = tuple(n for n in SETS if n not in STATE_SETS)                          # evaluations of error and disturbance
MAIN_SETS = tuple(n for n in DATA_SETS if n != "hw-weak")                          # comparison of the methods at theta_W = pi/4
STANDARD_SETS = ("hw-pure", "hw-pure-anti", "hw-half", "hw-core")                  # standard configuration: alpha = 1, 1, 0.5, 0
TILTED_SET = "hw-arcs"                                                             # theta_B = pi/3 (contains the settings of hw-tilted)
REPEAT_FOLDER, REPEAT_SET = "reimei-repeat", "hw-pure-anti"                        # second execution of the circuits of one job
METHODS = ("tsm", "wmm", "pdm")
NAME = {"tsm": "TSM", "wmm": "WMM", "pdm": "PDM"}
SHOTS = 500
REPS = 2000
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
        11: "eleven", 12: "twelve"}

# parts of the paper that state the checked properties
CIRCLE = "Standard configuration (Sec. 3.2.3)"
COMMUTATOR = "Observables that are not maximally incompatible (Sec. 3.2.3)"
ACCURACY = "Comparison of the three methods (Sec. 3.2.4)"
STRENGTH = "Dependence on the coupling strength (appendix)"
EXECUTION = "Execution on the device (appendix)"
REPETITION = "Repetition of one job (appendix)"


def load(folder: str, name: str):
    return R.load(os.path.join(ROOT, "results", folder, f"{name}.json"))


def close(a, b, tol=1e-6):
    return a is not None and abs(a - b) < tol


def up(x: float) -> str:
    """Upper bound with one decimal: a statement 'within x standard errors' must hold for the printed x."""
    return f"{np.ceil(round(x, 6) * 10) / 10:.1f}"


def fx(x: float, digits: int = 3, sign: bool = False) -> str:
    """The number x with ``digits`` decimals as the paper prints it: rounded half up in decimal arithmetic.

    The value is first freed from the rounding errors of the floating-point arithmetic (twelve decimals), so that
    a value on a rounding boundary, such as 0.0005, is printed in the same way whatever the order of the sums
    that produced it.  (The format of a binary number, ``format(x, ".3f")``, prints such a value as 0.000 or as
    0.001 depending on the last bit.)
    """
    q = Decimal(repr(round(float(x), 12))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    if q.is_zero():
        q = q.copy_abs()                                   # a value that rounds to zero is printed without a minus sign
    return f"{q:+f}" if sign else f"{q:f}"


def sig2(v: float) -> float:
    """v rounded half up to two significant digits (after the same removal of the floating-point rounding errors)."""
    d = Decimal(f"{float(v):.11e}")
    return float(d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP))


def pm(value: float, err: float, digits: int = 3, sign: bool = False) -> str:
    return f"{fx(value, digits, sign)}\\pm{fx(err, digits)}"


def sci(v: float) -> str:
    """v with two significant digits as a product with a power of ten."""
    m, e = f"{sig2(v):.1e}".split("e")
    return f"{float(m):g}\\times10^{{{int(e)}}}"


def day(d) -> str:
    return f"{d.strftime('%B')} {d.day}"


def _periods(times: list) -> list:
    """Runs of consecutive UTC days that contain the given times: [(first day, last day), ...]."""
    days = sorted({t.astimezone(dt.timezone.utc).date() for t in times})
    runs = [[days[0], days[0]]]
    for d in days[1:]:
        if (d - runs[-1][1]).days <= 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return [tuple(r) for r in runs]


def _join(items: list) -> str:
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def date_span(times: list) -> str:
    """'November 30--December 1, 2026' (and further periods joined by 'and'), for the bibliography."""
    runs = _periods(times)
    assert len({d.year for r in runs for d in r}) == 1
    parts = []
    for a, b in runs:
        parts.append(day(a) if a == b else (f"{day(a)}--{b.day}" if a.month == b.month else f"{day(a)}--{day(b)}"))
    return f"{_join(parts)}, {runs[0][0].year}"


def date_range(times: list) -> str:
    """'on November 19, 2026' or 'from November 30 to December 1, 2026' (several periods are joined by 'and')."""
    runs = _periods(times)
    assert len({d.year for r in runs for d in r}) == 1
    parts = [f"on {day(a)}" if a == b else f"from {day(a)} to {day(b)}" for a, b in runs]
    return f"{_join(parts)}, {runs[0][0].year}"


class Data:
    """Evaluations on the quantum computer: records joined with their circuits and the counts of all circuits."""

    def __init__(self):
        self.sets = {name: load(FOLDER, name) for name in SETS}
        self.counts = {}
        for res in self.sets.values():
            for key, n in res["counts"].items():
                if key in self.counts:
                    assert np.array_equal(self.counts[key], np.asarray(n)), key   # one execution per circuit
                self.counts[key] = np.asarray(n)
        self.states = [dict(r, point=self._point(r)) for name in STATE_SETS for r in self.sets[name]["points"]
                       if r["axis"] == "x"]
        self.used = set()                                  # circuits whose data enter the paper
        for e in self.evals(DATA_SETS, distinct=False) + self.states:
            self.used.update(s.key for s in e["point"].specs)
        assert self.used <= set(self.counts)

    @staticmethod
    def _point(r: dict):
        return D.Point(method=r["method"], quantity=r["quantity"], alpha=r["alpha"], axis=r["axis"], theta_a=r["theta_a"],
                       theta_b=r["theta_b"], correction=r["correction"], phi=r["phi"], theta_w=r["theta_w"])

    def evals(self, sets=DATA_SETS, distinct: bool = True) -> list:
        """Evaluations of the data sets, each setting once; with ``distinct`` those with identical circuits appear once."""
        seen, out = set(), []
        for name in sets:
            for r in self.sets[name]["points"]:
                p = self._point(r)
                ident = (p.method, tuple(s.key for s in p.specs), round(p.mean_o, 9))
                tag = ident if distinct else r["id"]       # a setting can belong to two data sets
                if tag in seen:
                    continue
                seen.add(tag)
                var0 = float(sum(r["var_terms"])) / SHOTS            # exact variance for the ideal circuits
                out.append(dict(point=p, ident=ident, estimate=r["estimate"], se=r["se"], exact=r["exact"], var0=var0,
                                role=F.role(r["theta_a"], r["theta_b"], r["correction"]),
                                **{k: r[k] for k in ("method", "quantity", "alpha", "theta_a", "theta_b", "correction",
                                                     "theta_w")}))
        return out

    def moments(self, key: str, f) -> tuple:
        """Sample mean of the function f of the outcomes of the circuit ``key`` and the estimated variance of this mean."""
        n = np.asarray(self.counts[key], dtype=float)
        tot = n.sum()
        mean = np.sum(f * n) / tot
        return float(mean), float((np.sum(f ** 2 * n) / tot - mean ** 2) / max(tot - 1, 1))

    def linear(self, evals: list, coeffs, deviation: bool = True) -> tuple:
        """Value and standard error of sum_i coeffs[i] * (estimate_i - exact_i) (or of sum_i coeffs[i] * estimate_i)."""
        const, coef, stat = 0.0, {}, {}
        for e, a in zip(evals, coeffs):
            p = e["point"]
            c0, ts = Es.terms(p.specs, p.mean_o)
            const += a * (c0 - (p.exact if deviation else 0.0))
            for s, w, f in ts:
                coef[s.key] = coef.get(s.key, 0.0) + a * w
                if s.key not in stat:
                    stat[s.key] = self.moments(s.key, f)
        value = const + sum(c * stat[k][0] for k, c in coef.items())
        var = sum(c ** 2 * stat[k][1] for k, c in coef.items())
        return float(value), float(np.sqrt(max(var, 0.0)))

    def covariance(self, evals: list) -> np.ndarray:
        """Covariance matrix of the estimates: evaluations that share a circuit are correlated."""
        var, rows = {}, []
        for e in evals:
            p = e["point"]
            row = {}
            for s, w, f in Es.terms(p.specs, p.mean_o)[1]:
                row[s.key] = row.get(s.key, 0.0) + w
                if s.key not in var:
                    var[s.key] = self.moments(s.key, f)[1]
            rows.append(row)
        keys = sorted(var)
        weights = np.array([[row.get(k, 0.0) for k in keys] for row in rows])
        return weights @ np.diag([var[k] for k in keys]) @ weights.T


def group_key(e: dict) -> tuple:
    """Group of a data point: the method, the evaluated quantity, the input state, the observable B and, for the
    disturbance, the correction.  The correction is named by its role, optimal for the smaller and anti-optimal for
    the larger disturbance, as in the text and the figures; the circuits of the error do not depend on it."""
    return (e["method"], e["quantity"], e["alpha"], round(e["theta_b"], 6), e["role"] if e["quantity"] == "dist" else None)


def groups_of(dv: Data, evals: list) -> tuple:
    """(groups, means): the data points of each group by their circuits, and (mean deviation from the exact values,
    its standard error, number of data points) of each group; data points that share circuits are correlated."""
    grp = {}
    for e in evals:
        if e["theta_w"] is None or close(e["theta_w"], PI / 4):
            grp.setdefault(group_key(e), {})[e["ident"]] = e
    gstat = {}
    for key, members in grp.items():
        es = list(members.values())
        val, err = dv.linear(es, [1.0 / len(es)] * len(es))
        gstat[key] = (val, err, len(es))
    return grp, gstat


class Repeated(Data):
    """Evaluations of the repetition of a job: the data of its circuits and, for the circuits that the job shared
    with other jobs, the data of the first execution."""

    def __init__(self, result: dict):
        self.sets = {REPEAT_SET: result}
        self.counts = {key: np.asarray(n) for key, n in result["counts"].items()}


def reading(d: float, s: float) -> str:
    """Reading of the mean deviation d +- s of the repeated group of data points.

    The rule was fixed before the repetition was submitted: the deviation of the first execution, which lies below
    zero, is reproduced if d < -2 s and is not reproduced if |d| <= 2 s; a mean deviation above 2 s is reported as
    observed.
    """
    if d < -2 * s:
        return "reproduced"
    return "not reproduced" if abs(d) <= 2 * s else "above"


REPEAT_CASES = ("reproduced", "not reproduced", "not reproduced, compatible", "above")


def repetition_case(d1: float, s1: float, d2: float, s2: float) -> str:
    """Case of the wording for the mean deviations d1 +- s1 of the first execution and d2 +- s2 of the repetition.

    The reading of d2 is the one fixed before the repetition (``reading``).  The wording distinguishes, in addition,
    a deviation that is not reproduced while the two executions agree within two standard errors of their
    difference: such a repetition neither reproduces the deviation nor excludes it.
    """
    r = reading(d2, s2)
    if r == "not reproduced" and abs(d1 - d2) <= 2 * float(np.hypot(s1, s2)):
        return "not reproduced, compatible"
    return r


def repetition_sentences(case: str, n: dict) -> dict:
    """Sentences of the paper on the repetition for one case of the wording; ``n`` holds the printed numbers.

    Written before the results of the repetition were collected.  TEXT_REPEAT_APPENDIX follows the description of
    the group in the appendix, TEXT_REPEAT_CLOSING closes that paragraph, TEXT_REPEAT_MAIN follows the sentence on
    the exception in the comparison with the bound, and TEXT_REPEAT_ACCURACY follows the sentence on the group in
    the discussion of the accuracy.
    """
    gap = rf"the mean deviations of the PDM in the two executions differ by ${n['gap']}$"
    verdict = {
        "reproduced": rf"the deviation is reproduced, and the mean of the two executions is ${n['mean']}$.",
        "not reproduced": rf"the deviation is not reproduced, and {gap}.",
        "not reproduced, compatible": rf"by this criterion the deviation is not reproduced, but {gap} and thus agree "
                                      rf"within two standard errors.",
        "above": rf"this mean lies more than two standard errors above zero, and {gap}.",
    }[case]
    appendix = [
        rf"To test whether the deviation of this group is reproduced, we executed the two programs that contain its circuits "
        rf"a second time, with the same circuits in the same order and the same number of shots; this job was completed on "
        rf"{n['date']} (UTC), and the tables, the figures, and the RMSEs of this paper use the first execution.",
        r"Beforehand, we fixed the criterion: the deviation counts as reproduced if the mean deviation of the group again "
        r"lies more than two standard errors below zero.",
        rf"In the repetition, the {n['n_word']} estimates of the PDM deviate from their exact values by ${n['pdm']}$ on "
        rf"average and those of the TSM and the WMM by ${n['tsm']}$ and ${n['wmm']}$: {verdict}"]
    undecided = (r"The two executions do not determine whether the deviation of this group in the first execution was a "
                 r"statistical fluctuation or an effect of the device.")
    closing = {
        "reproduced": r"The two executions thus indicate an effect of the device on the circuits of this group that exceeds "
                      r"the shift $\delta(2-q)$; the records of the device do not identify its cause.",
    }.get(case, undecided)
    main = {
        "reproduced": r"A second execution of the circuits of this group, reported in the same appendix, reproduced the deviation.",
        "not reproduced": r"A second execution of the circuits of this group, reported in the same appendix, did not reproduce "
                          r"the deviation.",
        "not reproduced, compatible": r"A second execution of the circuits of this group, reported in the same appendix, "
                                      r"neither reproduced the deviation nor excluded it.",
        "above": r"In a second execution of the circuits of this group, reported in the same appendix, the estimates lie above "
                 r"their exact values on average.",
    }[case]
    accuracy = {
        "reproduced": r"When their circuits were executed again, the deviation was reproduced.",
        "not reproduced": r"When their circuits were executed again, the deviation was not reproduced.",
        "not reproduced, compatible": r"When their circuits were executed again, the deviation was neither reproduced nor excluded.",
        "above": r"When their circuits were executed again, the estimates lay above their exact values on average.",
    }[case]
    return dict(TEXT_REPEAT_APPENDIX="\n".join(appendix), TEXT_REPEAT_CLOSING=closing, TEXT_REPEAT_MAIN=main,
                TEXT_REPEAT_ACCURACY=accuracy)


def repetition_files(rep_dir: str):
    """(evaluation, record of the submission, record of the device) of the collected repetition in ``rep_dir``;
    None as long as the repetition is not collected and evaluated (scripts/nexus_collect.py with --base)."""
    path = os.path.join(rep_dir, f"{REPEAT_SET}.json")
    if not os.path.exists(path):
        return None
    res = R.load(path)
    (job,) = [j for j in res["meta"]["jobs"] if "repeat_of" in j]
    manifest, backend = (os.path.join(rep_dir, f"{kind}-{job['name']}.json") for kind in ("manifest", "backend"))
    if not os.path.exists(backend):
        sys.exit(f"{provenance.relative(backend)} is missing: the record of the device was not stored when the job was "
                 f"collected.  Download it again with\n  python -c \"from edur import nexus; "
                 f"print(nexus.refresh_backends('{provenance.relative(rep_dir)}'))\"")
    with open(manifest) as f, open(backend) as g:
        return res, json.load(f), json.load(g)


def repetition(dv: Data, grp: dict, gstat: dict, top: tuple, shift_max: float, res: dict, manifest: dict,
               snapshot: dict) -> tuple:
    """(numbers, checks) of the repetition of the job that contains the circuits of the group ``top``.

    ``grp`` and ``gstat`` are the groups of the first execution and their mean deviations, ``shift_max`` is the largest
    shift delta (2 - q) of the group, ``res`` is the evaluation of the repetition (scripts/nexus_collect.py with
    --base), ``manifest`` is the record of its submission and ``snapshot`` is the record of the device returned with
    its results.  The numbers of the first execution are not changed: the tables, the figures and the RMSEs of the
    paper do not use the data of the repetition.
    """
    out, checks = {}, []
    rep = Repeated(res)
    ev2 = rep.evals((REPEAT_SET,), distinct=False)
    # ---- the job of the repetition and the job that it repeats: the same programs, circuit for circuit
    (job2,) = [j for j in res["meta"]["jobs"] if "repeat_of" in j]
    assert res["meta"]["base"] == FOLDER and job2["id"] == manifest["job_id"]
    if not job2["completed"]:
        sys.exit(f"the platform returned no time of completion for the job {job2['name']}: the day named in the paper "
                 f"cannot be written")
    (name1,) = {j["name"] for name in SETS for j in dv.sets[name]["meta"]["jobs"] if j["name"] == job2["repeat_of"]}
    man1 = json.load(open(os.path.join(ROOT, "results", FOLDER, f"manifest-{name1}.json")))
    same_programs = [p["keys"] for p in manifest["programs"]] == [p["keys"] for p in man1["programs"]]
    same_run = (job2["shots"] == man1["shots"] == SHOTS and job2["device"] == man1["device"] == FOLDER
                and manifest["no_opt"] is True and manifest["segments"] == man1["segments"])
    keys2 = {k for prog in manifest["programs"] for k in prog["keys"]}
    used2 = {s.key for e in ev2 for s in e["point"].specs}
    shared = used2 - keys2                                  # circuits of other jobs: data of the first execution
    new_data = sum(not np.array_equal(rep.counts[k], dv.counts[k]) for k in keys2)
    checks.append(("the repetition executes the programs of the first execution again, circuit for circuit and in the same "
                   "order, with the same number of shots on the same device; every repeated circuit enters the re-evaluated "
                   "data points, and the circuits shared with other jobs keep the data of the first execution",
                   same_programs and same_run and keys2 <= used2 <= set(rep.counts)
                   and all(int(rep.counts[k].sum()) == SHOTS for k in used2)
                   and all(np.array_equal(rep.counts[k], dv.counts[k]) for k in shared)
                   and new_data >= len(keys2) // 2, REPETITION))
    # ---- the groups, formed as for the first execution
    grp2, stat2 = groups_of(rep, ev2)
    same_groups = (set(grp2) == {(m, *top[1:]) for m in METHODS}
                   and all(set(grp2[k]) == set(grp[k]) for k in grp2 if k in grp))
    checks.append(("the repetition evaluates the data points of the group with the largest mean deviation and of the two groups "
                   "of the TSM and the WMM in the same settings, the same data points as in the first execution",
                   same_groups, REPETITION))
    (d1, s1), (d2, s2) = gstat[top][:2], stat2[top][:2]
    diff, s12 = d1 - d2, float(np.hypot(s1, s2))            # independent circuits in the two executions (PDM)
    checks.append(("every circuit of the group with the largest mean deviation was executed again, so that its mean deviations "
                   "in the two executions are statistically independent",
                   all(s.key in keys2 for e in grp[top].values() for s in e["point"].specs), REPETITION))
    out["_repeat"] = dict(job=job2["name"], completed=job2["completed"], cost_hqc=job2.get("cost_hqc"),
                          groups={"|".join(str(x) for x in k): dict(first=list(gstat[k][:2]), repetition=list(stat2[k][:2]))
                                  for k in sorted(grp2)},
                          difference=[diff, s12], mean=[(d1 + d2) / 2, s12 / 2], reading=reading(d2, s2))
    done = dt.datetime.fromisoformat(job2["completed"]).astimezone(dt.timezone.utc)
    out["repeat_date"] = f"{day(done)}, {done.year}"
    out["repeat_n_circuits"] = len(keys2)
    out["repeat_pdm"] = pm(d2, s2)
    out["repeat_pdm_z"] = fx(abs(d2) / s2, 1)
    for m in ("tsm", "wmm"):
        out[f"repeat_{m}"] = pm(*stat2[(m, *top[1:])][:2])
    out["repeat_diff"] = pm(diff, s12, sign=True)
    out["repeat_diff_z"] = fx(abs(diff) / s12, 1)
    out["repeat_gap"] = pm(abs(diff), s12)
    out["repeat_mean"] = pm((d1 + d2) / 2, s12 / 2)
    out["repeat_mean_z"] = fx(abs(d1 + d2) / s12, 1)
    out["repeat_reading"] = reading(d2, s2)
    out["repeat_case"] = case = repetition_case(d1, s1, d2, s2)
    out["_repeat"]["case"] = case
    #   acceptance: the standardized deviations of the re-evaluated data points (a data point whose 500 outcomes
    #   coincide has no sample variance and is left out; the number of data points that enter is recorded)
    z = [(e["estimate"] - e["exact"]) / e["se"] for e in ev2 if e["se"] > 0]
    out["repeat_n_points"] = len(ev2)
    out["repeat_rms_n"] = len(z)
    out["repeat_rms_z"] = fx(float(np.sqrt(np.mean(np.square(z)))), 2)
    out["_repeat"]["rms_z"] = [float(np.sqrt(np.mean(np.square(z)))), len(z)]
    #   sentences of the paper and the conditions under which they hold
    out.update(repetition_sentences(case, dict(date=out["repeat_date"], n_word=WORD[gstat[top][2]], pdm=out["repeat_pdm"],
                                               tsm=out["repeat_tsm"], wmm=out["repeat_wmm"], gap=out["repeat_gap"],
                                               mean=out["repeat_mean"])))
    r = out["repeat_reading"]
    checks.append((f"the mean deviation of the group in the repetition is read as '{r}' by the rule fixed before the repetition "
                   f"(reproduced: more than two standard errors below zero; not reproduced: within two standard errors of zero)",
                   (d2 < -2 * s2) == (r == "reproduced") and (abs(d2) <= 2 * s2) == (r == "not reproduced")
                   and (d2 > 2 * s2) == (r == "above"), REPETITION))
    holds = {"reproduced": r == "reproduced" and (d1 + d2) / 2 + shift_max < -3 * s12 / 2,
             "not reproduced": r == "not reproduced" and abs(diff) > 2 * s12,
             "not reproduced, compatible": r == "not reproduced" and abs(diff) <= 2 * s12,
             "above": r == "above"}[case]
    checks.append((f"the sentences on the repetition are those of the case '{case}' (reproduced: the mean of the two executions "
                   f"also lies more than three standard errors below the largest shift delta (2 - q) of the group; not "
                   f"reproduced: the two executions differ by more than two standard errors of their difference; compatible: "
                   f"they do not)", holds, REPETITION))
    #   the record of the device returned with the results of the repetition, next to that of the first execution
    snap1 = json.load(open(os.path.join(ROOT, "results", FOLDER, f"backend-{name1}.json")))
    specs = lambda s: dict(s["misc"]["noise_specs"], n_qubits=s["n_qubits"])       # noqa: E731
    out["_repeat"]["same_device_record"] = specs(snapshot) == specs(snap1)
    checks.append(("the platform returned the same characteristics of the device with the repetition as with the first execution "
                   "(the caption of the table of the device says that all jobs returned the same values; if this fails, the "
                   "sentences on the repetition must name the difference)",
                   out["_repeat"]["same_device_record"], REPETITION))
    return out, checks


def tilde2(q: float, se: float) -> tuple:
    """q (1 - q / 4) for a squared error or disturbance q, estimated without bias, and its derivative with respect to q."""
    return q - (q ** 2 - se ** 2) / 4, 1 - q / 2


def rmse_of(dv: Data, evals: list) -> dict:
    """Root-mean-square error of the evaluations and the value expected from the shot noise of the ideal circuits.

    The sum of the squared deviations of unbiased estimates with the covariance matrix C has the mean tr(C) and,
    for normally distributed deviations, the variance 2 tr(C^2).  ``z`` is the difference between the observed sum
    and the sum of the variances of the ideal circuits in units of [2 tr(C^2)]^(1/2), and ``rel`` is the
    corresponding relative uncertainty of the RMSE; C is estimated from the sample variances of the circuits.
    """
    d = np.array([e["estimate"] - e["exact"] for e in evals])
    v = np.array([e["var0"] for e in evals])
    cov = dv.covariance(evals)
    spread = float(np.sqrt(2 * np.trace(cov @ cov)))
    out = dict(n=len(d), rmse=float(np.sqrt(np.mean(d ** 2))), shot=float(np.sqrt(np.mean(v))))
    out["z"] = float((np.sum(d ** 2) - np.sum(v)) / spread) if spread > 0 else float("nan")
    out["rel"] = float(spread / (2 * np.trace(cov))) if np.trace(cov) > 0 else float("nan")
    return out


def settings_text() -> dict:
    """Sentences that enumerate the executed settings."""
    angles = r"$\theta_{A}=0$, $\pi/4$, $\pi/2$, $3\pi/4$, and $\pi$"
    std = (r"On \texttt{reimei}, the three methods were applied in the standard configuration to the states $\rho_{\alpha}$ "
           rf"with $\alpha=1$, $0.5$, and $0$ at {angles} with the optimal and the anti-optimal correction.")
    tilted = (r"For $\theta_{B}=\pi/3$, they were applied to the maximally mixed state at $\theta_{A}=0$, $\pi/6$, and $\pi/3$ "
              r"and at these angles increased by $\pi$, with the optimal and the anti-optimal correction.")
    return dict(TEXT_SETTINGS=std + "\n" + tilted, alpha_rows=r"$\alpha=1$, $\alpha=0.5$, and $\alpha=0$")


def compute(rep_dir: str | None = None) -> tuple:
    """(numbers, checks): the dictionary of the numbers and the list of (statement, holds, part of the paper).

    ``rep_dir`` is the directory of the repetition of one job (default: results/reimei-repeat); its numbers are added
    once it is collected and evaluated, and no other number depends on it.
    """
    out, checks = {}, []
    out.update(shots=SHOTS, segments=12, reps=REPS)
    out.update(settings_text())
    dv = Data()

    # ---------------- jobs: circuits, programs, dates
    jobs = {}
    for name in SETS:
        for j in dv.sets[name]["meta"]["jobs"]:
            jobs[j["id"]] = dict(j, set=j["name"].split("-" + FOLDER)[0])
    assert {j["set"] for j in jobs.values()} == set(SETS), sorted(j["set"] for j in jobs.values())
    # the platform does not report the start of every job, so the days named in the text are those of completion
    assert all(j["completed"] for j in jobs.values())
    times = [dt.datetime.fromisoformat(j["completed"]) for j in jobs.values()]
    out["hw_dates"] = date_range(times)
    out["hw_dates_bib"] = date_span(times)
    out["n_jobs"] = len(jobs)
    out["n_programs"] = sum(j["programs"] for j in jobs.values())
    assert all(j["shots"] == SHOTS and j["device"] == FOLDER for j in jobs.values())
    jobs_rows = sorted(jobs.values(), key=lambda j: j["submitted"])
    dev_dir = os.path.join(ROOT, "results", FOLDER)
    seen = set()
    for j in jobs_rows:                                               # circuits of each job that are used here
        j["manifest"] = json.load(open(os.path.join(dev_dir, f"manifest-{j['name']}.json")))
        keys = [k for prog in j["manifest"]["programs"] for k in prog["keys"]]
        assert len(keys) == j["circuits"] and not seen & set(keys)    # every circuit was executed once
        seen |= set(keys)
        j["used"] = len(dv.used & set(keys))
        assert max(len(prog["keys"]) for prog in j["manifest"]["programs"]) <= out["segments"]
    assert dv.used <= seen
    out["n_circuits"] = len(dv.used)
    assert out["n_circuits"] == sum(j["used"] for j in jobs_rows)
    assert [j["set"] for j in jobs_rows if j["used"] < j["circuits"]] == ["hw-states"]
    out["n_unused_word"] = WORD[len(seen - dv.used)]                  # executed in the same programs, not used here

    # ---------------- characteristics of the device (snapshot returned with the results of every job)
    groups = {}
    for j in jobs_rows:
        snap = json.load(open(os.path.join(dev_dir, f"backend-{j['name']}.json")))
        assert snap["device_name"] == FOLDER and snap["supports_reset"] and snap["supports_midcircuit_measurement"]
        assert snap["connectivity"] == "FullyConnected"
        key = json.dumps(dict(snap["misc"]["noise_specs"], n_qubits=snap["n_qubits"]), sort_keys=True)
        groups.setdefault(key, []).append(j)
    snaps = sorted(((json.loads(k), v) for k, v in groups.items()), key=lambda g: g[0]["date"])
    assert len({g[0]["n_qubits"] for g in snaps}) == 1
    out["n_qubits"] = snaps[0][0]["n_qubits"]
    out["n_device_records"] = len(snaps)

    def long_date(text: str) -> str:
        d = dt.date.fromisoformat(text)
        return f"{day(d)}, {d.year}"

    out["dev_date"] = _join([long_date(g[0]["date"]) for g in snaps])
    rows = (("Single-qubit gate error", "1q_gate_error", "p1"), ("Two-qubit gate error", "2q_gate_error", "p2"),
            (r"State-preparation-and-measurement error for $\ket{0}$", "spam_error", "p_meas_0"),
            (r"State-preparation-and-measurement error for $\ket{1}$", "spam_error", "p_meas_1"),
            ("Measurement crosstalk error", "crosstalk_error", "p_crosstalk_meas"),
            ("Memory error", "memory_error", "memory_error"))
    dev_lines = []
    for label, grp, key in rows:
        cells = [label]
        for sp, _ in snaps:
            cells += [f"${sci(sp[grp][key])}$", f"${sci(sp[grp][key + '_unc'])}$"]
        dev_lines.append(" & ".join(cells) + r" \\")
    #   the paper gives the values as those confirmed when the jobs were executed (the days of execution are in the
    #   table of the jobs); the date that the platform attaches to its record stays in the stored files (dev_date)
    if len(snaps) == 1:
        dev_caption = [r"All jobs returned the same values.}"]
        dev_head = [r"\begin{tabular}{lcc}", r"\toprule", r"Characteristic & Value & Uncertainty \\", r"\midrule"]
    else:
        whens = [date_span([dt.datetime.fromisoformat(j["completed"]) for j in js]) for _, js in snaps]
        dev_caption = [r"The values differ between the jobs, and each pair of columns gives the values returned with the jobs "
                       r"completed in the period of its heading (UTC).}"]
        label_width = max(0.2, 0.62 - 0.13 * len(snaps))                  # the long labels wrap, so that the table fits
        dev_head = [rf"\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{{label_width:.2f}\linewidth}}" + "cc" * len(snaps) + "}",
                    r"\toprule",
                    " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{w}}}" for w in whens) + r" \\",
                    "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(snaps))),
                    "Characteristic" + " & Value & Uncertainty" * len(snaps) + r" \\", r"\midrule"]
    out["TABLE_DEVICE"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:device}",
        r"Characteristics of \texttt{reimei} confirmed at the time of execution, as the Quantinuum Nexus platform reported them with the results of the jobs of this work.",
        *dev_caption, *dev_head, *dev_lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    #   largest reported two-qubit gate and readout errors, for the error budget of a circuit
    p2_max = max(sp["2q_gate_error"]["p2"] for sp, _ in snaps)
    spam_max = max(sp["spam_error"]["p_meas_1"] for sp, _ in snaps)
    #   readout errors of the two outcomes (bit 0 is the outcome +1): a misread fraction p shifts an estimate of the
    #   WMM or the PDM at theta_W = pi/4 and q = 0 or 4 toward the value 2 by 4 p
    read0 = sorted(sp["spam_error"]["p_meas_0"] for sp, _ in snaps)
    read1 = sorted(sp["spam_error"]["p_meas_1"] for sp, _ in snaps)

    def span(values: list, digits: int = 3) -> str:
        """One printed number, or the range of the device records if they differ at the printed precision."""
        texts = sorted({fx(v, digits) for v in values}, key=float)
        return texts[0] if len(texts) == 1 else f"{texts[0]}\\text{{--}}{texts[-1]}"

    out["readout_shift_0"] = span([4 * v for v in read0])
    out["readout_shift_4"] = span([4 * v for v in read1])

    # ---------------- accuracy at theta_W = pi/4 (the TSM uses no weak probe), per method
    #   RMSE of the data points against the exact values, and the value expected from the shot noise alone
    #   settings with q = 0 or 4: mean shift of the estimate toward the value 2 (2 delta for a reduction 1 - delta)
    main_sets = MAIN_SETS
    ev = [e for e in dv.evals(main_sets) if e["theta_w"] is None or close(e["theta_w"], PI / 4)]
    out["n_points"] = len(ev)
    out["n_evals"] = len([e for e in dv.evals(main_sets, distinct=False) if e["theta_w"] is None or close(e["theta_w"], PI / 4)])
    acc, sh, acc_rows = {}, {}, []
    for m in METHODS:
        v = [e for e in ev if e["method"] == m]
        a = rmse_of(dv, v)
        ext = [e for e in v if close(e["exact"], 0.0) or close(e["exact"], 4.0)]
        sign = [(1.0 if close(e["exact"], 0.0) else -1.0) / len(ext) for e in ext]
        shift, shift_se = dv.linear(ext, sign)
        acc[m], sh[m] = dict(a, n_ext=len(ext)), (shift, shift_se)
        for q0, tag in ((0.0, "0"), (4.0, "4")):           # the two cases separately (different readout errors)
            part = [e for e in ext if close(e["exact"], q0)]
            sh[(m, tag)] = dv.linear(part, [(1.0 if q0 == 0.0 else -1.0) / len(part)] * len(part))
            out[f"shift{tag}_{m}"] = pm(*sh[(m, tag)])
        out[f"rmse_{m}"] = fx(a['rmse'], 3)
        out[f"shot_{m}"] = fx(a['shot'], 3)
        out[f"n_points_{m}"] = a["n"]
        out[f"shift_{m}"] = pm(shift, shift_se)
        if m != "tsm":                                     # the reduction delta is defined for the estimators with a probe
            out[f"delta_{m}"] = fx(shift / 2)              # half the shift, rounded from the unrounded value
        out["n_ext"] = len(ext)
        acc_rows.append(f"{NAME[m]} & ${'3N' if m == 'tsm' else 'N'}$ & ${a['n']}$ & ${fx(a['rmse'], 3)}$ & ${fx(a['shot'], 3)}$ & ${pm(shift, shift_se)}$ \\\\")
    out["_accuracy"] = acc
    assert len({acc[m]["n"] for m in METHODS}) == 1 and len({acc[m]["n_ext"] for m in METHODS}) == 1
    out["n_points_method"] = acc["tsm"]["n"]
    out["rmse_rel_min"] = fx(100 * min(acc[m]['rel'] for m in METHODS), 0)
    out["rmse_rel_max"] = fx(100 * max(acc[m]['rel'] for m in METHODS), 0)
    out["rmse_max_z"] = up(max(abs(acc[m]["z"]) for m in METHODS))
    checks.append(("RMSE of every method compatible with the shot noise of the ideal circuits (three standard deviations)",
                   all(abs(acc[m]["z"]) < 3 for m in METHODS), ACCURACY))
    checks.append(("RMSE of the TSM larger than those of the WMM and the PDM",
                   acc["tsm"]["rmse"] > max(acc["wmm"]["rmse"], acc["pdm"]["rmse"]), ACCURACY))
    #   the RMSE against the shot-noise RMSE, per method, as the text states it: the relative excess in percent
    excess = {m: acc[m]["rmse"] / acc[m]["shot"] - 1 for m in METHODS}
    for m in METHODS:
        out[f"rmse_excess_{m}"] = fx(100 * excess[m], 0)
    out["_rmse_excess"] = excess
    out["rmse_tsm_within"] = f"{max(1, int(np.ceil(100 * abs(excess['tsm']) - 1e-9)))}"
    checks.append(("RMSE of the TSM within 3% of its shot-noise RMSE; RMSEs of the WMM and the PDM above theirs, by less than "
                   "twice the relative statistical uncertainty of an RMSE",
                   abs(excess["tsm"]) < 0.03 and all(0 < excess[m] < 2 * acc[m]["rel"] for m in ("wmm", "pdm")), ACCURACY))
    checks.append(("the variance of the ideal circuits is the larger part of the mean squared error of every method",
                   all(acc[m]["shot"] ** 2 > 0.5 * acc[m]["rmse"] ** 2 for m in METHODS), ACCURACY))
    #   ratio of the mean-square errors, TSM to the mean of WMM and PDM: measured and from the variances of the ideal circuits
    probe = np.mean([acc["wmm"]["rmse"] ** 2, acc["pdm"]["rmse"] ** 2])
    probe0 = np.mean([acc["wmm"]["shot"] ** 2, acc["pdm"]["shot"] ** 2])
    out["mse_ratio"] = fx(acc['tsm']['rmse'] ** 2 / probe, 1)
    out["mse_ratio_ideal"] = fx(acc['tsm']['shot'] ** 2 / probe0, 1)
    ratio_rels = []
    for m in ("wmm", "pdm"):                               # the two ratios separately, as the text states them
        ratio, ratio0 = (acc["tsm"][k] ** 2 / acc[m][k] ** 2 for k in ("rmse", "shot"))
        out[f"mse_ratio_{m}"] = fx(ratio, 1)
        assert fx(ratio0, 1) == out["mse_ratio_ideal"]    # equal variances of the WMM and the PDM at theta_W = pi/4
        ratio_rel = 2 * np.hypot(acc["tsm"]["rel"], acc[m]["rel"])
        ratio_rels.append(float(ratio_rel))
        checks.append((f"mean squared error of the TSM larger than that of the {NAME[m]}; the ratio agrees with that of the "
                       "ideal circuits within its statistical uncertainty, which is about as large as its distance from 1",
                       ratio > 1 and abs(ratio - ratio0) < ratio_rel * ratio and 0.5 < (ratio - 1) / (ratio_rel * ratio) < 2,
                       ACCURACY))
    out["shots_ratio_ideal"] = fx(3 * acc['tsm']['shot'] ** 2 / probe0, 0)
    #   relative statistical uncertainty of a ratio of two mean squared errors (independent data points of two methods)
    out["mse_ratio_rel"] = fx(100 * max(ratio_rels), 0)
    rel = np.sqrt(sum(acc[m]["rel"] ** 2 for m in ("tsm",)) * 4 + (acc["wmm"]["rel"] ** 2 + acc["pdm"]["rel"] ** 2))
    checks.append(("measured ratio of the mean-square errors (TSM to WMM and PDM) compatible with the ratio for the ideal circuits",
                   abs(acc["tsm"]["rmse"] ** 2 / probe - acc["tsm"]["shot"] ** 2 / probe0) < 3 * rel * acc["tsm"]["shot"] ** 2 / probe0,
                   ACCURACY))
    #   standard errors of the data (sample variances) against the variances of the ideal circuits, Eq. (var_main)
    #   per method: root mean square of the standard errors relative to the shot-noise RMSE.  (The ratio of a single data
    #   point fluctuates by several percent at 500 shots, so that its range widens with the number of data points.)  A
    #   reduction 1 - delta of the expectation values changes the variances at theta_W = pi/4 by about 2 delta on average.
    se_rms = {m: float(np.sqrt(sum(e["se"] ** 2 for e in ev if e["method"] == m) / sum(e["var0"] for e in ev if e["method"] == m)))
              for m in METHODS}
    se_dev = max(abs(v - 1) for v in se_rms.values())
    out["se_rms_dev"] = f"{max(1, int(np.ceil(100 * se_dev - 1e-9)))}"
    checks.append(("root mean square of the standard errors within 3% of the shot-noise RMSE for every method (theta_W = pi/4)",
                   se_dev < 0.03, ACCURACY))
    checks.append(("shift toward 2 positive by more than three standard errors for the WMM and the PDM",
                   all(sh[m][0] > 3 * sh[m][1] for m in ("wmm", "pdm")), ACCURACY))
    checks.append(("shift of the TSM compatible with zero (two standard errors)", abs(sh["tsm"][0]) < 2 * sh["tsm"][1], ACCURACY))
    #   an error that flips an outcome with probability p reduces an expectation value by the factor 1 - 2p; a circuit
    #   has at most four two-qubit gates and two readouts
    budget = 2 * (4 * p2_max + 2 * spam_max)
    out["_delta_budget"] = budget
    checks.append(("delta of the WMM and the PDM between a tenth of and the full error budget of a circuit",
                   all(0.1 * budget < sh[m][0] / 2 < budget for m in ("wmm", "pdm")), ACCURACY))
    #   PDM: one readout, of the probe.  At q = 0 every ideal outcome is +1 (bit 0) and at q = 4 it is -1 (bit 1), so
    #   that the readout alone shifts the estimates by 4 p_meas_0 and 4 p_meas_1; the rest comes from the gates (at most
    #   four two-qubit gates per circuit)
    diff = sh[("pdm", "4")][0] - sh[("pdm", "0")][0]
    diff_se = float(np.hypot(sh[("pdm", "4")][1], sh[("pdm", "0")][1]))
    out["shift_diff_pdm"] = pm(diff, diff_se)
    out["_readout"] = dict(shift0=sh[("pdm", "0")], shift4=sh[("pdm", "4")], p0=read0, p1=read1)
    checks.append(("PDM: difference of the shifts at q = 4 and q = 0 within two standard errors of 4 (p1 - p0) of the readout",
                   all(abs(diff - 4 * (b - a)) < 2 * diff_se for a, b in zip(read0, read1)), "Reduced probe coherence (appendix)"))
    checks.append(("PDM: shifts at q = 0 and q = 4 not below the readout contribution and the rest within the budget of the gates "
                   "(two standard errors)",
                   all(-2 * sh[("pdm", t)][1] < sh[("pdm", t)][0] - 4 * r[-1] and sh[("pdm", t)][0] - 4 * r[0] < 16 * p2_max + 2 * sh[("pdm", t)][1]
                       for t, r in (("0", read0), ("4", read1))), "Reduced probe coherence (appendix)"))
    #   WMM: two readouts, whose errors reduce the expectation value of the product by (1 - p0 - p1)^2, that is,
    #   delta = 2 (p0 + p1) to first order; the rest comes from the gates (at most three two-qubit gates per circuit)
    read_wmm = [2 * (a + b) for a, b in zip(read0, read1)]
    out["readout_delta_wmm"] = span(read_wmm)
    d_wmm, d_wmm_se = sh["wmm"][0] / 2, sh["wmm"][1] / 2
    checks.append(("WMM: delta not below the readout contribution 2 (p0 + p1) and the rest within the budget of the gates "
                   "(two standard errors)",
                   -2 * d_wmm_se < d_wmm - max(read_wmm) and d_wmm - min(read_wmm) < 6 * p2_max + 2 * d_wmm_se,
                   "Reduced probe coherence (appendix)"))
    #   what remains after the readout contribution, against the contribution of the two-qubit gates in the extreme case
    #   that every gate error flips the outcome: a flipped fraction n p2 gives delta = 2 n p2, that is, a shift of
    #   4 n p2 at q = 0 or 4 (at most four two-qubit gates in a circuit of the PDM and three in a circuit of the WMM)
    r0, r4 = float(np.mean(read0)), float(np.mean(read1))
    out["readout_shift_diff"] = span([4 * (b - a) for a, b in zip(read0, read1)])
    rest_pdm = {t: (sh[("pdm", t)][0] - 4 * r, sh[("pdm", t)][1]) for t, r in (("0", r0), ("4", r4))}
    rest_wmm = (d_wmm - float(np.mean(read_wmm)), d_wmm_se)
    out["_rest"] = dict(pdm0=rest_pdm["0"], pdm4=rest_pdm["4"], wmm=rest_wmm)
    out["gate_shift_pdm"], out["gate_delta_wmm"] = fx(16 * p2_max, 3), fx(6 * p2_max, 3)
    #   upper ends of the ranges that the readout and the gates explain, and the statement of the text with the
    #   numbers as printed: readout alone <= observed <= readout plus the gate contribution in the extreme case
    out["gate_sum0_pdm"], out["gate_sum4_pdm"] = fx(4 * r0 + 16 * p2_max, 3), fx(4 * r4 + 16 * p2_max, 3)
    out["gate_sum_wmm"] = fx(float(np.mean(read_wmm)) + 6 * p2_max, 3)
    shown = lambda text: float(text.split("\\pm")[0])
    checks.append(("observed shifts of the PDM between the readout contribution and its sum with the contribution of the "
                   "two-qubit gates in the extreme case, with the numbers as printed",
                   float(out["readout_shift_0"]) <= shown(out["shift0_pdm"]) <= float(out["gate_sum0_pdm"])
                   and float(out["readout_shift_4"]) <= shown(out["shift4_pdm"]) <= float(out["gate_sum4_pdm"]),
                   "Reduced probe coherence (appendix)"))
    #   WMM: delta with its standard error, and its distance from the upper end of the range (readout plus the gates in
    #   the extreme case) in standard errors; the text states that delta lies above this end by that many standard errors
    out["delta_wmm_pm"] = pm(d_wmm, d_wmm_se)
    over_wmm = (d_wmm - (float(np.mean(read_wmm)) + 6 * p2_max)) / d_wmm_se
    out["_delta_wmm_over"] = float(over_wmm)
    out["delta_wmm_over_z"] = fx(over_wmm, 1)
    checks.append(("WMM: delta above the readout contribution and above its sum with the contribution of the two-qubit gates in "
                   "the extreme case by between 0.5 and 1.5 standard errors, with the numbers as printed",
                   float(out["readout_delta_wmm"]) <= float(out["delta_wmm"]) and 0.5 <= over_wmm <= 1.5
                   and float(out["delta_wmm"]) > float(out["gate_sum_wmm"]), "Reduced probe coherence (appendix)"))
    #   delta of the PDM in the text is half the mean shift over the data points with q = 0 and with q = 4; the same
    #   weighted average of the readout contributions, and the fractions of delta that the readout explains
    n0 = len([e for e in ev if e["method"] == "pdm" and close(e["exact"], 0.0)])
    n4 = len([e for e in ev if e["method"] == "pdm" and close(e["exact"], 4.0)])
    assert n0 + n4 == out["n_ext"]
    out["n_ext0_word"], out["n_ext4_word"] = WORD.get(n0, str(n0)), WORD.get(n4, str(n4))
    read_pdm = (n0 * 4 * r0 + n4 * 4 * r4) / (n0 + n4) / 2
    out["readout_delta_pdm"] = fx(read_pdm, 3)
    frac = {"wmm": float(np.mean(read_wmm)) / d_wmm, "pdm": read_pdm / (sh["pdm"][0] / 2)}
    out["_readout_fraction"] = frac
    checks.append(("readout errors give about half of delta (WMM and PDM); the rest of delta is below the contribution of the "
                   "two-qubit gates in the extreme case for the PDM (8 p2) and about one standard error above it for the WMM (6 p2)",
                   all(0.4 < f < 0.6 for f in frac.values()) and sh["pdm"][0] / 2 - read_pdm < 8 * p2_max
                   and out["delta_wmm_over_z"] == "1.0", ACCURACY))
    #   the conclusion gives the two reductions in words
    checks.append(("reduction of the measured expectation values of about two percent (WMM) and one percent (PDM)",
                   round(100 * d_wmm) == 2 and round(100 * sh["pdm"][0] / 2) == 1, "Conclusion"))
    for m in ("wmm", "pdm"):
        d = sh[m][0] / 2
        #   shots per circuit at which the squared shift delta^2 (2 - q)^2 equals the variance, averaged over the data points
        v = [e for e in ev if e["method"] == m]
        n_star = sum(e["var0"] * SHOTS for e in v) / sum((d * (2 - e["exact"])) ** 2 for e in v)
        out[f"_n_star_{m}"] = float(n_star)
        out[f"n_star_{m}"] = sci(n_star)
    checks.append(("shots at which the shift equals the statistical error above the number of shots used (WMM and PDM)",
                   all(out[f"_n_star_{m}"] > 2 * SHOTS for m in ("wmm", "pdm")), ACCURACY))
    #   the same shift raises the expected RMSE at the shots used: mean squared shift over mean variance = N / N*
    for m in ("wmm", "pdm"):
        out[f"rmse_shift_{m}"] = fx(100 * (np.sqrt(1 + SHOTS / out[f"_n_star_{m}"]) - 1), 0)
        printed = sig2(out[f"_n_star_{m}"])                    # the rise follows from the printed value of N* as well
        assert fx(100 * (np.sqrt(1 + SHOTS / printed) - 1), 0) == out[f"rmse_shift_{m}"]
    checks.append(("the shift toward 2 raises the expected RMSE by less than the observed excess (WMM and PDM)",
                   all(np.sqrt(1 + SHOTS / out[f"_n_star_{m}"]) - 1 < excess[m] for m in ("wmm", "pdm")), ACCURACY))

    # ---------------- groups of data points (group_key): mean deviation from the exact values, with the shared circuits
    grp, gstat = groups_of(dv, dv.evals(main_sets, distinct=False))
    ranked = sorted(gstat, key=lambda k: -abs(gstat[k][0]) / gstat[k][1])
    top, second = ranked[0], ranked[1]
    z_top, z_second = (abs(gstat[k][0]) / gstat[k][1] for k in (top, second))
    out["group_n"] = len(gstat)
    out["group_sizes"] = " or ".join(WORD[n] for n in sorted({g[2] for g in gstat.values()}))
    assert len({g[2] for g in gstat.values()}) == 2
    out["group_top"] = "|".join(str(x) for x in top)
    out["group_top_z"] = fx(z_top, 1)
    out["group_top_mean"] = pm(abs(gstat[top][0]), gstat[top][1])
    out["group_top_n_word"] = WORD[gstat[top][2]]
    out["group_second_z"] = up(z_second)
    #   probability that at least one of so many independent normal group means deviates this far
    p_one = 1 - erf(z_top / np.sqrt(2))
    p_any = 1 - (1 - p_one) ** len(gstat)
    out["_group_p_any"] = float(p_any)
    out["group_p_any"] = fx(100 * p_any, 0)
    #   the text names the group: the squared disturbance evaluated by the PDM for alpha = 1 with the anti-optimal correction
    pdm_points = [e for e in ev if e["method"] == "pdm"]
    rest = [e for e in pdm_points if e["ident"] not in grp[top]]
    acc_rest = rmse_of(dv, rest)
    out["rmse_pdm_rest"], out["shot_pdm_rest"] = fx(acc_rest['rmse'], 3), fx(acc_rest['shot'], 3)
    out["_group"] = {"|".join(str(x) for x in k): list(v) for k, v in gstat.items()}
    checks.append(("the group of data points with the largest mean deviation is the squared disturbance of the PDM for alpha = 1 "
                   "with the anti-optimal correction, below the exact values by more than three standard errors; every other "
                   "group within three standard errors",
                   top == ("pdm", "dist", 1.0, round(PI / 2, 6), "anti") and gstat[top][0] < 0 and z_top > 3 and z_second < 3
                   and len(rest) == len(pdm_points) - gstat[top][2], ACCURACY))
    checks.append(("without this group, the RMSE of the PDM within 3% of its shot-noise RMSE",
                   abs(acc_rest["rmse"] / acc_rest["shot"] - 1) < 0.03, ACCURACY))
    #   the other disturbance evaluations in the same settings (TSM and WMM, same state and correction)
    for m in ("tsm", "wmm"):
        k = (m, "dist", 1.0, round(PI / 2, 6), "anti")
        out[f"group_same_{m}"] = pm(gstat[k][0], gstat[k][1])
    checks.append(("TSM and WMM in the same settings (disturbance, alpha = 1, anti-optimal correction) within one standard error "
                   "of the exact values on average",
                   all(abs(gstat[(m, "dist", 1.0, round(PI / 2, 6), "anti")][0]) < gstat[(m, "dist", 1.0, round(PI / 2, 6), "anti")][1]
                       for m in ("tsm", "wmm")), ACCURACY))
    #   the same quantity and correction of the PDM in the other two states: circuits that differ from those of the
    #   group only in the preparation of the input state
    others = {a: gstat[("pdm", "dist", a, round(PI / 2, 6), "anti")] for a in (0.5, 0.0)}
    out["group_pdm_anti_half"], out["group_pdm_anti_zero"] = (pm(others[a][0], others[a][1]) for a in (0.5, 0.0))
    checks.append(("squared disturbance of the PDM with the anti-optimal correction for alpha = 0.5 and alpha = 0 within one "
                   "standard error of the exact values on average",
                   all(abs(v[0]) < v[1] for v in others.values()), ACCURACY))
    #   the shift delta (2 - q) of the PDM in these settings, for comparison with the deviation of the group
    out["group_top_shift_max"] = fx(sh['pdm'][0] / 2 * max(abs(2 - e['exact']) for e in grp[top].values()), 3)

    # ---------------- repetition of the job that contains the circuits of this group (a campaign of its own)
    collected = repetition_files(rep_dir or os.path.join(ROOT, "results", REPEAT_FOLDER))
    if collected is not None:
        shift_max = sh["pdm"][0] / 2 * max(abs(2 - e["exact"]) for e in grp[top].values())
        rep_out, rep_checks = repetition(dv, grp, gstat, top, shift_max, *collected)
        out.update(rep_out)
        checks.extend(rep_checks)
        # the text names the days on which the jobs were completed, the repetition included, and the appendix on the
        # execution names the further job beside the table of the jobs whose data enter the figures and the tables
        times_all = times + [dt.datetime.fromisoformat(out["_repeat"]["completed"])]
        out["hw_dates"], out["hw_dates_bib"] = date_range(times_all), date_span(times_all)
        out["TEXT_REPEAT_JOBS"] = (r"The two programs of the data set with $\theta_{B}=\pi/2$, $\alpha=1$, and the "
                                   r"anti-optimal correction were executed a second time in a further job, completed on "
                                   rf"{out['repeat_date']} (UTC), whose data enter only Appendix~\ref{{sec:stat_rmse}}.")
    out["TABLE_ACCURACY"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:accuracy}",
        r"Accuracy of the three methods on \texttt{reimei}, for the TSM and for the WMM and the PDM at $\theta_{W}=\pi/4$.",
        r"A data point is an evaluation of a squared error or a squared disturbance with a distinct set of circuits (Sec.~\ref{subsubsec:implementation}); it uses three circuits in the TSM and one circuit in the WMM and the PDM.",
        r"The root-mean-square error (RMSE) is the square root of the mean squared deviation of the estimates from the exact values of Eq.~\eqref{eq:model_traj}, taken over the data points of a method.",
        r"It contains the statistical error and the systematic shifts caused by the device.",
        r"The shot-noise RMSE is the value expected from the statistical error alone, the square root of the mean of the variances \eqref{eq:var_main} of the data points.",
        r"The last column gives the mean shift of the estimates toward the value $2$ in the settings with $q=0$ or $q=4$, where the ideal outcomes of the WMM and the PDM are deterministic.",
        rf"Each method has ${acc['tsm']['n']}$ data points, ${acc['tsm']['n_ext']}$ of which belong to these settings, and each circuit was executed with $N={SHOTS}$ shots.}}",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Method & \shortstack{Shots per\\data point} & \shortstack{Data\\points} & RMSE & \shortstack{Shot-noise\\RMSE} & \shortstack{Shift toward $2$\\at $q\in\{0,4\}$} \\", r"\midrule",
        *acc_rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- distance Delta from the boundary of the dichotomic relation, Eq. (Delta)
    #   Delta = te^2 + tn^2 + 2 te tn sqrt(1 - D^2) - D^2 with te^2 = eps^2 (1 - eps^2 / 4), D = sin(theta_B)
    #   standard configuration (D = 1): Delta = 1 - [(eps^2 - 2)^2 + (eta^2 - 2)^2] / 4, estimated without bias
    #   [(x_hat - 2)^2 - se^2 is unbiased for (x - 2)^2], unweighted mean over the settings of a mixture
    def delta_of(eps2: float, eta2: float, theta_b: float) -> float:
        te2, tn2 = eps2 * (1 - eps2 / 4), eta2 * (1 - eta2 / 4)
        return te2 + tn2 + 2 * np.sqrt(max(te2 * tn2, 0.0)) * abs(np.cos(theta_b)) - np.sin(theta_b) ** 2

    def delta_expected(settings: list, theta_b: float, d: float) -> float:
        """Mean of Delta over the settings (pairs of exact values) if every estimate is shifted by d (2 - q)."""
        return float(np.mean([delta_of(e + d * (2 - e), n + d * (2 - n), theta_b) for e, n in settings]))

    reduction = {"tsm": 0.0, "wmm": sh["wmm"][0] / 2, "pdm": sh["pdm"][0] / 2}
    std = dv.evals(STANDARD_SETS, distinct=False)
    alphas = sorted({e["alpha"] for e in std}, reverse=True)
    delta_rows, delta, expected, members = [], {}, {}, {}
    for a in alphas:
        cells, n_set = [r"$\pi/2$", f"${a:g}$"], None
        for m in METHODS:
            v = [e for e in std if e["method"] == m and e["alpha"] == a]
            pairs = {}
            for e in v:
                pairs.setdefault((round(e["theta_a"], 9), e["correction"]), {})[e["quantity"]] = e["exact"]
            n = len(pairs)
            assert n in (5, 10) and len(v) == 2 * n and (n_set is None or n_set == n)
            n_set = n
            val = 1.0 - sum((e["estimate"] - 2) ** 2 - e["se"] ** 2 for e in v) / (4 * n)
            uniq, mult = {}, {}
            for e in v:
                uniq[e["ident"]] = e
                mult[e["ident"]] = mult.get(e["ident"], 0) + 1
            es = list(uniq.values())
            first = dv.linear(es, [-(e["estimate"] - 2) / 2 * mult[e["ident"]] / n for e in es], deviation=False)[1]
            second = sum((mult[e["ident"]] / n) ** 2 * 2 * e["se"] ** 4 / 16 for e in es)
            err = float(np.sqrt(first ** 2 + second))
            delta[("std", a, m)] = (float(val), err)
            members[("std", a, m)] = [(e, mult[e["ident"]], n) for e in es]
            expected[("std", a, m)] = delta_expected([(x["err"], x["dist"]) for x in pairs.values()], PI / 2, reduction[m])
            cells.append(f"${pm(val, err)}$")
        delta_rows.append(" & ".join(cells[:2] + [f"${n_set}$"] + cells[2:]) + r" \\")
    #   the averages of the TSM for the three states share the circuits that prepare the eigenstate; their mean over all
    #   settings of the standard configuration, with the same estimator and the shared circuits taken into account
    v = [e for e in std if e["method"] == "tsm"]
    n_all = len(v) // 2
    val_all = 1.0 - sum((e["estimate"] - 2) ** 2 - e["se"] ** 2 for e in v) / (4 * n_all)
    uniq, mult = {}, {}
    for e in v:
        uniq[e["ident"]] = e
        mult[e["ident"]] = mult.get(e["ident"], 0) + 1
    es = list(uniq.values())
    first = dv.linear(es, [-(e["estimate"] - 2) / 2 * mult[e["ident"]] / n_all for e in es], deviation=False)[1]
    second = sum((mult[e["ident"]] / n_all) ** 2 * 2 * e["se"] ** 4 / 16 for e in es)
    err_all = float(np.sqrt(first ** 2 + second))
    assert n_all == 10 * len(alphas)
    assert abs(val_all - np.mean([delta[("std", a, "tsm")][0] for a in alphas])) < 1e-12
    out["Delta_tsm_all"], out["Delta_tsm_all_n"] = pm(val_all, err_all), str(n_all)
    out["Delta_tsm_all_z"] = fx(abs(val_all) / err_all, 1)
    out["_Delta_tsm_all"] = [float(val_all), err_all]
    checks.append(("Delta of the TSM negative for the three states of the standard configuration; their mean over all "
                   "settings within two standard errors of zero",
                   all(delta[("std", a, "tsm")][0] < 0 for a in alphas) and abs(val_all) < 2 * err_all, CIRCLE))
    #   theta_B = pi/3 in the maximally mixed state, at the settings where neither the transformed error nor the
    #   transformed disturbance vanishes (theta_A = pi/6 and 7 pi/6); the cross term is estimated to
    #   first order, which is biased where one of the two vanishes
    tb = PI / 3
    tilted = [e for e in dv.evals((TILTED_SET,), distinct=False)
              if min(abs(e["theta_a"] - PI / 6), abs(e["theta_a"] - 7 * PI / 6)) < 1e-6]
    cells = [r"$\pi/3$", "$0$"]
    for m in METHODS:
        by = {}
        for e in tilted:
            if e["method"] == m:
                by.setdefault((round(e["theta_a"], 6), e["correction"]), {})[e["quantity"]] = e
        n = len(by)
        assert n == 4 and all(len(v) == 2 for v in by.values())
        lhs, es, cs = 0.0, [], []
        for v in by.values():
            a2, da = tilde2(v["err"]["estimate"], v["err"]["se"])
            b2, db = tilde2(v["dist"]["estimate"], v["dist"]["se"])
            assert a2 > 0 and b2 > 0
            lhs += (a2 + b2 + 2 * np.sqrt(a2 * b2) * np.cos(tb)) / n
            es += [v["err"], v["dist"]]
            cs += [(1 + np.sqrt(b2 / a2) * np.cos(tb)) * da / n, (1 + np.sqrt(a2 / b2) * np.cos(tb)) * db / n]
        lhs_se = dv.linear(es, cs, deviation=False)[1]
        delta[("tilted", 0.0, m)] = (float(lhs - np.sin(tb) ** 2), float(lhs_se))
        expected[("tilted", 0.0, m)] = delta_expected([(v["err"]["exact"], v["dist"]["exact"]) for v in by.values()], tb,
                                                      reduction[m])
        cells.append(f"${pm(lhs - np.sin(tb) ** 2, lhs_se, 2)}$")
    delta_rows.append(" & ".join(cells[:2] + [f"${n}$"] + cells[2:]) + r" \\")
    out["tilted_bound"] = fx(np.sin(tb) ** 2, 2)
    out["tilted_angles"] = r"$\theta_{A}=\pi/6$ and $7\pi/6$"
    assert all(abs(delta_expected([(2 - 2 * np.cos(t), 2 - 2 * np.cos(tb - t))], tb, 0.0)) < 1e-12 for t in (0.0, PI / 6, tb))
    out["_Delta"] = {f"{k[0]}|{k[1]:g}|{k[2]}": [*v, expected[k]] for k, v in delta.items()}
    out["n_delta_word"] = WORD[len(delta)]
    std_keys = [k for k in delta if k[0] == "std"]
    out["Delta_abs_max"] = fx(max(abs(delta[k][0]) for k in std_keys), 3)                 # the largest entry of the table
    out["Delta_se_min"] = fx(min(delta[k][1] for k in std_keys), 3)
    out["Delta_se_max"] = fx(max(delta[k][1] for k in std_keys), 3)
    out["Delta_tilted_se_min"] = fx(min(delta[k][1] for k in delta if k[0] == 'tilted'), 2)
    out["Delta_tilted_se_max"] = fx(max(delta[k][1] for k in delta if k[0] == 'tilted'), 2)
    zs = {k: abs(delta[k][0] - expected[k]) / delta[k][1] for k in delta}
    out["Delta_tsm_max_z"] = up(max(z for k, z in zs.items() if k[0] == "std" and k[2] == "tsm"))
    out["Delta_probe_max_z"] = up(max(z for k, z in zs.items() if k[0] == "std" and k[2] != "tsm"))
    out["Delta_tilted_max_z"] = up(max(abs(delta[k][0]) / delta[k][1] for k in delta if k[0] == "tilted"))
    out["tilted_settings_word"] = WORD[4]
    for m in METHODS:                         # the maximally mixed state in the standard configuration
        out[f"Delta_mixed_{m}"] = pm(*delta[("std", 0.0, m)], 3)
    out["Delta_mixed_max_z"] = up(max(abs(delta[("std", 0.0, m)][0]) / delta[("std", 0.0, m)][1] for m in METHODS))
    for m in ("wmm", "pdm"):
        out[f"_Delta_pred_{m}"] = expected[("std", alphas[0], m)]
        out[f"Delta_pred_{m}"] = fx(expected[('std', alphas[0], m)], 2)
        assert all(abs(expected[k] - expected[("std", alphas[0], m)]) < 1e-9 for k in std_keys if k[2] == m)
        assert abs(expected[("std", alphas[0], m)] - (2 * reduction[m] - reduction[m] ** 2)) < 1e-9
        out[f"Delta_tilted_pred_{m}"] = fx(expected[('tilted', 0.0, m)], 2)
    checks.append(("Delta in the standard configuration below 0.1 in magnitude for all mixtures and methods",
                   all(abs(delta[k][0]) < 0.1 for k in std_keys), CIRCLE))
    checks.append(("Delta of the TSM within 2.5 standard errors of zero (standard configuration and theta_B = pi/3)",
                   all(z < 2.5 for k, z in zs.items() if k[2] == "tsm"), CIRCLE))
    #   WMM and PDM against the displacement that their shifts at q = 0 and 4 imply: the text states that all averages
    #   are positive, that all but one agree with the displacement, and it traces the remaining one to an estimate
    probe = {k: z for k, z in zs.items() if k[0] == "std" and k[2] != "tsm"}
    far = [k for k, z in probe.items() if z > 2.0]
    near = [k for k in probe if k not in far]
    out["Delta_probe_n_word"], out["Delta_probe_near_word"] = WORD[len(probe)], WORD[len(near)]
    out["Delta_probe_near_max_z"] = up(max(probe[k] for k in near))
    checks.append(("Delta of the WMM and the PDM positive in the standard configuration; all but one average within 1.5 standard "
                   "errors of the displacement expected from delta, and that one above it by less than three standard errors",
                   all(delta[k][0] > 0 for k in probe) and len(far) == 1 and max(probe[k] for k in near) < 1.5
                   and delta[far[0]][0] > expected[far[0]] and probe[far[0]] < 3.0, ACCURACY))
    #   the average that exceeds its displacement: the estimate whose replacement by the exact value changes it most
    k_far = far[0]
    assert k_far == ("std", 0.5, "wmm")                      # named in the text
    change = {}
    for e, mu, n in members[k_far]:                         # change of the average if the estimate had its exact value
        change[e["ident"]] = (-mu * ((e["estimate"] - 2) ** 2 - (e["exact"] - 2) ** 2) / (4 * n), e, mu)
    c_top, e_top, mu_top = max(change.values(), key=lambda t: abs(t[0]))
    out["Delta_far_part"] = fx(c_top, 3)
    out["Delta_far_est_z"] = fx(abs(e_top['estimate'] - e_top['exact']) / e_top['se'], 1)
    out["_Delta_far"] = dict(row=list(k_far), part=float(c_top), quantity=e_top["quantity"], theta_a=e_top["theta_a"], settings=mu_top,
                             estimate=e_top["estimate"], exact=e_top["exact"], se=e_top["se"])
    checks.append(("the estimate that contributes most to this average is the squared error at theta_A = 3 pi / 4, which enters two "
                   "settings and lies below its exact value by more than 2.5 standard errors; without its deviation the average "
                   "is within 1.5 standard errors of the displacement",
                   e_top["quantity"] == "err" and close(e_top["theta_a"], 3 * PI / 4) and mu_top == 2
                   and (e_top["exact"] - e_top["estimate"]) > 2.5 * e_top["se"] and c_top > 0
                   and abs(delta[k_far][0] - c_top - expected[k_far]) < 1.5 * delta[k_far][1], CIRCLE))
    checks.append(("Delta at theta_B = pi/3 within 2.5 standard errors of zero for the three methods",
                   all(abs(delta[k][0]) < 2.5 * delta[k][1] for k in delta if k[0] == "tilted"), COMMUTATOR))
    out["TABLE_DELTA"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:delta}",
        r"Difference $\Delta$ between the two sides of Eq.~\eqref{eq:ozawa-edr3} [Eq.~\eqref{eq:Delta}] for the pairs evaluated on \texttt{reimei}, averaged over the settings of each row, with its standard error.",
        r"Each row belongs to an observable $B=\cos(\theta_{B})Z+\sin(\theta_{B})Y$ and an input state $\rho_{\alpha}$, and the column Settings gives the number of settings in the average.",
        r"A pair on the boundary has $\Delta=0$, a pair inside the allowed region has $\Delta>0$, and a pair in the forbidden region has $\Delta<0$.",
        rf"For $\theta_{{B}}=\pi/3$, the average is taken over the settings with {out['tilted_angles']}, at which neither $\tilde{{\varepsilon}}_{{\text{{O}}}}$ nor $\tilde{{\eta}}_{{\text{{O}}}}$ vanishes.}}",
        r"\begin{tabular}{cccccc}", r"\toprule",
        r"$\theta_{B}$ & $\alpha$ & Settings & TSM & WMM & PDM \\", r"\midrule",
        *delta_rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- Heisenberg's relation in the pure state: product at theta_A = pi/4 with the optimal correction
    #   (C_AB = 1; the paper states the violation without the numbers)
    pure = [e for e in dv.evals(("hw-pure",), distinct=False) if close(e["theta_a"], PI / 4) and e["correction"] == "opt"]
    for m in METHODS:
        pair = {e["quantity"]: e for e in pure if e["method"] == m}
        prod = np.sqrt(pair["err"]["estimate"] * pair["dist"]["estimate"])
        prod_se = dv.linear([pair["err"], pair["dist"]],
                            [0.5 * np.sqrt(pair["dist"]["estimate"] / pair["err"]["estimate"]),
                             0.5 * np.sqrt(pair["err"]["estimate"] / pair["dist"]["estimate"])], deviation=False)[1]
        out[f"_prod_{m}"] = [float(prod), float(prod_se)]
        checks.append((f"{NAME[m]}: product of error and disturbance at theta_A = pi/4 (alpha = 1) below C_AB = 1 by more than five standard errors",
                       prod + 5 * prod_se < 1.0, CIRCLE))

    out["heis_min_z"] = str(int(np.floor(min((1.0 - out[f"_prod_{m}"][0]) / out[f"_prod_{m}"][1] for m in METHODS))))
    assert int(out["heis_min_z"]) >= 5

    # ---------------- relations governed by C_AB: every evaluated pair of a state with alpha > 0 on the allowed side
    #   (Ozawa's relation and Branciard's relation with sigma(A) = sigma(B) = 1 and C_AB = alpha in the standard configuration)
    margins = {"ozawa": [], "branciard": [], "branciard2": []}
    for name in STANDARD_SETS:
        for pr in F.pair(load(FOLDER, name)["points"]):
            if pr["method"] not in METHODS or pr["alpha"] < 1e-9 or not close(pr["theta_b"], PI / 2):
                continue
            if pr.get("theta_w") is not None and not close(pr["theta_w"], PI / 4):
                continue
            c = pr["alpha"]
            e, n = np.sqrt(max(pr["eps2"], 0.0)), np.sqrt(max(pr["eta2"], 0.0))
            margins["ozawa"].append(e * n + e + n - c)
            margins["branciard"].append(e * e + n * n + 2 * e * n * np.sqrt(1 - c * c) - c * c)
            if c < 1 - 1e-9:        # dichotomic form; for alpha = 1 its boundary is that of Eq. (ozawa-edr3), on which the pairs lie
                te2, tn2 = pr["eps2"] * (1 - pr["eps2"] / 4), pr["eta2"] * (1 - pr["eta2"] / 4)
                margins["branciard2"].append(te2 + tn2 + 2 * np.sqrt(max(te2 * tn2, 0.0)) * np.sqrt(1 - c * c) - c * c)
    out["_margin_ozawa_min"] = float(min(margins["ozawa"]))
    out["_margin_branciard_min"] = float(min(margins["branciard"]))
    checks.append(("every evaluated pair of the states with alpha > 0 on the allowed side of Ozawa's relation and of Branciard's relation",
                   min(margins["ozawa"]) > 0 and min(margins["branciard"]) > 0, CIRCLE))
    #   the exact pairs have the margin 1 + 2 te tn (1 - C^2)^(1/2) - C^2 >= 0.75 for C = 0.5
    out["_margin_branciard2_min"] = float(min(margins["branciard2"]))
    checks.append(("every evaluated pair with 0 < alpha < 1 inside the region allowed by Branciard's relation for dichotomic "
                   "observables, away from its boundary (margin above 0.5)", min(margins["branciard2"]) > 0.5, CIRCLE))

    # ---------------- observables that are not maximally incompatible: every estimate against its exact value
    tilt = dv.evals((TILTED_SET,), distinct=False)
    assert all(close(e["estimate"], e["exact"]) for e in tilt if e["se"] == 0)      # no spread only if all outcomes are ideal
    tilt_z = [abs(e["estimate"] - e["exact"]) / e["se"] for e in tilt if e["se"] > 0]
    out["tilted_max_z"], out["tilted_n_est"] = up(max(tilt_z)), len(tilt)
    out["tilted_n_zero_word"] = WORD[len(tilt) - len(tilt_z)]      # the same outcome in every shot: no standard error
    checks.append((f"every estimate for theta_B = pi/3 with a nonvanishing standard error within 3.5 standard errors of its "
                   f"exact value ({len(tilt_z)} of {len(tilt)} estimates; the others equal their exact values)",
                   max(tilt_z) < 3.5 and 0 < len(tilt) - len(tilt_z) < len(tilt), COMMUTATOR))

    # ---------------- markers of a vanishing quantity in the plane of the error and the disturbance
    zero_tsm = [e for e in dv.evals(STANDARD_SETS + (TILTED_SET,)) if e["method"] == "tsm" and close(e["exact"], 0.0)]
    out["zero_tsm_max_z"] = up(max(abs(e["estimate"]) / e["se"] for e in zero_tsm))
    checks.append(("estimates of a vanishing quantity by the TSM within 2.5 standard errors of zero",
                   all(abs(e["estimate"]) < 2.5 * e["se"] for e in zero_tsm), CIRCLE))

    # ---------------- coupling strength (simulation): RMSE over the repetitions against the formula
    sim = load("sim", "strength")
    assert sim["meta"]["reps"] == REPS and sim["meta"]["shots"] == SHOTS
    rows = {}
    for r in sim["points"]:
        if close(r["theta_a"], PI / 4) and r["quantity"] == "err" and r["method"] in ("wmm", "pdm"):
            rows.setdefault(round(r["theta_w"], 6), {})[r["method"]] = r
    tws = sorted(rows)
    x0 = 2 - np.sqrt(2)
    lines = []
    out["sim_mean_max_z"] = up(max(abs(rows[tw][m]["rep_mean"] - x0) / (rows[tw][m]["rep_sd"] / np.sqrt(REPS))
                                   for tw in tws for m in ("wmm", "pdm")))
    for tw in tws:
        s2 = np.sin(2 * tw)
        cells = [("\\pi/4" if close(tw, PI / 4) else f"{tw:g}"), fx(s2, 3)]
        for m in ("wmm", "pdm"):
            r = rows[tw][m]
            th = np.sqrt(sum(r["var_terms"]) / SHOTS)
            rmse = np.hypot(r["rep_mean"] - x0, r["rep_sd"])
            cells += [fx(rmse, 3), fx(th, 3)]
            checks.append((f"simulation {NAME[m]} theta_W={tw:g}: mean within 4 standard errors of the exact value",
                           abs(r["rep_mean"] - x0) < 4 * r["rep_sd"] / np.sqrt(REPS), STRENGTH))
            checks.append((f"simulation {NAME[m]} theta_W={tw:g}: RMSE within 6% of the formula",
                           abs(rmse / th - 1) < 0.06, STRENGTH))
        lines.append(" & ".join(f"${c}$" for c in cells) + r" \\")
    sd = {m: {tw: np.sqrt(sum(rows[tw][m]["var_terms"])) for tw in tws} for m in ("wmm", "pdm")}
    for m in ("wmm", "pdm"):
        ratio = sd[m][tws[0]] / sd[m][tws[-1]]
        out[f"sd_ratio_{m}"] = fx(ratio, 1)
        out[f"shot_ratio_{m}"] = fx(ratio ** 2, 0)
    assert close(tws[0], 0.1) and close(tws[-1], PI / 4)
    out["TABLE_STRENGTH"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:strength}",
        r"Dependence of the statistical error on the coupling strength $\theta_{W}$ in a shot-based simulation for $\alpha=0$, $\theta_{A}=\pi/4$, $\theta_{B}=\pi/2$, and the optimal correction, where $\varepsilon_{\text{O}}^{2}=2-\sqrt{2}\approx0.586$.",
        rf"The table gives the root-mean-square error (RMSE) of the estimates of $\varepsilon_{{\text{{O}}}}^{{2}}$ over ${REPS}$ repetitions with $N={SHOTS}$ shots, and the RMSE predicted by Eq.~\eqref{{eq:var_main}} for unbiased estimates, $[\Var(\hat{{q}})]^{{1/2}}$.}}",
        r"\begin{tabular}{cccccc}", r"\toprule",
        r" & & \multicolumn{2}{c}{WMM} & \multicolumn{2}{c}{PDM} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"$\theta_{W}$ & $\sin(2\theta_{W})$ & RMSE & Predicted & RMSE & Predicted \\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- weak coupling on the quantum computer (hw-weak), with the same settings at theta_W = pi/4
    weak = dv.evals(("hw-weak",))
    assert len(weak) == len(dv.sets["hw-weak"]["points"])
    ta_tex = {0.0: "0", PI / 4: "\\pi/4", PI / 2: "\\pi/2"}
    weak_lines, wk = [], {}
    for tw, tas in ((0.15, (PI / 4,)), (0.3, (0.0, PI / 4, PI / 2)), (PI / 4, (0.0, PI / 4, PI / 2))):
        cells = [("$\\pi/4$" if close(tw, PI / 4) else f"${tw:g}$"), "$" + ",\\,".join(ta_tex[t] for t in tas) + "$"]
        for m in ("wmm", "pdm"):
            if close(tw, PI / 4):
                v = [e for e in dv.evals(("hw-core",), distinct=False) if e["method"] == m and e["correction"] == "opt"
                     and any(close(e["theta_a"], t) for t in tas)]
            else:
                v = [e for e in weak if e["method"] == m and close(e["theta_w"], tw)]
            assert len(v) == 2 * len(tas) and all(any(close(e["theta_a"], t) for t in tas) for e in v)
            a = rmse_of(dv, v)
            wk[(round(tw, 6), m)] = a
            if m == "wmm":
                cells.append(f"${a['n']}$")
            cells += [f"${fx(a['rmse'], 3)}$", f"${fx(a['shot'], 3)}$"]
        weak_lines.append(" & ".join(cells) + r" \\")
    out["_weak"] = {f"{tw}|{m}": v for (tw, m), v in wk.items()}
    checks.append(("RMSE at weak coupling compatible with the shot noise of the ideal circuits (three standard deviations)",
                   all(abs(v["z"]) < 3 for (tw, m), v in wk.items() if tw < 0.7), STRENGTH))
    out["weak_max_z"] = up(max(abs(v["z"]) for (tw, m), v in wk.items() if tw < 0.7))
    out["weak_rel_min"] = fx(100 * min(v['rel'] for (tw, m), v in wk.items() if tw < 0.7), 0)
    out["weak_rel_max"] = fx(100 * max(v['rel'] for (tw, m), v in wk.items() if tw < 0.7), 0)
    zero = {m: [e for e in weak if e["method"] == m and e["exact"] < 1e-9 and close(e["theta_w"], 0.3)] for m in ("wmm", "pdm")}
    for m in ("wmm", "pdm"):
        assert len(zero[m]) == 2                           # one circuit each, independent
        mean = float(np.mean([e["estimate"] for e in zero[m]]))
        err = float(np.sqrt(sum(e["se"] ** 2 for e in zero[m])) / 2)
        out[f"weak_zero_{m}"] = pm(mean, err)
        out[f"_weak_zero_{m}"] = [mean, err]
    #   the shift of the PDM at q = 0 is proportional to 1 / sin^2(2 theta_W) [Eqs. (bias_pdm) and (bias_readout)], so
    #   that the shift observed at theta_W = pi/4 predicts the one at theta_W = 0.3
    s2w = np.sin(0.6)
    pred, pred_se = (v / s2w ** 2 for v in sh[("pdm", "0")])
    out["weak_zero_shift_pred"] = pm(pred, pred_se)
    out["_weak_zero_shift_pred"] = [float(pred), float(pred_se)]
    checks.append(("PDM at q = 0 and theta_W = 0.3 within two standard errors of the shift predicted from the shift at theta_W = pi/4",
                   abs(out["_weak_zero_pdm"][0] - pred) < 2 * np.hypot(out["_weak_zero_pdm"][1], pred_se), STRENGTH))
    checks.append(("standard error of the PDM at q = 0 and theta_W = 0.3 below one third of that of the WMM",
                   out["_weak_zero_pdm"][1] < out["_weak_zero_wmm"][1] / 3, STRENGTH))
    out["weak_zero_se_ratio"] = fx(out['_weak_zero_wmm'][1] / out['_weak_zero_pdm'][1], 0)
    out["TABLE_WEAK"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:weak}",
        r"Root-mean-square error (RMSE) of the WMM and the PDM on \texttt{reimei} at three coupling strengths, for $\alpha=0$, $\theta_{B}=\pi/2$, and the optimal correction.",
        r"The RMSE is taken over the $n$ evaluations of $\varepsilon_{\text{O}}^{2}$ and $\eta_{\text{O}}^{2}$ at the listed detuning angles, and the shot-noise RMSE is the value expected from Eq.~\eqref{eq:var_main} for the same evaluations.",
        rf"Each circuit was executed with $N={SHOTS}$ shots.}}",
        r"\begin{tabular}{ccccccc}", r"\toprule",
        r" & & & \multicolumn{2}{c}{WMM} & \multicolumn{2}{c}{PDM} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"$\theta_{W}$ & $\theta_{A}$ & $n$ & RMSE & \shortstack{Shot-noise\\RMSE} & RMSE & \shortstack{Shot-noise\\RMSE} \\", r"\midrule",
        *weak_lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- variance check of the simulation
    ratios = []
    for folder, name in (("sim-stat", "circle"), ("sim-stat", "tilted"), ("sim", "strength"), ("sim", "circle-weak")):
        res = load(folder, name)
        assert res["meta"]["reps"] == REPS and res["meta"]["shots"] == SHOTS
        seen_id = set()                                    # evaluations with identical circuits share their samples
        for r in res["points"]:
            if r["method"] in METHODS:
                p = Data._point(r)
                ident = (p.method, tuple(s.key for s in p.specs), round(p.mean_o, 9))
                var = sum(r["var_terms"]) / SHOTS
                if var > 1e-9 and ident not in seen_id:
                    ratios.append(r["rep_sd"] / np.sqrt(var))
                seen_id.add(ident)
    out.update(sd_check_min=fx(min(ratios), 2), sd_check_max=fx(max(ratios), 2), sd_check_n=len(ratios))
    cover = [r for folder, name in (("sim-stat", "circle"), ("sim-stat", "tilted"), ("sim", "strength"), ("sim", "circle-weak"))
             for r in load(folder, name)["points"] if r["method"] in METHODS]
    assert sorted({r["alpha"] for r in cover}) == [0.0, 0.5, 1.0]
    assert sorted({round(r["theta_b"] * 6 / PI) for r in cover}) == [1, 2, 3]            # pi/6, pi/3, pi/2
    assert sorted({round(r["theta_w"], 6) for r in cover if r["theta_w"] is not None}) == [round(t, 6) for t in tws]
    assert min(r["exact"] for r in cover) < 1e-9 and max(r["exact"] for r in cover) > 4 - 1e-9
    checks.append(("simulated SDs within 7% of the formulas", 0.93 < min(ratios) and max(ratios) < 1.07, STRENGTH))
    #   a standard deviation from n repetitions has the relative uncertainty (2 n)^(-1/2) for normally distributed estimates
    sd_unc = 1 / np.sqrt(2 * REPS)
    out["sd_unc"] = fx(100 * sd_unc, 1)
    out["sd_check_dev_z"] = fx(max(abs(r - 1) for r in ratios) / sd_unc, 1)
    #   the largest of n independent standard normal deviations: P(max < z) = erf(z / sqrt 2)^n, median at erf = 0.5^(1/n)
    dev_z, n_sd = max(abs(r - 1) for r in ratios) / sd_unc, len(ratios)
    out["sd_max_median"] = fx(np.sqrt(2) * erfinv(0.5 ** (1 / n_sd)), 1)
    p_below = erf(dev_z / np.sqrt(2)) ** n_sd
    out["_sd_max_p_below"] = float(p_below)
    checks.append(("largest deviation of a simulated SD from the formula of the size expected for the largest of so many "
                   "normal deviations (probability of a smaller maximum between 2.5% and 97.5%)", 0.025 < p_below < 0.975,
                   STRENGTH))

    # ---------------- independence of the shots: autocorrelation within a circuit, correlation between circuits of a program
    index = json.load(open(os.path.join(dev_dir, "shots", "index.json")))
    auto, cross = [], []
    for j in jobs_rows:
        man = j["manifest"]
        for prog in man["programs"]:
            seqs = []
            for key in prog["keys"]:
                if key not in dv.used:
                    continue
                sp = nexus._spec_from(man["specs"][key])
                shots = np.load(os.path.join(dev_dir, "shots", index[key]["file"]))["shots"].astype(int)
                shots = shots.reshape(len(shots), -1)
                f = Es._f_values(sp)
                v = f[shots[:, 0]] if shots.shape[1] == 1 else f[shots[:, 0], shots[:, 1]]
                if np.std(v) > 1e-9:                      # constant sequences carry no information
                    seqs.append(v)
                    x = (v - v.mean()) / v.std()
                    auto.append(float(np.mean(x[:-1] * x[1:])))
            for i in range(len(seqs)):
                for k in range(i + 1, len(seqs)):
                    cross.append(float(np.corrcoef(seqs[i], seqs[k])[0, 1]))
    se = 1 / np.sqrt(SHOTS)                               # standard error of one coefficient for independent shots
    out["indep_auto"] = pm(float(np.mean(auto)), se / np.sqrt(len(auto)))
    out["indep_auto_n"] = len(auto)
    out["indep_cross"] = pm(float(np.mean(cross)), se / np.sqrt(len(cross)))
    out["indep_cross_n"] = len(cross)
    out["indep_se"] = fx(se, 3)
    out["_indep"] = [float(np.mean(auto)), float(se / np.sqrt(len(auto))), float(np.mean(cross)), float(se / np.sqrt(len(cross)))]
    checks.append(("mean autocorrelation (plus 1/N) and mean correlation between circuits within three standard errors of zero",
                   abs(np.mean(auto) + 1 / SHOTS) < 3 * se / np.sqrt(len(auto)) and abs(np.mean(cross)) < 3 * se / np.sqrt(len(cross)),
                   EXECUTION))

    # ---------------- state verification and job tables (appendix)
    st_lines = []
    label = {0.0: r"$\rho_{0}=\frac{1}{2}\openone$", 0.5: r"$\rho_{0.5}$", 1.0: r"$\rho_{1}=\ketbra{+}{+}$"}
    recs = dv.states
    worst, worst_z, n_val = 0.0, 0.0, 0
    st_alphas = sorted({r["alpha"] for r in recs})
    assert st_alphas == [0.0, 0.5, 1.0]
    for alpha in st_alphas:
        cells = [label[alpha]]
        for basis in ("x", "y", "z"):
            r = [r for r in recs if close(r["alpha"], alpha) and r["quantity"] == basis]
            assert len(r) == 1
            r = r[0]
            cells.append(f"${fx(r['estimate'], 3, sign=True)}\\pm{fx(r['se'])}$")
            worst = max(worst, abs(r["estimate"] - r["exact"]))
            n_val += 1
            if r["se"] > 1e-9:
                worst_z = max(worst_z, abs(r["estimate"] - r["exact"]) / r["se"])
            else:
                assert abs(r["estimate"] - r["exact"]) < 1e-9
        st_lines.append(" & ".join(cells) + r" \\")
    out["states_max_dev"] = fx(worst, 3)
    out["states_max_z"] = up(worst_z)
    out["states_n_word"] = WORD[n_val]
    out["states_list"] = _join([f"$\\rho_{{{a:g}}}$" for a in st_alphas])
    checks.append(("Pauli expectation values of the prepared states within 2.5 standard errors of the targets",
                   worst_z < 2.5, EXECUTION))
    out["TABLE_STATES"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:states}",
        rf"Expectation values of the Pauli observables in the prepared input states $\rho_{{\alpha}}$ on \texttt{{reimei}}, measured with $N={SHOTS}$ shots per observable.",
        r"The target values are $\expt{X}=\alpha$ and $\expt{Y}=\expt{Z}=0$.}",
        r"\begin{tabular}{lccc}", r"\toprule", r"State & $\expt{X}$ & $\expt{Y}$ & $\expt{Z}$ \\", r"\midrule",
        *st_lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    desc = {"hw-core": r"$\theta_{B}=\pi/2$, $\alpha=0$", "hw-tilted": r"$\theta_{B}=\pi/3$, $\alpha=0$",
            "hw-weak": r"Weak coupling, $\alpha=0$", "hw-states": r"Verification of the input states $\rho_{0}$ and $\rho_{1}$",
            "hw-pure": r"$\theta_{B}=\pi/2$, $\alpha=1$, optimal correction",
            "hw-pure-anti": r"$\theta_{B}=\pi/2$, $\alpha=1$, anti-optimal correction",
            "hw-half": r"$\theta_{B}=\pi/2$, $\alpha=0.5$", "hw-states-half": r"Verification of the input state $\rho_{0.5}$",
            "hw-arcs": r"$\theta_{B}=\pi/3$, $\alpha=0$, further settings"}
    job_lines = []
    for j in jobs_rows:
        done = dt.datetime.fromisoformat(j["completed"]).astimezone(dt.timezone.utc)
        job_lines.append(f"{desc[j['set']]} & ${j['used']}$ & ${j['programs']}$ & {day(done)} \\\\")
    out["TABLE_JOBS"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:jobs}",
        r"Jobs on \texttt{reimei} that provide the data of the figures and of the other tables, with the numbers of the circuits used and of the programs.",
        r"A circuit shared by several data sets was executed once, in the first job that contains it.",
        rf"Every program was executed with $N={SHOTS}$ shots, and the last column gives the day of completion in {done.year} (UTC).}}",
        r"\begin{tabular}{lccc}", r"\toprule", r"Data set & Circuits & Programs & Completed \\", r"\midrule",
        *job_lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    out["_checks"] = [dict(statement=t, ok=bool(ok), part=w) for t, ok, w in checks]
    return out, checks


def main() -> None:
    out, checks = compute()
    for text, ok, where in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {text}  [{where}]")
    path = os.path.join(ROOT, "results", "paper_numbers.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {provenance.relative(path)} with {len(out)} entries")
    for k in sorted(out):
        if not k.startswith(("TABLE", "TEXT", "_")):
            print(f"  {k:22s} {out[k]}")
    failed = [c for c in checks if not c[1]]
    if failed:
        print(f"{len(failed)} statement(s) of the paper are not supported by the data")
        sys.exit(1)


if __name__ == "__main__":
    main()
