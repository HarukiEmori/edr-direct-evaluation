#!/usr/bin/env python
"""Numbers and tables of the paper, computed from the stored results.

    python scripts/paper_numbers.py            # prints the numbers and writes results/paper_numbers.json

Sources: ``results/sim`` and ``results/sim-stat`` (shot-based simulation) and ``results/reimei`` (trapped-ion
quantum computer).  The values are formatted as they are printed in the paper; the entries ``TABLE_*`` are the
LaTeX sources of the tables, and the entries that begin with an underscore are unrounded values.

Statements of the paper that depend on the data are encoded as checks.  Every check prints PASS or FAIL with
the part of the paper that makes the statement, and the script exits with status 1 if a check fails.

Statistics.  Different data points can use the same circuit (the circuits of the error depend neither on B nor
on the correction, and the eigenstate circuits of the TSM do not depend on the input state).  Data points with
identical circuits are counted once, and the standard error of every aggregate is obtained by writing the
aggregate as a linear combination of the sample means of the distinct circuits (``Data.linear``).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy import stats

from edur import design as D, estimators as Es, nexus, provenance, run as R

ROOT = provenance.ROOT
PI = np.pi
FOLDER = "reimei"
SETS = ("hw-core", "hw-tilted", "hw-weak", "hw-states", "hw-pure")      # data sets reported in the paper
DATA_SETS = ("hw-core", "hw-tilted", "hw-weak", "hw-pure")              # those that evaluate error and disturbance
METHODS = ("tsm", "wmm", "pdm")
NAME = {"tsm": "TSM", "wmm": "WMM", "pdm": "PDM"}
SHOTS = 500
REPS = 2000
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

# parts of the paper that state the checked properties
AGREEMENT = "Agreement with the exact values"
CIRCLE = "Tightened relation in the standard configuration"
HIERARCHY = "Hierarchy of the relations"
COMMUTATOR = "Dependence on the commutator"
STRENGTH = "Coupling strength"
COMPARISON = "Comparison of the three methods"
EXECUTION = "Execution on the quantum computer (appendix)"


def load(folder: str, name: str):
    return R.load(os.path.join(ROOT, "results", folder, f"{name}.json"))


def close(a, b, tol=1e-6):
    return a is not None and abs(a - b) < tol


def up(x: float) -> str:
    """Upper bound with one decimal: a statement 'within x standard errors' must hold for the printed x."""
    return f"{np.ceil(round(x, 6) * 10) / 10:.1f}"


def pm(value: float, err: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}\\pm{err:.{digits}f}"


def half(text: str) -> str:
    """Half of a printed number with three decimals, rounded half up in decimal arithmetic."""
    return str((Decimal(text) / 2).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def sci(v: float) -> str:
    m, e = f"{v:.1e}".split("e")
    return f"{float(m):g}\\times10^{{{int(e)}}}"


def day(d) -> str:
    return f"{d.strftime('%B')} {d.day}"


def date_span(times: list) -> str:
    """'November 19, 2026' or 'November 30--December 1, 2026' (UTC dates of the first and last job), for the bibliography."""
    days = sorted({t.astimezone(dt.timezone.utc).date() for t in times})
    a, b = days[0], days[-1]
    if a == b:
        return f"{day(a)}, {a.year}"
    if a.year != b.year:
        return f"{day(a)}, {a.year}--{day(b)}, {b.year}"
    if a.month == b.month:
        return f"{day(a)}--{b.day}, {b.year}"
    return f"{day(a)}--{day(b)}, {b.year}"


def date_range(times: list) -> str:
    """'on November 19, 2026' or 'from November 19 to November 21, 2026' (UTC dates of the first and last job)."""
    days = sorted({t.astimezone(dt.timezone.utc).date() for t in times})
    a, b = days[0], days[-1]
    if a == b:
        return f"on {day(a)}, {a.year}"
    if a.year == b.year:
        return f"from {day(a)} to {day(b)}, {b.year}"
    return f"from {day(a)}, {a.year} to {day(b)}, {b.year}"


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
        self.states = [dict(r, point=self._point(r)) for r in self.sets["hw-states"]["points"] if r["axis"] == "x"]
        self.used = set()                                  # circuits whose data enter the paper
        for e in self.evals(DATA_SETS, distinct=False) + self.states:
            self.used.update(s.key for s in e["point"].specs)
        assert self.used <= set(self.counts)

    @staticmethod
    def _point(r: dict):
        return D.Point(method=r["method"], quantity=r["quantity"], alpha=r["alpha"], axis=r["axis"], theta_a=r["theta_a"],
                       theta_b=r["theta_b"], correction=r["correction"], phi=r["phi"], theta_w=r["theta_w"])

    def evals(self, sets=DATA_SETS, distinct: bool = True) -> list:
        """Evaluations of the data sets; with ``distinct`` those with identical circuits appear once."""
        seen, out = set(), []
        for name in sets:
            for r in self.sets[name]["points"]:
                p = self._point(r)
                ident = (p.method, tuple(s.key for s in p.specs), round(p.mean_o, 9))
                if distinct and ident in seen:
                    continue
                seen.add(ident)
                var0 = float(sum(r["var_terms"])) / SHOTS            # exact variance for the ideal circuits
                out.append(dict(point=p, ident=ident, estimate=r["estimate"], se=r["se"], exact=r["exact"], var0=var0,
                                **{k: r[k] for k in ("method", "quantity", "alpha", "theta_a", "theta_b", "correction",
                                                     "theta_w")}))
        return out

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
                    n = np.asarray(self.counts[s.key], dtype=float)
                    tot = n.sum()
                    mean = np.sum(f * n) / tot
                    stat[s.key] = (mean, (np.sum(f ** 2 * n) / tot - mean ** 2) / max(tot - 1, 1))
        value = const + sum(c * stat[k][0] for k, c in coef.items())
        var = sum(c ** 2 * stat[k][1] for k, c in coef.items())
        return float(value), float(np.sqrt(max(var, 0.0)))


def tilde2(q: float, se: float) -> tuple:
    """q (1 - q / 4) for a squared error or disturbance q, estimated without bias, and its standard error."""
    return q - (q ** 2 - se ** 2) / 4, abs(1 - q / 2) * se


def compute() -> tuple:
    """(numbers, checks): the dictionary of the numbers and the list of (statement, holds, part of the paper)."""
    out, checks = {}, []
    out.update(shots=SHOTS, segments=12, reps=REPS)
    dv = Data()

    # ---------------- jobs: circuits, programs, dates
    jobs = {}
    for name in SETS:
        for j in dv.sets[name]["meta"]["jobs"]:
            jobs[j["id"]] = dict(j, set=j["name"].split("-" + FOLDER)[0])
    assert {j["set"] for j in jobs.values()} == set(SETS), sorted(j["set"] for j in jobs.values())
    times = [dt.datetime.fromisoformat(j[k]) for j in jobs.values() for k in ("running", "completed")]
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
    specs = []
    for j in jobs_rows:
        snap = json.load(open(os.path.join(dev_dir, f"backend-{j['name']}.json")))
        assert snap["device_name"] == FOLDER and snap["supports_reset"] and snap["supports_midcircuit_measurement"]
        assert snap["connectivity"] == "FullyConnected"
        specs.append(dict(snap["misc"]["noise_specs"], n_qubits=snap["n_qubits"]))
    assert all(s == specs[0] for s in specs)                          # the same characteristics for all jobs
    spec = specs[0]
    out["n_qubits"] = spec["n_qubits"]
    cal = dt.date.fromisoformat(spec["date"])
    out.update(dev_date=f"{day(cal)}, {cal.year}", dev_p1=sci(spec["1q_gate_error"]["p1"]), dev_p2=sci(spec["2q_gate_error"]["p2"]),
               dev_spam0=sci(spec["spam_error"]["p_meas_0"]), dev_spam1=sci(spec["spam_error"]["p_meas_1"]),
               dev_crosstalk=sci(spec["crosstalk_error"]["p_crosstalk_meas"]), dev_memory=sci(spec["memory_error"]["memory_error"]))

    # ---------------- agreement with the exact values at theta_W = pi/4 (the TSM uses no weak probe), per method
    #   regular data points   exact variance > 0: mean deviation and reduced chi^2
    #   extreme settings      q = 0 or 4: mean shift of the estimate toward the value 2
    cons_rows = []
    ev = [e for e in dv.evals() if e["theta_w"] is None or close(e["theta_w"], PI / 4)]
    out["n_points"] = len(dv.evals())
    out["n_evals"] = len(dv.evals(distinct=False))
    bz, sh = {}, {}
    for m in METHODS:
        v = [e for e in ev if e["method"] == m]
        reg = [e for e in v if e["var0"] > 1e-12]
        mean, mean_se = dv.linear(reg, [1.0 / len(reg)] * len(reg))
        z = np.array([(e["estimate"] - e["exact"]) / e["se"] for e in reg])
        chi2 = float(np.mean(z ** 2))
        ext = [e for e in v if close(e["exact"], 0.0) or close(e["exact"], 4.0)]
        sign = [(1.0 if close(e["exact"], 0.0) else -1.0) / len(ext) for e in ext]
        shift, shift_se = dv.linear(ext, sign)
        cons_rows.append((m, len(reg), mean, mean_se, chi2, len(ext), shift, shift_se))
        out[f"bias_{m}"] = pm(mean, mean_se)
        out[f"chi2_{m}"] = f"{chi2:.2f}"
        out[f"chi2_p_{m}"] = f"{stats.chi2.sf(chi2 * len(reg), len(reg)):.2f}"
        out[f"shift_{m}"] = pm(shift, shift_se)
        out[f"shiftv_{m}"] = f"{shift:.3f}"
        if m != "tsm":                                     # the reduction delta is defined for the estimators with a probe
            out[f"delta_{m}"] = half(f"{shift:.3f}")
        out[f"n_reg_{m}"] = len(reg)
        out["n_ext"] = len(ext)
        bz[m] = dict(mean=mean, se=mean_se, chi2=chi2, n=len(reg), zmax=float(np.abs(z).max()), above2=int(np.sum(np.abs(z) > 2)),
                     p_upper=float(stats.chi2.sf(chi2 * len(reg), len(reg))), p_lower=float(stats.chi2.cdf(chi2 * len(reg), len(reg))))
        sh[m] = (shift, shift_se)
    out["_consistency"] = bz
    #   standard errors of the data (sample variances) against the variances of the ideal circuits, Eq. (var_main)
    se_ratio = [e["se"] / np.sqrt(e["var0"]) for e in ev if e["var0"] > 1e-12]
    assert len(se_ratio) == sum(bz[m]["n"] for m in METHODS)
    out.update(se_ratio_min=f"{min(se_ratio):.2f}", se_ratio_max=f"{max(se_ratio):.2f}")
    checks.append(("standard errors of the data within 10% of the formulas (theta_W = pi/4)",
                   0.9 < min(se_ratio) and max(se_ratio) < 1.1, COMPARISON))
    out["bias_max_z"] = up(max(abs(bz[m]["mean"]) / bz[m]["se"] for m in METHODS))
    out["chi2_min"] = f"{min(bz[m]['chi2'] for m in METHODS):.2f}"
    out["chi2_max"] = f"{max(bz[m]['chi2'] for m in METHODS):.2f}"
    out["point_max_z"] = up(max(bz[m]["zmax"] for m in METHODS))
    out["n_above2"] = sum(bz[m]["above2"] for m in METHODS)
    out["n_reg"] = sum(bz[m]["n"] for m in METHODS)
    out["n_above2_expected"] = f"{2 * stats.norm.sf(2) * out['n_reg']:.1f}"
    out["n_above2_p"] = f"{stats.binom.sf(out['n_above2'] - 1, out['n_reg'], 2 * stats.norm.sf(2)):.2f}"
    checks.append(("mean deviation within two standard errors of zero for all methods (theta_W = pi/4)",
                   all(abs(bz[m]["mean"]) < 2 * bz[m]["se"] for m in METHODS), AGREEMENT))
    checks.append(("reduced chi^2 of every method inside the central 98% of its chi^2 distribution",
                   all(min(bz[m]["p_upper"], bz[m]["p_lower"]) > 0.01 for m in METHODS), AGREEMENT))
    checks.append(("shift toward 2 positive by more than three standard errors for the WMM and the PDM",
                   all(sh[m][0] > 3 * sh[m][1] for m in ("wmm", "pdm")), AGREEMENT))
    checks.append(("shift of the TSM compatible with zero (two standard errors)", abs(sh["tsm"][0]) < 2 * sh["tsm"][1], AGREEMENT))
    #   an error that flips an outcome with probability p reduces an expectation value by the factor 1 - 2p; a circuit
    #   has at most four two-qubit gates and two readouts
    budget = 2 * (4 * spec["2q_gate_error"]["p2"] + 2 * spec["spam_error"]["p_meas_1"])
    out["_delta_budget"] = budget
    checks.append(("delta of the WMM and the PDM between a tenth of and the full error budget of a circuit",
                   all(0.1 * budget < sh[m][0] / 2 < budget for m in ("wmm", "pdm")), AGREEMENT))
    for m in ("wmm", "pdm"):                               # Delta of a pair on the circle after the reduction
        d = sh[m][0] / 2
        out[f"_Delta_pred_{m}"] = 2 * d - d ** 2
        out[f"Delta_pred_{m}"] = f"{2 * d - d ** 2:.2f}"

    # ---------------- Delta of the dichotomic relation on the circle, unbiased, unweighted mean over the settings
    #   Delta = 1 - [(eps^2 - 2)^2 + (eta^2 - 2)^2] / 4;  (x_hat - 2)^2 - se^2 is unbiased for (x - 2)^2
    for tag, name, n_set in (("mixed", "hw-core", 10), ("pure", "hw-pure", 5)):
        pts = dv.evals((name,), distinct=False)
        for m in METHODS:
            v = [e for e in pts if e["method"] == m and e["correction"] in ("opt", "anti")]
            settings = sorted({(round(e["theta_a"], 9), e["correction"]) for e in v})
            assert len(settings) == n_set and len(v) == 2 * n_set
            n = len(settings)
            delta = 1.0 - sum((e["estimate"] - 2) ** 2 - e["se"] ** 2 for e in v) / (4 * n)
            uniq, mult = {}, {}
            for e in v:
                uniq[e["ident"]] = e
                mult[e["ident"]] = mult.get(e["ident"], 0) + 1
            es = list(uniq.values())
            first = dv.linear(es, [-(e["estimate"] - 2) / 2 * mult[e["ident"]] / n for e in es], deviation=False)[1]
            second = sum((mult[e["ident"]] / n) ** 2 * 2 * e["se"] ** 4 / 16 for e in es)
            err = float(np.sqrt(first ** 2 + second))
            out[f"Delta_{tag}_{m}"] = pm(delta, err)
            out[f"_Delta_{tag}_{m}"] = [delta, err]
        out[f"Delta_max_z_{tag}"] = up(max(abs(out[f"_Delta_{tag}_{m}"][0]) / out[f"_Delta_{tag}_{m}"][1] for m in METHODS))
        checks.append((f"Delta ({tag} state) within two standard errors of zero for all methods",
                       all(abs(out[f"_Delta_{tag}_{m}"][0]) < 2 * out[f"_Delta_{tag}_{m}"][1] for m in METHODS), CIRCLE))

    out["Delta_max_z"] = up(max(float(out[f"Delta_max_z_{tag}"]) for tag in ("mixed", "pure")))
    checks.append(("Delta of the WMM and the PDM within two standard errors of the value expected from delta",
                   all(abs(out[f"_Delta_{tag}_{m}"][0] - out[f"_Delta_pred_{m}"]) < 2 * out[f"_Delta_{tag}_{m}"][1]
                       for tag in ("mixed", "pure") for m in ("wmm", "pdm")), AGREEMENT))

    # ---------------- markers of a vanishing quantity in the plane of the error and the disturbance
    zero_tsm = [e for e in dv.evals(("hw-core", "hw-pure")) if e["method"] == "tsm" and close(e["exact"], 0.0)]
    assert len(zero_tsm) == 4                                         # error at theta_A = 0, disturbance at pi/2
    checks.append(("estimates of a vanishing quantity by the TSM within two standard errors of zero",
                   all(abs(e["estimate"]) < 2 * e["se"] for e in zero_tsm), HIERARCHY))

    # ---------------- Heisenberg and Ozawa at alpha = 1, theta_A = pi/4
    for m in METHODS:
        v = {e["quantity"]: e for e in dv.evals(("hw-pure",)) if e["method"] == m and close(e["theta_a"], PI / 4)
             and e["correction"] == "opt"}
        u, w, su, sw = v["err"]["estimate"], v["dist"]["estimate"], v["err"]["se"], v["dist"]["se"]
        prod = np.sqrt(u * w)
        prod_se = 0.5 * np.hypot(np.sqrt(w / u) * su, np.sqrt(u / w) * sw)
        oz = prod + np.sqrt(u) + np.sqrt(w)
        oz_se = np.hypot((np.sqrt(w / u) + 1 / np.sqrt(u)) / 2 * su, (np.sqrt(u / w) + 1 / np.sqrt(w)) / 2 * sw)
        out[f"prod_{m}"] = pm(prod, prod_se)
        out[f"ozawa_{m}"] = pm(oz, oz_se)
        checks.append((f"{NAME[m]}: product of error and disturbance below 1 by more than seven standard errors",
                       prod + 7 * prod_se < 1, HIERARCHY))
        checks.append((f"{NAME[m]}: left-hand side of Ozawa's relation above 1 by more than three standard errors",
                       oz - 3 * oz_se > 1, HIERARCHY))

    # ---------------- tightened relation for theta_B = pi/3 at theta_A = pi/6 (maximally mixed state)
    #   left-hand side: te^2 + tn^2 + 2 te tn cos(theta_B), with te^2 = eps^2 (1 - eps^2 / 4); bound: sin^2(theta_B)
    tb = PI / 3
    for m in METHODS:
        v = {e["quantity"]: e for e in dv.evals(("hw-tilted",)) if e["method"] == m and close(e["theta_a"], PI / 6)}
        a, sa = tilde2(v["err"]["estimate"], v["err"]["se"])
        b, sb = tilde2(v["dist"]["estimate"], v["dist"]["se"])
        lhs = a + b + 2 * np.sqrt(a * b) * np.cos(tb)
        lhs_se = np.hypot((1 + np.sqrt(b / a) * np.cos(tb)) * sa, (1 + np.sqrt(a / b) * np.cos(tb)) * sb)
        out[f"tilted_lhs_{m}"] = pm(lhs, lhs_se, 2)
        out[f"_tilted_lhs_{m}"] = [float(lhs), float(lhs_se)]
        checks.append((f"{NAME[m]}: left-hand side of the tightened relation at theta_B = pi/3 within 2.5 standard errors of 3/4",
                       abs(lhs - np.sin(tb) ** 2) < 2.5 * lhs_se, COMMUTATOR))
    out["tilted_bound"] = f"{np.sin(tb) ** 2:.2f}"

    # ---------------- coupling strength (simulation)
    sim = load("sim", "strength")
    assert sim["meta"]["reps"] == REPS and sim["meta"]["shots"] == SHOTS
    rows = {}
    for r in sim["points"]:
        if close(r["theta_a"], PI / 4) and r["quantity"] == "err" and r["method"] in ("wmm", "pdm"):
            rows.setdefault(round(r["theta_w"], 6), {})[r["method"]] = r
    tws = sorted(rows)
    x0 = 2 - np.sqrt(2)
    lines = []
    for tw in tws:
        s2 = np.sin(2 * tw)
        cells = [("\\pi/4" if close(tw, PI / 4) else f"{tw:g}"), f"{s2:.3f}"]
        for m in ("wmm", "pdm"):
            r = rows[tw][m]
            th = np.sqrt(sum(r["var_terms"]) / SHOTS)
            cells += [f"{r['rep_mean']:.3f}", f"{r['rep_sd']:.3f}", f"{th:.3f}"]
            checks.append((f"simulation {NAME[m]} theta_W={tw:g}: mean within 4 standard errors of the exact value",
                           abs(r["rep_mean"] - x0) < 4 * r["rep_sd"] / np.sqrt(REPS), STRENGTH))
            checks.append((f"simulation {NAME[m]} theta_W={tw:g}: SD within 6% of the formula",
                           abs(r["rep_sd"] / th - 1) < 0.06, STRENGTH))
        lines.append(" & ".join(f"${c}$" for c in cells) + r" \\")
    sd = {m: {tw: np.sqrt(sum(rows[tw][m]["var_terms"])) for tw in tws} for m in ("wmm", "pdm")}
    for m in ("wmm", "pdm"):
        ratio = sd[m][tws[0]] / sd[m][tws[-1]]
        out[f"sd_ratio_{m}"] = f"{ratio:.1f}"
        out[f"shot_ratio_{m}"] = f"{ratio ** 2:.0f}"
    assert close(tws[0], 0.1) and close(tws[-1], PI / 4)
    out["TABLE_STRENGTH"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:strength}",
        r"Dependence on the coupling strength $\theta_{W}$ in the simulation for $\alpha=0$, $\theta_{A}=\pi/4$, $\theta_{B}=\pi/2$, and the optimal correction, where $\varepsilon_{\text{O}}^{2}=\eta_{\text{O}}^{2}=2-\sqrt{2}\approx0.586$.",
        rf"The table gives the mean and the standard deviation (SD) of the estimates of $\varepsilon_{{\text{{O}}}}^{{2}}$ over ${REPS}$ repetitions with $N={SHOTS}$ shots, and the SD predicted by Eq.~\eqref{{eq:var_main}}.}}",
        r"\begin{tabular}{cccccccc}", r"\toprule",
        r" & & \multicolumn{3}{c}{WMM} & \multicolumn{3}{c}{PDM} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"$\theta_{W}$ & $\sin(2\theta_{W})$ & Mean & SD & Predicted SD & Mean & SD & Predicted SD \\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- weak coupling on the quantum computer (hw-weak)
    pts = dv.sets["hw-weak"]["points"]
    exact_tex = {0.0: "(0,\\,2)", PI / 4: "(0.586,\\,0.586)", PI / 2: "(2,\\,0)"}
    ta_tex = {0.0: "0", PI / 4: "\\pi/4", PI / 2: "\\pi/2"}
    weak_lines = []
    z = {m: [] for m in ("wmm", "pdm")}
    zero = {m: [] for m in ("wmm", "pdm")}
    for tw, ta in ((0.15, PI / 4), (0.3, 0.0), (0.3, PI / 4), (0.3, PI / 2)):
        cells = [f"${tw:g}$", f"${ta_tex[ta]}$", f"${exact_tex[ta]}$"]
        for m in ("wmm", "pdm"):
            for qn in ("err", "dist"):
                r = [r for r in pts if r["method"] == m and r["quantity"] == qn and close(r["theta_a"], ta)
                     and close(r["theta_w"], tw)]
                assert len(r) == 1
                r = r[0]
                cells.append(f"${pm(r['estimate'], r['se'], 2)}$")
                if sum(r["var_terms"]) > 1e-12:
                    z[m].append((r["estimate"] - r["exact"]) / r["se"])
                if r["exact"] < 1e-9 and close(tw, 0.3):
                    zero[m].append(r)
        weak_lines.append(" & ".join(cells) + r" \\")
    for m in ("wmm", "pdm"):
        zz = np.array(z[m])
        out[f"weakz_{m}"] = pm(float(zz.mean()), 1 / np.sqrt(len(zz)), 2)
        out[f"_weakz_{m}"] = [float(zz.mean()), float(1 / np.sqrt(len(zz))), int(len(zz))]
        out[f"weak_n_{m}_word"] = WORD[len(zz)]
        assert len(zero[m]) == 2                           # one circuit each, independent
        mean = float(np.mean([r["estimate"] for r in zero[m]]))
        err = float(np.sqrt(sum(r["se"] ** 2 for r in zero[m])) / 2)
        out[f"weak_zero_{m}"] = pm(mean, err)
        out[f"_weak_zero_{m}"] = [mean, err]
    allz = np.abs(np.array(z["wmm"] + z["pdm"]))
    out["weak_max_z"] = up(allz.max())
    out["weak_n_points"] = len(pts)
    out["weak_n_reg"] = len(allz)
    s2w = np.sin(0.6)
    out["weak_zero_shift_pred"] = f"{2 * float(out['delta_pdm']) / s2w ** 2:.3f}"       # Eq. (bias_pdm) at q = 0, theta_W = 0.3
    checks.append(("estimates at weak coupling within 2.5 standard errors of the exact values", allz.max() < 2.5, STRENGTH))
    checks.append(("mean standardized deviations at weak coupling within two standard errors of zero",
                   all(abs(out[f"_weakz_{m}"][0]) < 2 * out[f"_weakz_{m}"][1] for m in ("wmm", "pdm")), STRENGTH))
    checks.append(("PDM at q = 0 and theta_W = 0.3 within two standard errors of the shift predicted from delta",
                   abs(out["_weak_zero_pdm"][0] - float(out["weak_zero_shift_pred"])) < 2 * out["_weak_zero_pdm"][1],
                   AGREEMENT))
    checks.append(("standard error of the PDM at q = 0 and theta_W = 0.3 below one third of that of the WMM",
                   out["_weak_zero_pdm"][1] < out["_weak_zero_wmm"][1] / 3, STRENGTH))
    out["TABLE_WEAK"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:weak}",
        r"Evaluations at weak coupling on \texttt{reimei} for $\alpha=0$, $\theta_{B}=\pi/2$, and the optimal correction, with their standard errors.",
        r"The third column gives the exact values $(\varepsilon_{\text{O}}^{2},\eta_{\text{O}}^{2})$.",
        rf"Each circuit was executed with $N={SHOTS}$ shots.}}",
        r"\begin{tabular}{ccccccc}", r"\toprule",
        r" & & & \multicolumn{2}{c}{WMM} & \multicolumn{2}{c}{PDM} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"$\theta_{W}$ & $\theta_{A}$ & Exact & $\varepsilon_{\text{O}}^{2}$ & $\eta_{\text{O}}^{2}$ & $\varepsilon_{\text{O}}^{2}$ & $\eta_{\text{O}}^{2}$ \\", r"\midrule",
        *weak_lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- consistency table
    body = []
    for m, n, mean, mean_se, chi2, n_ext, shift, shift_se in cons_rows:
        body.append(f"{NAME[m]} & ${n}$ & ${pm(mean, mean_se)}$ & ${chi2:.2f}$ & ${n_ext}$ & ${pm(shift, shift_se)}$ \\\\")
    out["TABLE_CONSISTENCY"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:consistency}",
        r"Agreement of the evaluations on \texttt{reimei} with the exact values of Eq.~\eqref{eq:model_traj}, for the TSM and for the WMM and the PDM at $\theta_{W}=\pi/4$.",
        r"Data points that are evaluated from the same circuits are counted once.",
        r"The regular data points are those whose statistical variance does not vanish for the ideal circuits.",
        r"The mean deviation is the average of the estimate minus the exact value, and the reduced chi-squared is the mean squared deviation in units of the standard errors of the data points.",
        r"The last two columns refer to the settings with $q=0$ or $q=4$ and give the mean shift of the estimates toward the value $2$, which equals $2\delta$ according to Eqs.~\eqref{eq:bias_pdm}--\eqref{eq:bias_tsm} when the measured expectation values are reduced by the factor $1-\delta$.",
        f"For the TSM, whose variance does not vanish in these settings, these ${cons_rows[0][5]}$ data points are also counted among its ${cons_rows[0][1]}$ regular data points.}}",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Regular data points} & \multicolumn{2}{c}{Settings with $q\in\{0,4\}$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
        r"Method & Number & Mean deviation & \shortstack{Reduced\\chi-squared} & Number & Shift toward $2$ \\", r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # ---------------- variance check of the simulation
    ratios = []
    for folder, name in (("sim-stat", "circle"), ("sim-stat", "tilted"), ("sim", "strength"), ("sim", "circle-weak")):
        res = load(folder, name)
        assert res["meta"]["reps"] == REPS and res["meta"]["shots"] == SHOTS
        seen = set()                                       # evaluations with identical circuits share their samples
        for r in res["points"]:
            if r["method"] in METHODS:
                p = Data._point(r)
                ident = (p.method, tuple(s.key for s in p.specs), round(p.mean_o, 9))
                var = sum(r["var_terms"]) / SHOTS
                if var > 1e-9 and ident not in seen:
                    ratios.append(r["rep_sd"] / np.sqrt(var))
                seen.add(ident)
    out.update(sd_check_min=f"{min(ratios):.2f}", sd_check_max=f"{max(ratios):.2f}", sd_check_n=len(ratios))
    checks.append(("simulated SDs within 7% of the formulas", 0.93 < min(ratios) and max(ratios) < 1.07,
                   COMPARISON))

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
    out["_indep"] = [float(np.mean(auto)), float(se / np.sqrt(len(auto))), float(np.mean(cross)), float(se / np.sqrt(len(cross)))]
    checks.append(("mean autocorrelation and mean correlation between circuits below 0.01 in magnitude",
                   abs(np.mean(auto)) < 0.01 and abs(np.mean(cross)) < 0.01, EXECUTION))

    # ---------------- state verification and job tables (appendix)
    st_lines = []
    label = {0.0: r"$\rho_{0}=\frac{1}{2}\openone$", 1.0: r"$\rho_{1}=\ketbra{+}{+}$"}
    recs = dv.states
    worst, worst_z, n_val = 0.0, 0.0, 0
    for alpha, tex in label.items():
        cells = [tex]
        for basis in ("x", "y", "z"):
            r = [r for r in recs if close(r["alpha"], alpha) and r["quantity"] == basis]
            assert len(r) == 1
            r = r[0]
            cells.append(f"${r['estimate']:+.3f}\\pm{r['se']:.3f}$")
            worst = max(worst, abs(r["estimate"] - r["exact"]))
            n_val += 1
            if r["se"] > 1e-9:
                worst_z = max(worst_z, abs(r["estimate"] - r["exact"]) / r["se"])
            else:
                assert abs(r["estimate"] - r["exact"]) < 1e-9
        st_lines.append(" & ".join(cells) + r" \\")
    out["states_max_dev"] = f"{worst:.3f}"
    out["states_max_z"] = up(worst_z)
    out["states_n_word"] = WORD[n_val]
    checks.append(("Pauli expectation values of the prepared states within 2.5 standard errors of the targets",
                   worst_z < 2.5, EXECUTION))
    out["TABLE_STATES"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:states}",
        rf"Expectation values of the Pauli observables in the prepared input states $\rho_{{\alpha}}$ on \texttt{{reimei}}, measured with $N={SHOTS}$ shots per observable.",
        r"The target values are $\expt{X}=\alpha$ and $\expt{Y}=\expt{Z}=0$.}",
        r"\begin{tabular}{lccc}", r"\toprule", r"State & $\expt{X}$ & $\expt{Y}$ & $\expt{Z}$ \\", r"\midrule",
        *st_lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    desc = {"hw-core": r"Standard configuration, $\alpha=0$", "hw-tilted": r"$\theta_{B}=\pi/3$, $\alpha=0$",
            "hw-weak": r"Weak coupling, $\alpha=0$", "hw-states": r"Verification of the input states",
            "hw-pure": r"Standard configuration, $\alpha=1$"}
    job_lines = []
    for j in jobs_rows:
        done = dt.datetime.fromisoformat(j["completed"]).astimezone(dt.timezone.utc)
        job_lines.append(f"{desc[j['set']]} & ${j['used']}$ & ${j['programs']}$ & {day(done)} \\\\")
    out["TABLE_JOBS"] = "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\caption{\label{tab:jobs}",
        r"Jobs on \texttt{reimei} that provide the data of this work, with the numbers of the circuits used and of the programs.",
        r"A circuit shared by several data sets was executed once, in the first job that contains it.",
        rf"Every program was executed with $N={SHOTS}$ shots, and the date is the day of completion in {done.year} (UTC).}}",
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
        if not k.startswith(("TABLE", "_")):
            print(f"  {k:22s} {out[k]}")
    failed = [c for c in checks if not c[1]]
    if failed:
        print(f"{len(failed)} statement(s) of the paper are not supported by the data")
        sys.exit(1)


if __name__ == "__main__":
    main()
