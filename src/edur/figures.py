"""Figures of the two kinds used in the paper.

``squared``  plane of the squared error and squared disturbance with the circle
             (eps^2 - 2)^2 + (eta^2 - 2)^2 = 4 (cf. Fig. S2 of Demirel et al., PRL 117, 140402 (2016))
``plane``    plane of the error and disturbance over the whole range 0 <= eps, eta <= 2 of dichotomic observables,
             with the boundaries of the Heisenberg, Ozawa and Branciard relations (constant C_AB) and of Ozawa's
             relations for mixed states (constant D_AB); the region forbidden by the general relation for mixed
             states is shaded dark and the four regions forbidden in addition for dichotomic observables are
             shaded light (cf. Fig. 1 of Branciard, PNAS 110, 6742 (2013))

In every figure the rows are the mixtures (or the observables B) and the columns are the three methods.
Filled markers show the correction that minimizes the disturbance and open markers the one that maximizes it.

Colors are the Okabe-Ito palette, which stays distinguishable under the common forms of color-vision
deficiency; methods also differ in marker shape and relations in line style, so that no information is
carried by color alone.  Legends are placed outside the axes and name the authors of the relations.
"""
from __future__ import annotations

import logging

import numpy as np
import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font subsetting reports harmless timestamp notes
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import theory as T

__all__ = ["STYLE", "pair", "role", "fig_squared", "fig_plane", "METHOD_STYLE", "METHOD_LABEL", "REL_STYLE"]

OKABE_ITO = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
                 blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", gray="#7F7F7F")
METHOD_STYLE = {
    "tsm": dict(color=OKABE_ITO["blue"], marker="o"),
    "wmm": dict(color=OKABE_ITO["vermillion"], marker="^"),
    "wmmp": dict(color=OKABE_ITO["purple"], marker="v"),
    "pdm": dict(color=OKABE_ITO["green"], marker="s"),
}
METHOD_LABEL = {"tsm": "TSM", "wmm": "WMM", "wmmp": "WMM (Projections)", "pdm": "PDM"}
FORBIDDEN = "#E3E3E3"        # forbidden by the relation for dichotomic observables
FORBIDDEN_DARK = "#B9B9B9"   # forbidden already by the general relation
STYLE = {
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 10.5,
    "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "lines.linewidth": 1.6,
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
}
MS = 5.2          # marker size
EB = dict(elinewidth=0.9, capsize=1.8, capthick=0.9)
NONE_MARKER = "D"  # marker of the data without correction (smaller, light face)


def _shared_labels(fig, axes, xlabel: str, ylabel: str) -> float:
    """One axis label per figure: the panels of a figure share their quantities.

    Call after the layout is fixed.  The labels are placed outside the tick labels of the outer panels, whatever
    their width, and the function returns the lower edge of the label of the horizontal axis in figure coordinates,
    below which the legend is put.
    """
    size = plt.rcParams["axes.labelsize"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    shown = [ax for ax in axes.ravel() if ax.get_visible()]
    corners = [inverse.transform((box.x0, box.y0)) for box in (ax.get_tightbbox(renderer) for ax in shown)]
    left, bottom = min(c[0] for c in corners), min(c[1] for c in corners)
    frames = [ax.get_position() for ax in shown]
    xmid = 0.5 * (min(f.x0 for f in frames) + max(f.x1 for f in frames))
    ymid = 0.5 * (min(f.y0 for f in frames) + max(f.y1 for f in frames))
    fig.text(left - 0.012, ymid, ylabel, rotation=90, ha="right", va="center", fontsize=size)
    label = fig.text(xmid, bottom - 0.012, xlabel, ha="center", va="top", fontsize=size)
    fig.canvas.draw()
    return float(inverse.transform((0, label.get_window_extent(renderer).y0))[1])


def _save(fig, path: str) -> None:
    kw = dict(metadata={"CreationDate": None, "ModDate": None}) if path.endswith(".pdf") else dict(dpi=170)
    fig.savefig(path, **kw)


def role(theta_a: float, theta_b: float, correction):
    """"opt" if the correction minimizes the disturbance at these angles and "anti" if it maximizes it.

    The corrections of the data sets are gamma = theta_A - theta_B ("opt") and gamma = theta_A - theta_B + pi
    ("anti"), which give eta^2 = 2 -+ 2 cos(theta_B - theta_A): the names describe their roles for
    cos(theta_B - theta_A) >= 0, and the roles are exchanged otherwise.  At cos(theta_B - theta_A) = 0 both give
    eta^2 = 2 and the names are kept (the tolerance covers angles that are stored with nine digits).
    """
    if correction not in ("opt", "anti") or np.cos(theta_b - theta_a) >= -1e-6:
        return correction
    return "anti" if correction == "opt" else "opt"


def pair(records: list) -> list:
    """Join the error and the disturbance records that belong to the same method and setting."""
    table = {}
    for r in records:
        key = (r["method"], r["alpha"], r["axis"], round(r["theta_a"], 9), round(r["theta_b"], 9),
               r["correction"] if isinstance(r["correction"], str) else round(r["correction"], 9),
               round(r["phi"], 9), None if r["theta_w"] is None else round(r["theta_w"], 9))
        table.setdefault(key, {})[r["quantity"]] = r
    out = []
    for key, d in table.items():
        if "err" in d and "dist" in d:
            e, h = d["err"], d["dist"]
            out.append(dict(method=key[0], alpha=key[1], axis=key[2], theta_a=key[3], theta_b=key[4], correction=key[5],
                            phi=key[6], theta_w=key[7], eps2=e["estimate"], eps2_se=e["se"], eps2_exact=e["exact"],
                            eta2=h["estimate"], eta2_se=h["se"], eta2_exact=h["exact"],
                            role=role(key[3], key[4], key[5])))
    return out


def _root(val, se):
    """Value and asymmetric error bar of sqrt(val) for an estimate val +- se of a nonnegative quantity."""
    v = np.sqrt(np.clip(val, 0, None))
    lo = v - np.sqrt(np.clip(val - se, 0, None))
    hi = np.sqrt(np.clip(val + se, 0, None)) - v
    return v, np.vstack([lo, hi])


def _tint(color: str, weight: float = 0.35) -> tuple:
    """The color mixed with white (weight = share of the color)."""
    import matplotlib.colors as mc

    r, g, b = mc.to_rgb(color)
    return (1 - weight * (1 - r), 1 - weight * (1 - g), 1 - weight * (1 - b))


def _face(correction, color):
    return {"opt": color, "anti": "white", "none": _tint(color)}.get(correction, color)


def _plot_pairs(ax, pts, squared: bool, color=None, marker=None, zorder=5, ms=MS, face=None, clip: bool = True,
                light_bars: bool = False):
    """Markers with error bars.  ``face`` (0 to 1) overrides the face of the markers: 1 full, 0 open.

    With ``light_bars`` the error bars are thin and drawn in the color mixed with white, behind all markers, so
    that the markers of neighboring data remain legible where their error bars cross.
    """
    for corr in ("none", "anti", "opt"):
        sel = [p for p in pts if p.get("role", p["correction"]) == corr]
        if not sel:
            continue
        st = METHOD_STYLE[sel[0]["method"]]
        col, mk = color or st["color"], marker or st["marker"]
        x = np.array([p["eps2"] for p in sel])
        y = np.array([p["eta2"] for p in sel])
        xe = np.array([p["eps2_se"] for p in sel])
        ye = np.array([p["eta2_se"] for p in sel])
        if squared:
            xerr, yerr = xe, ye
        else:
            x, xerr = _root(x, xe)
            y, yerr = _root(y, ye)
        mfc = _face(corr, col) if face is None else _tint(col, face)
        kw = dict(fmt=mk if corr != "none" else NONE_MARKER, ms=ms if corr != "none" else ms * 0.72, color=col,
                  mfc=mfc, mec=col, mew=1.0 if corr != "none" else 0.8, linestyle="none")
        z = zorder + (1 if corr == "opt" else 0)
        if light_bars:
            bars = [ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=_tint(col, 0.5), zorder=4.5,
                                elinewidth=0.7, capsize=1.4, capthick=0.7),
                    ax.errorbar(x, y, zorder=z, **kw)]
        else:
            bars = [ax.errorbar(x, y, xerr=xerr, yerr=yerr, ecolor=col, zorder=z, **kw, **EB)]
        if not clip:                                   # markers on the axes are drawn in full
            for container in bars:
                for artist in container.get_children():
                    artist.set_clip_on(False)


def _legend_markers(methods, corrections, color=None) -> list:
    out = []
    names = {"opt": "Optimal Correction", "anti": "Anti-Optimal Correction", "none": "No Correction"}
    for m in methods:
        st = METHOD_STYLE[m]
        col = color or st["color"]
        for c in corrections:
            out.append(Line2D([], [], linestyle="none", marker=st["marker"] if c != "none" else NONE_MARKER,
                              ms=MS + 0.6 if c != "none" else MS * 0.8, color=col, mfc=_face(c, col), mec=col, mew=1.0,
                              label=f"{METHOD_LABEL[m]}, {names[c]}"))
    return out


# ----------------------------------------------------------------------------- squared plane (circle)
def fig_squared(panels: list, ncols: int, path: str, corrections=("opt", "anti"), width: float = 7.0,
                suptitle: str | None = None, lim=(-0.35, 4.35)):
    """panels: list of dicts(title=..., pairs=[...]) laid out row by row with ``ncols`` columns."""
    with plt.rc_context(STYLE):
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, width / ncols * nrows * 1.08), squeeze=False,
                                 sharex=True, sharey=True)
        t = np.linspace(0, 2 * np.pi, 400)
        for ax, panel in zip(axes.ravel(), panels):
            ax.set_facecolor(FORBIDDEN)
            ax.fill(2 + 2 * np.cos(t), 2 + 2 * np.sin(t), color="white", zorder=1)
            ax.plot(2 + 2 * np.cos(t), 2 + 2 * np.sin(t), color=OKABE_ITO["black"], lw=1.5, zorder=3)
            methods = sorted({p["method"] for p in panel["pairs"]}, key=list(METHOD_STYLE).index)
            for m in methods:
                _plot_pairs(ax, [p for p in panel["pairs"] if p["method"] == m], squared=True)
            ax.set_xlim(*lim)
            ax.set_ylim(*lim)
            ax.set_aspect("equal")
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 1, 2, 3, 4])
            ax.set_title(panel["title"], pad=4)
        for ax in axes.ravel()[len(panels):]:
            ax.set_visible(False)
        if suptitle:
            fig.suptitle(suptitle, y=1.0)
        fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=1.5)
        low = _shared_labels(fig, axes, r"Squared Error $\varepsilon_{\mathrm{O}}(A)^{2}$",
                             r"Squared Disturbance $\eta_{\mathrm{O}}(B)^{2}$")
        methods = sorted({p["method"] for panel in panels for p in panel["pairs"]}, key=list(METHOD_STYLE).index)
        handles = [Line2D([], [], color=OKABE_ITO["black"], lw=1.5, label=REL_STYLE["binary_d"]["label"]),
                   Patch(facecolor=FORBIDDEN, edgecolor="0.6", label="Forbidden Region")]
        handles += _legend_markers(methods, corrections)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, low - 0.01), ncol=min(3, len(handles)),
                   frameon=False, columnspacing=1.4, handletextpad=0.5)
        _save(fig, path)
        plt.close(fig)


# ----------------------------------------------------------------------------- error-disturbance plane
REL_STYLE = {
    "heisenberg": dict(color=OKABE_ITO["sky"], ls=(0, (1, 1.6)), lw=1.7, label="Heisenberg"),
    "ozawa": dict(color=OKABE_ITO["orange"], ls=(0, (5, 1.6, 1, 1.6)), lw=1.4, label="Ozawa"),
    "branciard": dict(color=OKABE_ITO["purple"], ls=(0, (5, 2)), lw=1.4, label="Branciard"),
    "binary_c": dict(color=OKABE_ITO["vermillion"], ls=(0, (2.5, 1.2)), lw=1.9, label="Branciard (Dichotomic)"),
    "general_d": dict(color=OKABE_ITO["black"], ls="-", lw=0.9, label="Ozawa (Mixed States)"),
    "binary_d": dict(color=OKABE_ITO["black"], ls="-", lw=2.0, label="Ozawa (Mixed States, Dichotomic)"),
}
PLANE_LIM = 2.0     # the error and the disturbance of dichotomic observables with a dichotomic meter lie in [0, 2]


def _line(ax, x, y, key: str, zorder: float):
    ax.plot(x, y, zorder=zorder, **{k: v for k, v in REL_STYLE[key].items() if k != "label"})


def _corner_regions(d: float, n: int = 200) -> list:
    """The four regions of the square [0, 2]^2 forbidden by the dichotomic relation with the constant d.

    With eps = 2 sin(a/2) and eta = 2 sin(b/2) the relation reads sin^2 a + sin^2 b + 2 sin a sin b cos u0 >= sin^2 u0,
    d = sin u0, and it is violated exactly where a + b, (pi - a) + b, a + (pi - b) or (pi - a) + (pi - b) is below u0:
    one region around each corner of the square.  Returns (eps, eta) polygons that include the corner.
    """
    u0 = np.arcsin(min(d, 1.0))
    u = np.linspace(0, u0, n)
    arcs = [((u, u0 - u), (0, 0)), ((np.pi - u, u0 - u), (2, 0)), ((u, np.pi - u0 + u), (0, 2)),
            ((np.pi - u, np.pi - u0 + u), (2, 2))]
    return [(np.concatenate([2 * np.sin(a / 2), [cx]]), np.concatenate([2 * np.sin(b / 2), [cy]]))
            for (a, b), (cx, cy) in arcs]


def _draw_relations(ax, c: float, d: float, lim: float = PLANE_LIM):
    """Boundaries for sigma(A) = sigma(B) = 1 with the constants C_AB = c and D_AB = d, and the forbidden regions."""
    if d > 1e-12:
        for xs, ys in _corner_regions(d):
            ax.fill(xs, ys, color=FORBIDDEN, zorder=1, lw=0)
        x, y = T.boundary_general(d)
        ax.fill(np.concatenate([x, [0]]), np.concatenate([y, [0]]), color=FORBIDDEN_DARK, zorder=1.1, lw=0)
        _line(ax, x, y, "general_d", 2)
        for x, y in T.boundary_binary(d):
            _line(ax, x, y, "binary_d", 2)
    if c > 1e-12:                                   # drawn on top: for c = d both families are visible
        x, y = T.boundary_heisenberg(c, eps_max=lim)
        _line(ax, x, y, "heisenberg", 3)
        _line(ax, *T.boundary_ozawa(c), "ozawa", 3)
        for x, y in T.boundary_binary(c):
            _line(ax, x, y, "binary_c", 3)
        _line(ax, *T.boundary_general(c), "branciard", 3.1)


def _uncorrected(theta_b: float, n: int = 300):
    """(eps, eta) of the measurement family without correction: gamma = 0, theta_A from 0 to pi."""
    ta = np.linspace(0, np.pi, n)
    return 2 * np.sin(ta / 2), np.sqrt(np.clip(2 - 2 * np.cos(theta_b - ta) ** 2, 0, None))


def fig_plane(panels: list, ncols: int, path: str, corrections=("opt", "anti"), width: float = 7.0,
              lim: float = PLANE_LIM):
    """panels: dicts(title, pairs, c, d[, theta_b]); the boundaries are drawn for the constants of each panel.

    The window is the whole range [0, lim]^2 of the error and the disturbance, so that all four regions forbidden
    for dichotomic observables are shown.  With "none" among the corrections, the exact curve of the measurement
    family without correction is drawn as a dotted line.
    """
    with plt.rc_context(STYLE):
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, width / ncols * nrows * 1.08), squeeze=False,
                                 sharex=True, sharey=True)
        for ax, panel in zip(axes.ravel(), panels):
            _draw_relations(ax, panel["c"], panel["d"], lim=lim)
            if "none" in corrections:
                ax.plot(*_uncorrected(panel.get("theta_b", np.pi / 2)), color=OKABE_ITO["gray"], ls=":", lw=1.1, zorder=4)
            shown = [p for p in panel["pairs"] if p.get("role", p["correction"]) in corrections]
            methods = sorted({p["method"] for p in shown}, key=list(METHOD_STYLE).index)
            for m in methods:
                _plot_pairs(ax, [p for p in shown if p["method"] == m], squared=False, clip=False)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_aspect("equal")
            ticks = np.arange(0, lim + 1e-9, 0.5)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_title(panel["title"], pad=6)
        for ax in axes.ravel()[len(panels):]:
            ax.set_visible(False)
        fig.tight_layout(pad=0.4, w_pad=1.6, h_pad=1.5)      # w_pad: the end tick labels of adjacent panels stay apart
        low = _shared_labels(fig, axes, r"Error $\varepsilon_{\mathrm{O}}(A)$", r"Disturbance $\eta_{\mathrm{O}}(B)$")
        keys = (["heisenberg", "ozawa", "branciard", "binary_c"] if any(p["c"] > 1e-12 for p in panels) else []) + \
               ["general_d", "binary_d"]
        handles = [Line2D([], [], color=REL_STYLE[k]["color"], ls=REL_STYLE[k]["ls"], lw=REL_STYLE[k]["lw"],
                          label=REL_STYLE[k]["label"]) for k in keys]
        handles += [Patch(facecolor=FORBIDDEN_DARK, edgecolor="0.45", label="Forbidden for Any Observables"),
                    Patch(facecolor=FORBIDDEN, edgecolor="0.6", label="Forbidden for Dichotomic Observables")]
        methods = sorted({p["method"] for panel in panels for p in panel["pairs"]}, key=list(METHOD_STYLE).index)
        present = {p.get("role", p["correction"]) for panel in panels for p in panel["pairs"]}
        handles += _legend_markers(methods, [c for c in corrections if c in present])
        if "none" in corrections:
            handles.append(Line2D([], [], color=OKABE_ITO["gray"], ls=":", lw=1.1, label="No Correction, Exact"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, low - 0.01), ncol=3, frameon=False,
                   columnspacing=1.4, handletextpad=0.5)
        _save(fig, path)
        plt.close(fig)
