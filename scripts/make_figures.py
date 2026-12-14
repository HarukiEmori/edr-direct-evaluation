#!/usr/bin/env python
"""Figures of the paper from the stored results of the quantum computer.

    python scripts/make_figures.py            # writes figures/*.pdf and *.png previews

Source: ``results/reimei`` (trapped-ion quantum computer).

The figures are of two kinds (see ``edur.figures``).  In every figure the columns are the three methods.
  fig_squared_device   standard configuration B = Y, plane of the squared error and the squared disturbance with
                       the circle; rows are the mixtures alpha
  fig_plane_device     the same data in the plane of the error and the disturbance over its whole range, with the
                       boundaries of the relations
  fig_tilted_device    B with theta_B = pi/3 in the maximally mixed state, plane of the error and the disturbance
"""
from __future__ import annotations

import os

import numpy as np

from edur import figures as F, provenance, run as R

ROOT = provenance.ROOT
OUT = os.path.join(ROOT, "figures")
PI = np.pi
LAB = F.METHOD_LABEL
METHODS = ("tsm", "wmm", "pdm")
DEVICE = "reimei"
STANDARD = ("hw-pure", "hw-pure-anti", "hw-half", "hw-core")     # standard configuration: alpha = 1, 1, 0.5, 0
TILTED = "hw-arcs"                                               # theta_B = pi/3 in the maximally mixed state
ALPHAS = (1.0, 0.5, 0.0)


def load(folder: str, name: str):
    return R.load(os.path.join(ROOT, "results", folder, f"{name}.json"))


def device_pairs(folder: str = DEVICE) -> dict:
    """Pairs of the error and the disturbance of every data set of the figures, by the name of the set."""
    return {name: F.pair(load(folder, name)["points"]) for name in STANDARD + (TILTED,)}


def save_both(fn, *args, name: str, out: str, **kw):
    for ext in ("pdf", "png"):
        fn(*args, os.path.join(out, f"{name}.{ext}"), **kw)


def standard_panels(pairs: dict) -> list:
    """Panels of the standard configuration with the rows alpha and the columns methods."""
    std = [p for name in STANDARD for p in pairs[name]]
    return [dict(title=rf"{LAB[m]}, $\alpha={a:g}$", pairs=[p for p in std if p["alpha"] == a and p["method"] == m],
                 c=a, d=1.0) for a in ALPHAS for m in METHODS]


def tilted_panels(pairs: dict) -> list:
    """Panels for theta_B = pi/3 in the maximally mixed state: C_AB = 0 and D_AB = sin(theta_B)."""
    return [dict(title=rf"{LAB[m]}, $\theta_B=\pi/3$", theta_b=PI / 3, c=0.0, d=float(np.sin(PI / 3)),
                 pairs=[p for p in pairs[TILTED] if p["method"] == m]) for m in METHODS]


def figures(pairs: dict, out: str = OUT) -> list:
    os.makedirs(out, exist_ok=True)
    panels = standard_panels(pairs)
    save_both(F.fig_squared, panels, 3, name="fig_squared_device", out=out)
    save_both(F.fig_plane, panels, 3, name="fig_plane_device", out=out)
    save_both(F.fig_plane, tilted_panels(pairs), 3, name="fig_tilted_device", out=out)
    return ["fig_squared_device", "fig_plane_device", "fig_tilted_device"]


def main() -> None:
    pairs = device_pairs()
    made = figures(pairs)
    print("figures:", ", ".join(made))
    print("data sets:", ", ".join(pairs))


if __name__ == "__main__":
    main()
