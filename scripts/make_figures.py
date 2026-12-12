#!/usr/bin/env python
"""Figures of the paper from the stored results.

    python scripts/make_figures.py            # writes figures/*.pdf and *.png previews

Sources: ``results/sim`` (shots sampled from the exact outcome distributions, full sweeps) and
``results/reimei`` (trapped-ion quantum computer).

The figures are of three kinds (see ``edur.figures``), each for the simulation and for the quantum computer.
In every figure the rows are the mixtures alpha (or the observables B) and the columns are the three methods.
  squared plane with the circle        fig_squared_sim, fig_squared_device
  error-disturbance plane (relations)  fig_plane_sim, fig_plane_device
  tilted B, bounds for several alpha   fig_tilted_sim, fig_tilted_device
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


def load(folder: str, name: str):
    return R.load(os.path.join(ROOT, "results", folder, f"{name}.json"))


def save_both(fn, *args, name: str, **kw):
    for ext in ("pdf", "png"):
        fn(*args, os.path.join(OUT, f"{name}.{ext}"), **kw)


def close(a, b):
    return abs(a - b) < 1e-6


def grid(pairs: list, alphas) -> list:
    """Panels with the rows alpha and the columns methods."""
    return [dict(title=rf"{LAB[m]}, $\alpha={a:g}$", pairs=[p for p in pairs if p["alpha"] == a and p["method"] == m],
                 c=a, d=1.0) for a in alphas for m in METHODS]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    made = []

    # ---------------- simulation, standard configuration B = Y
    sim = F.pair(load("sim", "circle")["points"])
    panels = grid([p for p in sim if p["correction"] in ("opt", "anti")], (1.0, 0.5, 0.0))
    save_both(F.fig_squared, panels, 3, name="fig_squared_sim")
    save_both(F.fig_plane, grid(sim, (1.0, 0.5, 0.0)), 3, name="fig_plane_sim", corrections=("opt", "none"))
    made += ["fig_squared_sim", "fig_plane_sim"]

    # ---------------- simulation, tilted B: rows theta_B
    tilted = F.pair(load("sim", "tilted")["points"])
    panels = [dict(title=rf"{LAB[m]}, $\theta_B={tex}$", theta_b=tb,
                   pairs=[p for p in tilted if close(p["theta_b"], tb) and p["method"] == m])
              for tb, tex in ((PI / 3, r"\pi/3"), (PI / 6, r"\pi/6")) for m in METHODS]
    save_both(F.fig_tilted, panels, 3, name="fig_tilted_sim")
    made.append("fig_tilted_sim")

    # ---------------- quantum computer: pure state (optimal correction) and maximally mixed state
    dev = F.pair(load(DEVICE, "hw-pure")["points"]) + F.pair(load(DEVICE, "hw-core")["points"])
    save_both(F.fig_squared, grid(dev, (1.0, 0.0)), 3, name="fig_squared_device")
    save_both(F.fig_plane, grid(dev, (1.0, 0.0)), 3, name="fig_plane_device", corrections=("opt",))
    made += ["fig_squared_device", "fig_plane_device"]

    tilted = F.pair(load(DEVICE, "hw-tilted")["points"])
    panels = [dict(title=rf"{LAB[m]}, $\theta_B=\pi/3$", theta_b=PI / 3, pairs=[p for p in tilted if p["method"] == m])
              for m in METHODS]
    save_both(F.fig_tilted, panels, 3, name="fig_tilted_device")
    made.append("fig_tilted_device")
    print("figures:", ", ".join(made))


if __name__ == "__main__":
    main()
