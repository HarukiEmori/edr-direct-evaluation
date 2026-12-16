# Direct evaluation of the error-disturbance relation

Programs and measurement records of the paper

> Haruki Emori, Masanao Ozawa, and Akihisa Tomita,
> "Direct evaluation of error--disturbance uncertainty relation using a currently available quantum computing platform,"
> arXiv:2405.11447.

The paper evaluates the quantum root-mean-square (qrms) error and disturbance of a qubit measurement by three
methods and tests error-disturbance relations with the evaluated values.

- **TSM**, the three-state method: three circuits with different input states.
- **WMM**, the weak measurement method: one circuit, joint readout of a weak probe and of the outcome.
- **PDM**, the probe decoherence method: one circuit, one expectation value of a weak probe.

The repository contains the package `edur` (circuits written with pytket, estimators, figures), the record
of the demonstration on the trapped-ion quantum computer `reimei`, which was accessed through Quantinuum
Nexus, and the results of a shot-based simulation of the dependence on the coupling strength.

## Model

| Object | Definition |
| :-- | :-- |
| Input state | `rho_alpha = (1 + alpha X) / 2` |
| Observables | `A = Z`, `B = cos(theta_B) Z + sin(theta_B) Y` |
| Measurement | projective measurement of `A' = cos(theta_A) Z + sin(theta_A) Y`, followed by the rotation `Rx(gamma)` of the system |
| Correction | `opt`: `gamma = theta_A - theta_B`, `anti`: `gamma = theta_A - theta_B + pi`, `none`: `gamma = 0` |

For this family the squared qrms error and disturbance are, for every input state,

    eps^2 = 2 - 2 cos(theta_A)
    eta^2 = 2 - 2 cos(theta_B - theta_A + gamma) cos(theta_B - theta_A)

The observables are dichotomic, and the estimators of the three methods are exact at any coupling strength
`theta_W` of the weak probe with `sin(2 theta_W) != 0`:

    TSM   q = 2 + <o>_rho + <o>_{O rho O} - 2 (1 + <O>_rho) <o>_{O = +1}
    WMM   q = 2 - 2 <chi o> / sin(2 theta_W)
    PDM   q = 2 (1 - <chi>) / sin^2(2 theta_W)

Here `q` is the squared error (`O = A`) or the squared disturbance (`O = B`), `o` is the outcome that
represents the observable after the measurement (the meter for the error, a final measurement of `B` for the
disturbance), and `chi` is the outcome of the `X` measurement of the weak probe.
Unless stated otherwise `theta_W = pi/4`, where the variances of the WMM and the PDM are minimal.

## Contents

| Path | Role |
| :-- | :-- |
| `src/edur/theory.py` | States, observables, the measurement model, the qrms error and disturbance, the constants `C_AB` and `D_AB`, boundaries of the relations |
| `src/edur/circuits.py` | Circuit specifications, logical circuits, circuits in the native gates (`PhasedX`, `Rz`, `ZZPhase`), exact outcome distributions |
| `src/edur/estimators.py` | Estimators as linear combinations of sample means: estimate, standard error, exact variance |
| `src/edur/design.py` | Data points and data sets |
| `src/edur/run.py` | Shot-based simulation (shots sampled from the exact outcome distributions) and evaluation of the data sets |
| `src/edur/programs.py` | Packing of several circuits into one program with mid-circuit measurement and reset |
| `src/edur/nexus.py` | Submission to and collection from Quantinuum Nexus |
| `src/edur/provenance.py` | Run records |
| `src/edur/figures.py` | The three kinds of figures of the paper |
| `scripts/` | Command-line entry points (see below) |
| `tests/` | Tests of the formulas, the circuits, the statistics, and the packed programs |
| `results/` | Stored results and run records |
| `figures/` | Figures of the paper (PDF and PNG) |

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q
```

`requirements.txt` lists the versions with which the results of the paper were produced (Python 3.13).

## Reproducing the results

The following commands run offline.

```bash
P=.venv/bin/python
$P scripts/verify_theory.py                                        # formulas and estimators: every check prints PASS
$P scripts/run_simulation.py --sets strength circle-weak --reps 2000                  # simulation with 500 shots per circuit (results/sim)
$P scripts/run_simulation.py --sets circle tilted --reps 2000 --out results/sim-stat
$P scripts/nexus_collect.py --campaign reimei --offline --sets hw-core hw-tilted hw-weak hw-states hw-pure hw-pure-anti hw-half hw-states-half hw-arcs
$P scripts/nexus_collect.py --campaign reimei-repeat --base reimei --offline --sets hw-pure-anti   # the repeated job
$P scripts/make_figures.py                                         # figures/*.pdf and *.png
$P scripts/paper_numbers.py                                        # numbers and tables of the paper (results/paper_numbers.json)
```

The simulation uses fixed seeds, and the stored files are reproduced exactly.
`nexus_collect.py --offline` evaluates the data sets of the demonstration from the stored shot tables.
`paper_numbers.py` computes every number of the paper that depends on the data, writes the LaTeX sources of
its tables, and checks the statements of the paper that depend on the data.

## Demonstration on `reimei`

Nine jobs on `reimei` were completed from November 30 to December 1 and on December 14, 2026 (UTC), each
circuit with 500 shots and without error mitigation.
Up to 12 circuits are packed into one program, with a measurement and a reset of the qubits between the
circuits, and a circuit that is shared by several data sets was executed once.

| Data set | Setting | Circuits used in the paper | Programs |
| :-- | :-- | :-- | :-- |
| `hw-core` | `alpha = 0`, `theta_B = pi/2`, `theta_A` in `{0, pi/4, pi/2, 3pi/4, pi}`, optimal and anti-optimal correction | 75 | 7 |
| `hw-tilted` | `alpha = 0`, `theta_B = pi/3`, `theta_A` in `{0, pi/6, pi/3}`, optimal correction | 25 | 3 |
| `hw-weak` | `alpha = 0`, `theta_B = pi/2`, `theta_W = 0.3` at `theta_A` in `{0, pi/4, pi/2}` and `theta_W = 0.15` at `theta_A = pi/4` (WMM and PDM) | 16 | 2 |
| `hw-states` | Pauli expectation values of the prepared input states with `alpha = 0` and `alpha = 1` | 6 | 1 |
| `hw-pure` | `alpha = 1`, `theta_B = pi/2`, the five values of `theta_A`, optimal correction | 40 | 4 |
| `hw-pure-anti` | `alpha = 1`, `theta_B = pi/2`, the five values of `theta_A`, anti-optimal correction | 20 | 2 |
| `hw-half` | `alpha = 0.5`, `theta_B = pi/2`, the five values of `theta_A`, optimal and anti-optimal correction | 60 | 5 |
| `hw-states-half` | Pauli expectation values of the prepared input state with `alpha = 0.5` | 3 | 1 |
| `hw-arcs` | `alpha = 0`, `theta_B = pi/3`, `theta_A` in `{0, pi/6, pi/3}` and these values increased by `pi`, optimal and anti-optimal correction | 55 | 5 |

The job `hw-states` contains 12 circuits, of which the paper uses the 6 circuits of the states with
`alpha = 0` and `alpha = 1`.

The two programs of the job `hw-pure-anti` were executed a second time on `reimei`, in a job completed on
December 16, 2026 (UTC), with the same circuits in the same order and 500 shots per circuit.
Its records are in `results/reimei-repeat/`.
The paper reports this repetition in the appendix on the groups of data points; all its other results, including
the tables, the figures, and the root-mean-square errors, use the first execution.
`nexus_collect.py --base reimei` evaluates the data points that contain a repeated circuit and takes the circuits
that were not repeated (the circuits of the TSM that prepare the eigenstate, executed in the job `hw-core`) from
`results/reimei/`.

A new run needs an account of Quantinuum Nexus (`qnx login` in a terminal) and credits.

```bash
$P scripts/nexus_submit.py --sets hw-core --device reimei --shots 500                              # plan and cost estimate, nothing is sent
$P scripts/nexus_submit.py --sets hw-core --device reimei --shots 500 --submit --confirm-hardware
$P scripts/nexus_collect.py --campaign reimei --sets hw-core                                       # status, download, evaluation
$P scripts/nexus_submit.py --sets hw-pure-anti --device reimei --shots 500 --campaign reimei-repeat --repeat reimei/hw-pure-anti-reimei-20261214-033138   # a recorded job executed again
```

## Results

| Path | Content |
| :-- | :-- |
| `results/sim/` | Shot-based simulation of the data sets `strength` and `circle-weak` (500 shots per circuit, 2000 repetitions) |
| `results/sim-stat/` | Shot-based simulation of the data sets `circle` and `tilted` (500 shots per circuit, 2000 repetitions), for the statistics of the estimators |
| `results/reimei/` | Demonstration on `reimei` |
| `results/reimei-repeat/` | Second execution of the job `hw-pure-anti` on `reimei` |
| `results/paper_numbers.json` | Numbers and tables of the paper |

Each `<set>.json` contains the counts of every circuit, the estimates with their standard errors, and the
exact values, and `<set>.record.json` is the run record (program, environment, device, jobs, times).
For the demonstration, `manifest-<job>.json` lists the programs and circuits of a job, `backend-<job>.json`
is the description of the device that the platform returned with the results, `jobs.jsonl` is the log of
the submissions and completions, and `shots/` holds the shot table of every circuit (`shots/index.json`
maps the circuits to the files).
The field `commit` of a job in these files is the revision of the authors' working copy from which the job
was submitted.

## License

MIT License (see `LICENSE`).
