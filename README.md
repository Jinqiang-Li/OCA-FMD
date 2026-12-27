# Operating-condition-aware fault monitoring of hydropower generating units

Code and aggregated results for the paper "Operating-Condition-Aware Fault Monitoring and Diagnosis for
Hydropower Generating Units: A Simulation-Based Evaluation". All signals are synthetic and are regenerated
from the generator seeds; no plant data are used or needed.

## Contents

| Path | Content |
|---|---|
| `hydro_synth.py` | Synthetic signal generator of a Francis-type unit (Appendix A of the paper) |
| `common.py` | Quadratic operating-condition basis and channel blocks |
| `rev_lib.py` | Data sets of one seed, monitors, control charts, metrics and statistical tests |
| `run_rev_main.py` | Main benchmark: selection on the validation stream, calibrations A to D, the 32 tuned monitors and the reference configurations, ablation, localisation and diagnosis; `--noise 2`, `--noise 4` and `--nonlinear` give the robustness scenarios |
| `run_rev_ksweep.py` | Number of regimes, K = 1 to 12 |
| `run_rev_cov.py` | Coverage gap: likelihood gate, fallback monitors and short healthy campaigns |
| `run_rev_robust.py` | Fault and operating-schedule scenarios |
| `rev_aggregate.py` | Means, standard deviations and tests over seeds, written to one JSON file |
| `figs_rev.py`, `fig1_rev.py` | Figures 6, 7, 9 and 10, and Figure 1 |
| `run_all.sh` | Runs all of the above |
| `results/agg_final.json` | Aggregated results of all seeds, as reported in the paper |
| `original_figures/code/` | Single-seed benchmark (seed 2026) and the scripts of Figures 2, 3, 4, 5 and 8 |

Calibrations: A, 99.5th percentile of the calibration scores; B, 1.5 false-alarm steps per 1000 on the healthy
test steps (oracle); C, at most one alarm event per 1000 steps (oracle); D, quantile 1 - 1.5/1000 of the healthy
validation stream (realisable).

## Reproducing the results

    pip install -r requirements.txt
    bash run_all.sh

The main benchmark, the K sweep and the coverage gap use 20 generator seeds (2026 to 2045), the robustness
scenarios 10 (2026 to 2035). Data are cached in `cache/` and `cache_scen/` (about 50 MB per seed), per-seed results
go to `res/`, the aggregate to `agg_final.json` and the figures to `figs/`. On a six-core desktop CPU the main
benchmark takes about 1 h and everything 4 to 5 h; `P` in `run_all.sh` sets the number of processes. A single
seed runs with `python run_rev_main.py cache res 2026 --procs 1`.

Figures 2, 3, 4, 5 and 8:

    cd original_figures/code
    sh runall.sh

This writes `p2_f1.png` to `p2_f10.png` to `original_figures/figures/` in about 5 min on a desktop CPU. The paper
uses `p2_f2.png` (Figure 2), `p2_f3.png`, `p2_f4.png` and `p2_f5.png` (Figures 3 to 5) and `p2_f8.png` (Figure 8).

## Software

Tested with Python 3.11.0, numpy 2.3.2, scipy 1.16.1, scikit-learn 1.7.1 and matplotlib 3.10.5. The fault,
schedule, noise and nonlinear scenarios were run with Python 3.8.10, numpy 1.24.4, scipy 1.10.1 and
scikit-learn 1.3.2, which regenerated identical data (largest relative difference 6e-16).
