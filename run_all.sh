#!/bin/bash
# Reproduces all experiments of the revised manuscript (synthetic data, 20 generator seeds).
# Run from this folder. Data sets are cached in ./cache (about 50 MB per seed), results go to ./res.
# Runtime on a six-core desktop CPU: about 1 h for the main benchmark, 4-5 h in total.
set -e
P=6                                    # parallel processes
S20=$(seq 2026 2045)                   # seed 2026 gives the data of original_figures/code
S10=$(seq 2026 2035)
python run_rev_main.py   cache res $S20 --procs $P              # main benchmark, 45 monitor configurations
python run_rev_ksweep.py cache res $S20 --procs $P              # number of regimes K and selection criteria
python run_rev_cov.py    cache res $S20 --procs $P              # coverage gap: gate, fallbacks, healthy campaigns
python run_rev_robust.py cache res $S10 --procs $P              # fault and schedule scenarios
python run_rev_main.py   cache_scen res $S10 --procs $P --noise 2   # doubled sensor noise
python run_rev_main.py   cache_scen res $S10 --procs $P --noise 4   # quadrupled sensor noise
python run_rev_main.py   cache_scen res $S10 --procs $P --nonlinear # nonlinear healthy couplings
python rev_aggregate.py res agg_final.json                      # means, SDs, tests over seeds
mkdir -p figs
python figs_rev.py agg_final.json figs                          # Figures 6, 7, 9 and 10
python fig1_rev.py figs/fig1_rev.png                            # Figure 1 (pipeline)
