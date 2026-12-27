#!/bin/sh
# Reproduce all results and figures of this paper. Run from anywhere.
set -e
cd "$(dirname "$0")"
mkdir -p ../results ../figures
python3 run_paper2.py >> ../results/run_paper2.log 2>&1
python3 figs_schematic_p2.py
python3 figs_p2.py
echo done
