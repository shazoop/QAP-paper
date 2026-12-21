#!/usr/bin/env bash
# Launch from the repository root using Python 3.11 in the pinned CUDA environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=experiments/population_interventions
P="${PYTHON:-python}"
"$P" -B "$D/test_scoring.py"
"$P" -B "$D/population.py"
"$P" -B "$D/replay.py"
"$P" -B "$D/intervene.py"
"$P" -B "$D/scoring.py"
"$P" -B "$D/check_writes.py"
"$P" -B "$D/followups/reproduce.py"
"$P" -B "$D/followups/comparisons.py"
"$P" -B "$D/followups/shuffle.py"
