#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHON=${PYTHON:-python3}
WORKERS=${WORKERS:-4}
MODE=${1:-fresh}
OUT=${2:-results}
case "$MODE" in fresh|cached) ;; *) echo 'Usage: run_figure1.sh [fresh|cached] [output-directory]' >&2; exit 2;; esac
"$PYTHON" -u reduced_map.py --mode "$MODE" --workers "$WORKERS" --out "$OUT"
if [[ "$MODE" == fresh ]]; then
  "$PYTHON" -u compute_boundaries.py --workers "$WORKERS" --out "$OUT/boundaries.json"
else
  cp reference_boundaries.json "$OUT/boundaries.json"
fi
"$PYTHON" plot_reduced.py --input "$OUT" --out "$OUT" --boundaries "$OUT/boundaries.json"
"$PYTHON" plot_reduced.py --input "$OUT" --out "$OUT" --no-contours
