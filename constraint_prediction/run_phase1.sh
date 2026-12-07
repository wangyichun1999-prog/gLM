#!/usr/bin/env bash
# Launch all phase-1 fits in parallel on host (each: NGBoost/LightGBM 48 threads).
cd "${AG_GPN_ROOT:-.}"
for cfg in "y_v all" "y_v con" "y_v aligned" "y_m all" "y_p all"; do
    set -- $cfg
    OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 LGBM_THREADS=48 POLARS_MAX_THREADS=16 \
        nohup .venv/bin/python scripts/fit_constraint_models.py --target "$1" --train-set "$2" > "logs/fit_v2_$1_$2.log" 2>&1 &
done
