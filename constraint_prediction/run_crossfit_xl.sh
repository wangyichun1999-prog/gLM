#!/usr/bin/env bash
# Wait for the +-300kb / +-1Mb window tables, then run the 4 cross-fit folds with the xl feature set.
cd "${AG_GPN_ROOT:-.}"
until [ "$(ls data/sites_large/chr*.parquet 2>/dev/null | wc -l)" -ge 23 ] && ! ls data/sites_large/*.tmp >/dev/null 2>&1; do sleep 60; done
echo "large windows ready $(date)"
for k in 0 1 2 3; do echo "$k"; done | xargs -P 4 -I{} bash -c 'LGBM_THREADS=28 OMP_NUM_THREADS=28 OPENBLAS_NUM_THREADS=28 POLARS_MAX_THREADS=8 \
    .venv/bin/python scripts/fit_crossfit.py --target y_v --train-set all --featset xl --fold {} > logs/crossfit/y_v_all_xl_f{}.log 2>&1'
echo XL_CROSSFIT_DONE
