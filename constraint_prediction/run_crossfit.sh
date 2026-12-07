#!/usr/bin/env bash
# All chromosome cross-fit jobs, at most 10 concurrent on host (LightGBM 28 threads each).
cd "${AG_GPN_ROOT:-.}"
mkdir -p logs/crossfit
{
  for ts in all con aligned; do for k in 0 1 2 3; do echo "$ts full $k"; done; done
  for fs in no100k local; do for k in 0 1 2 3; do echo "all $fs $k"; done; done
} | xargs -P 10 -L 1 bash -c 'LGBM_THREADS=28 OMP_NUM_THREADS=28 OPENBLAS_NUM_THREADS=28 POLARS_MAX_THREADS=8 \
    .venv/bin/python scripts/fit_crossfit.py --target y_v --train-set $0 --featset $1 --fold $2 > logs/crossfit/y_v_$0_$1_f$2.log 2>&1'
echo ALL_CROSSFIT_DONE
