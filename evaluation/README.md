# Evaluation

`stats.py` - paired bootstrap used for all comparisons (TraitGym resampled by match group, QTL by variant, MPRA by element).

Benchmark tables, variant scoring and metrics are part of the `glm` package (`molecular_model/glm/eval/`):
- `benchmarks.py` - TraitGym Mendelian / complex, DART-Eval dsQTL / caQTL, Kircher MPRA variant tables
- `score.py`, `unified_eval.py`, `sequence_channels.py` - variant scoring (masked LLR, molecular-head ref/alt differences, single cell channels)
- `metrics.py`, `leaderboard.py`, `run.py` - AP, Pearson r, within-element AUROC, conservation strata
