# Molecular and evolutionary evidence for non-coding variant effect prediction

Code for the ML4FG final report. Author: Yichun Wang. Only analysis/model scripts and configs are included; data, checkpoints, scores and logs are not.

Folders, in report order:
- `constraint_prediction/` - predicting evolutionary constraint from AlphaGenome Atlas features: feature building, Lasso / NGBoost / LightGBM models, SHAP, cCRE conservation classes, TraitGym and MPRA benchmarks, EDA and allele averaging (Supplementary Figs 1-2).
- `molecular_model/` - the `glm` package: sequence model with molecular state, TF, Atlas and MLM heads; data building; training configs named by what they train (`configs/state_*`, `configs/scratch_*`); variant scoring.
- `gpn_integration/` - fine-tuning GPN-Star with molecular objectives, candidate (A/C/G/T) molecular coupling, reliable-anchor coupling, molecular tokens and LoRA.
- `evaluation/` - QTL, MPRA and TraitGym metrics and the paired bootstrap.
- `figures/` - `fig1_overview.py` ... `fig5_gpn_coupling.py`, `figS1_eda.py` ... `figS4_scratch_joint.py`, and the shared `style.py`.

How to run (paths are placeholders such as `$DATA_DIR`, `$MSA_DIR`, `$OUT_DIR`, or come from `GLM_ROOT`, `MIDTERM_DIR`, `EXT_DATA_ROOT`, `AG_ATLAS_ALL_TRACK`, `GENCODE_GTF`):
- install: `pip install -e molecular_model`
- train: `torchrun --nproc_per_node=N -m glm.train.mlm molecular_model/configs/<config>.yaml`
- evaluate: `python -m glm.eval.unified_eval <run_dir> <benchmarks> --ckpt <checkpoint>`
- figures: `python figures/<script>.py` from the repository root

Data sources: ENCODE SCREEN cCRE v4, ReMap 2022, AlphaGenome Atlas, GPN-Star and the 447-way Cactus alignment, TraitGym, DART-Eval dsQTL / caQTL, Kircher et al. 2019 MPRA.
