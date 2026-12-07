# GPN-Star integration

The model, training and evaluation code is part of the `glm` package in `molecular_model/glm/` (install with `pip install -e molecular_model`):
- GPN-Star port and MSA loading: `glm/model/gpnstar.py`, `glm/data/msa.py`, `glm/data/gpnstar_train.py`
- Fine-tuning GPN-Star with molecular heads: `glm/model/starmol.py`, `glm/train/starmol_ft.py`, `glm/eval/starmol_eval.py`
- Candidate (A/C/G/T) molecular coupling into a frozen GPN-Star: `glm/model/candidate_molecular.py`, `glm/train/candidate_molecular.py`, `glm/eval/candidate_molecular.py`
- Reliable-anchor coupling, molecular tokens and LoRA: `glm/model/reliable_candidate.py`, `glm/train/reliable_candidate.py`, `glm/eval/reliable_candidate.py`

Files here:
- `configs/` - `finetune_gpnstar_*.yaml`, `candidate_coupling_*.yaml`, `reliable_coupling.yaml`, `molecular_tokens*.yaml` (incl. LoRA and the repeat run)
- `prepare_reliable_coupling_data.py` - anchor-position training cache; `train_molecular_tokens_repeat.py` - repeat run with a new seed
- `finetune_forgetting_tables.py`, `reliable_coupling_tables.py`, `molecular_tokens_repeat_tables.py` - paired-bootstrap tables for Fig. 5
