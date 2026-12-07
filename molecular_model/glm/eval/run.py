"""Unified evaluation entry point: score the models and benchmarks in the config, compute metrics, write to res/<experiment>/benchmark/<bench>/{scores.parquet, metrics.tsv}.

Usage: python -m glm.eval.run configs/eval/E001.yaml
    : experiment, seed, device, benchmarks: [...], external: bool( benchmark ),
models: [{name, kind, weights | ckpt, window, batch_size, dtype, swap_partners, focal_features, config_override, biosample}] (kind = arsenal_released or glm_ckpt;
biosample: for models with a biosample conditioning group (C1, from E101), the biosample to condition on at scoring (ENCSR annotation or unique name); omitted = aggregated features only;
when swap_partners is true, run the partner-swap diagnostic, name should carry a [swap] suffix; when focal_features is swap_class / class_len, run the focal node-feature diagnostic
(see PackedScorer); config_override overrides fields of the training config in the checkpoint,
checkpoints predating some fields need them added: E002 needs config_override: {arch: arsenal}; E003-E005 need
config_override: {partner_sampling: type_uniform}).
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from glm import paths
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.data.genome import Genome
from glm.eval.metrics import BENCH_TASK, SCORE_TRANSFORMS, evaluate
from glm.data.dataset import WindowDataset
from glm.data.packing import PartnerGraph
from glm.eval.score import PackedScorer, score_llr, score_llr_packed
from glm.model.arsenal import load_released_arsenal
from glm.data.orthologs import variant_orthologs
from glm.train.mlm import build_model, evo_setup
from glm.utils.runinfo import write_run_info

DATA = paths.DATA
RES = paths.RES
KEY = ["chrom", "pos", "ref", "alt"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def tx_track(tcfg: dict):
    """TxTrack for gene-structure-track models (training config has tx_track), otherwise None."""
    if not tcfg.get("tx_track"):
        return None
    from glm.data.tx_track import TxTrack
    return TxTrack(tcfg["tx_track"]["name"])


def bios_spec(tcfg: dict, spec: dict) -> dict | None:
    """For models with a biosample conditioning group (C1, from E101): the biosample in spec (ENCSR annotation or unique biosample name) specifies the biosample to condition on at scoring;
    if not given, only aggregated features are used (bios = 0)."""
    if not tcfg.get("biosample"):
        assert not spec.get("biosample"), "model has no biosample conditioning group"
        return None
    tab = BiosampleTable(tcfg["biosample"]["table"])
    return {"table": tab, "col": tab.column(spec["biosample"]) if spec.get("biosample") else None}


def load_model(spec: dict):
    """Returns (model, packer). packer None means seq-only single-window scoring; otherwise it is the PackedScorer of the conditioned model.
    kind: arsenal_released (released ARSENAL weights) or glm_ckpt (our trained checkpoint, config read from the checkpoint)."""
    if spec["kind"] == "arsenal_released":
        return load_released_arsenal(spec["weights"]), None
    if spec["kind"] == "glm_ckpt":
        ck = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
        tcfg = {**ck["config"], **spec.get("config_override", {})}
        model = build_model(tcfg)
        model.load_state_dict(ck["model"])
        if tcfg["arch"] == "arsenal":
            return model, None
        graph = PartnerGraph(tcfg["graph"], tcfg["corpus"], tcfg["clusters"], tuple(tcfg["edge_files"]), tcfg["partner_sampling"])
        windows = WindowDataset(str(DATA / "train" / tcfg["corpus"]), "train", train=False, min_stretch=tcfg["min_stretch"])
        evo, store = evo_setup(tcfg)
        return model, PackedScorer(windows, graph, tcfg["features"], tcfg["k_partners"], tcfg["corpus"],
                                   swap_partners=spec.get("swap_partners", False),
                                   focal_features=spec.get("focal_features", "own"), profile=tcfg.get("profile"),
                                   species=0 if model.cfg.n_species > 1 else None,  # multi-species model: all variants are human (0)
                                   evo=evo, store=store, tx=tx_track(tcfg), bios=bios_spec(tcfg, spec),
                                   mol=BiosampleTable(tcfg["mol"]["table"]) if tcfg.get("mol") else None,
                                   cage=CageTable(tcfg["mol"]["cage"]["table"]) if (tcfg.get("mol") or {}).get("cage") else None,
                                   tf=CageTable(tcfg["mol"]["tf"]["table"]) if (tcfg.get("mol") or {}).get("tf") else None,
                                   tss=CageTable(tcfg["mol"]["tss"]["table"]) if (tcfg.get("mol") or {}).get("tss") else None)
    raise ValueError(f"unknown model kind {spec['kind']}")


def external_scores(bench: str, v: pl.DataFrame) -> dict[str, np.ndarray]:
    """ ( / ). ( ), . """
    out = {}
    for p in sorted((DATA / "benchmark" / bench / "external_scores").glob("*.parquet")):
        s = pl.read_parquet(p)
        assert s.select(KEY).equals(v.select(KEY)), f"{p} is not aligned with variants.parquet"
        x = s["score"].to_numpy().astype(float)
        n_nan = int(np.isnan(x).sum())
        if n_nan:
            print(f"  [{bench}] ext:{p.stem} has {n_nan} missing values, filled with the minimum")
            x = np.where(np.isnan(x), np.nanmin(x), x)
        out[p.stem] = x
    return out


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = RES / cfg["experiment"]
    write_run_info(out, cfg)
    torch.manual_seed(cfg["seed"])
    genome = Genome(str(DATA / "ref/hg38.fa"))
    models = {spec["name"]: (spec, *load_model(spec)) for spec in cfg["models"]}

    for bench in cfg["benchmarks"]:
        task = BENCH_TASK[bench]
        v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
        bdir = out / "benchmark" / bench
        bdir.mkdir(parents=True, exist_ok=True)
        scores, rows = v.select(KEY), []
        for name, (spec, model, packer) in models.items():
            t0 = time.time()
            if packer is None:
                s = score_llr(model, genome, v, spec["window"], spec["batch_size"], cfg["device"], DTYPES[spec["dtype"]])
                cols = {"llr": name, "llr_fwd": f"{name}[fwd]"}
            else:
                orth = None if packer.evo is None else np.asarray(variant_orthologs(bench, packer.store, spec["window"]))
                s = score_llr_packed(model, genome, v, packer, spec["window"], spec["batch_size"], cfg["device"], DTYPES[spec["dtype"]],
                                     orth=orth)
                cols = {"llr": name, "llr_fwd": f"{name}[fwd]", "llr_uncond": f"{name}[uncond]", "pmi": f"{name}[pmi]"}
                if "llr_noevo" in s.columns:
                    cols["llr_noevo"] = f"{name}[noevo]"
                for c in s.columns:  # phylogenetic likelihood heads (from E034): phylo{j} (LLR) and phylo{j}_logmu (site rate, lower = more conserved), including _uncond; conservation regression head cons{j} (negated predicted phyloP)
                    if c.startswith(("phylo", "cons", "mol")):
                        cols[c] = f"{name}[{c}]"
                scores = scores.with_columns(**{f"{name}.n_partners": s["n_partners"]})
            print(f"  [{bench}] {name}: {v.height} variants in {time.time() - t0:.0f}s")
            conf = tuple(c for c in ("logp_ref", "entropy", "logp_ref_uncond", "entropy_uncond") if c in s.columns)  # site confidence (written to scores only)
            scores = scores.with_columns(**{f"{name}.{c}": s[c] for c in ("llr", "llr_fwd", "llr_rc") + tuple(k for k in cols if k not in ("llr", "llr_fwd")) + conf})
            for col, label in cols.items():
                x = s[col].to_numpy()
                for tname, f in SCORE_TRANSFORMS[task].items():
                    rows += evaluate(v, task, label, tname, f(x))
        if cfg["external"]:
            for name, x in external_scores(bench, v).items():
                rows += evaluate(v, task, f"ext:{name}", "score", x)
        scores.write_parquet(bdir / "scores.parquet")
        m = pl.DataFrame(rows).with_columns(benchmark=pl.lit(bench), experiment=pl.lit(cfg["experiment"]))
        m.write_csv(bdir / "metrics.tsv", separator="\t")
        head = m.filter(pl.col("stratum_col") == "all").select("model", "transform", "metric", "value", "se")
        print(f"== {bench}\n{head}")


if __name__ == "__main__":
    main(sys.argv[1])
