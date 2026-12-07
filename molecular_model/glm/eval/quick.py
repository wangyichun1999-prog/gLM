"""Fast in-training benchmark: point estimates of headline metrics, written to TensorBoard alongside ARSENAL (E001).

Headline: disease AUPRC_by_chrom_wavg (-LLR and |LLR|); QTL positive-only Pearson (signed LLR). Official results come from glm.eval.run.
"""
from pathlib import Path

import numpy as np
import polars as pl
import torch

from glm import paths
from glm.data.genome import Genome
from glm.eval.metrics import BENCH_TASK, by_chrom_weighted, correlation
from glm.data.orthologs import variant_orthologs
from glm.eval.score import packed_inputs, run_packed, score_llr

DATA = paths.DATA
E001 = paths.RES / "E001_external_baselines/benchmark"
HEADLINE = {  # (task) -> [(metric name, E001 transform, E001 metric)]
    "disease": [("AUPRC_minus_llr", "minus_llr", "AUPRC_by_chrom_wavg"), ("AUPRC_abs_llr", "abs_llr", "AUPRC_by_chrom_wavg")],
    "qtl": [("Pearson_pos", "llr", "Pearson_pos")],
}


class QuickEval:
    def __init__(self, benchmarks: list[str], packer=None, window: int = 350, batch_size: int = 512):
        """packer None: seq-only single-window scoring; otherwise (conditioned model) use conditioned LLR (forward/RC average).
        Packed inputs are model-independent: built on first call (a few minutes on CPU) and cached; later calls only run the GPU."""
        self.genome = Genome(str(DATA / "ref/hg38.fa"))
        self.inputs = {}
        self.window, self.batch_size, self.packer = window, batch_size, packer
        # QTL reports positive-only Pearson, so score positives only (559 of 27,346 dsQTL variants)
        self.variants, self.rows = {}, {}
        for b in benchmarks:
            v = pl.read_parquet(DATA / "benchmark" / b / "variants.parquet")
            keep = v["label"].to_numpy().astype(bool) if BENCH_TASK[b] == "qtl" else np.ones(v.height, bool)
            self.variants[b], self.rows[b] = v.filter(pl.Series(keep)), np.flatnonzero(keep)  # rows: row indices in the full variant table
        self.ref = {}
        for b in benchmarks:
            m = pl.read_csv(E001 / b / "metrics.tsv", separator="\t").filter(
                (pl.col("model") == "ARSENAL_v3") & (pl.col("stratum_col") == "all"))
            for name, tr, metric in HEADLINE[BENCH_TASK[b]]:
                self.ref[f"{b}/{name}"] = m.filter((pl.col("transform") == tr) & (pl.col("metric") == metric))["value"][0]

    @torch.no_grad()
    def __call__(self, model, device) -> dict[str, float]:
        was_training = model.training
        out = {}
        for b, v in self.variants.items():
            if self.packer is None:
                llr = score_llr(model, self.genome, v, self.window, self.batch_size, str(device), torch.bfloat16)["llr"].to_numpy()
            else:
                if b not in self.inputs:
                    orth = None if self.packer.evo is None else \
                        np.asarray(variant_orthologs(b, self.packer.store, self.window))[self.rows[b]]
                    self.inputs[b] = packed_inputs(self.genome, v, self.packer, self.window, self.batch_size // 4, uncond=False,
                                                   orth=orth)[0]
                r, _ = run_packed(model, self.inputs[b], v, str(device), torch.bfloat16)
                llr = (r["fwd"] + r["rc"]) / 2
            label = v["label"].to_numpy().astype(bool)
            if BENCH_TASK[b] == "disease":
                chrom = v["chrom"].to_numpy()
                out[f"{b}/AUPRC_minus_llr"] = by_chrom_weighted("AUPRC", label, -llr, chrom, n_boot=2)[0]
                out[f"{b}/AUPRC_abs_llr"] = by_chrom_weighted("AUPRC", label, np.abs(llr), chrom, n_boot=2)[0]
            else:
                out[f"{b}/Pearson_pos"] = correlation("Pearson", llr[label], v["effect"].to_numpy()[label], n_boot=2)[0]
        model.train(was_training)
        return out
