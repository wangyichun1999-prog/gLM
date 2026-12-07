"""Collect metrics.tsv from all experiments into res/leaderboard/{metrics_all.tsv, leaderboard.md}.

leaderboard.md has one table per benchmark; main metrics:
- Disease (TraitGym): AUPRC_by_chrom_wavg (all), plus pooled AUPRC in the low-conservation stratum (phyloP241 < 2.27) and the "in footprint and non-conserved" stratum
- QTL (DART): Pearson / Spearman on positives, and AUPRC of |LLR|
External scores (ext:*) come only from EXT_EXPERIMENTS (E001; broad DART external scores added in E009);
if a benchmark x model appears in several of them, the later one in the list wins (no duplicates).
Usage: python -m glm.eval.leaderboard
"""
from pathlib import Path

import polars as pl
from glm import paths

RES = paths.RES
OUT = RES / "leaderboard"
EXT_EXPERIMENTS = ["E001_external_baselines", "E009_dart_external_baselines"]  # external score sources; later ones take precedence
AF_CONFOUNDED = {"traitgym_complex_v1"}  # negatives matched on MAF: D2/D3 (gnomAD-augmented) models are confounded here, flag them

COLUMNS = {
    "disease": [("all", "all", "AUPRC_by_chrom_wavg"), ("all", "all", "AUROC_by_chrom_wavg"),
                ("conservation", "nonconserved", "AUPRC"), ("conservation", "conserved", "AUPRC"),
                ("footprint_x_conservation", "footprint_nonconserved", "AUPRC")],
    "qtl": [("all", "all", "Pearson_pos"), ("all", "all", "Spearman_pos"), ("all", "all", "AUPRC_abs"),
            ("conservation", "nonconserved", "Pearson_pos")],
}


def collect() -> pl.DataFrame:
    files = sorted(RES.glob("E*/benchmark/*/metrics.tsv")) + sorted(RES.glob("E*/benchmark/*/controls_metrics.tsv"))
    m = pl.concat([pl.read_csv(f, separator="\t", schema_overrides={"stratum": pl.String}) for f in files])
    is_ext = pl.col("model").str.starts_with("ext:")
    ext = m.filter(is_ext & pl.col("experiment").is_in(EXT_EXPERIMENTS)) \
        .with_columns(_r=pl.col("experiment").replace_strict({e: i for i, e in enumerate(EXT_EXPERIMENTS)}))
    ext = ext.join(ext.group_by("benchmark", "model").agg(pl.col("_r").max()), on=["benchmark", "model", "_r"]).drop("_r")
    return pl.concat([m.filter(~is_ext), ext])


def table(m: pl.DataFrame, bench: str) -> str:
    sub = m.filter(pl.col("benchmark") == bench)
    task = "disease" if sub["metric"].str.contains("by_chrom").any() else "qtl"
    keys = sub.select("experiment", "model", "transform").unique()
    npos = {}
    for col, s, metric in COLUMNS[task]:
        c = sub.filter((pl.col("stratum_col") == col) & (pl.col("stratum") == s) & (pl.col("metric") == metric))
        if c.height:
            npos[s] = c["n_pos"][0]
        c = c.select("experiment", "model", "transform",
                     pl.format("{} ± {}", pl.col("value").round(3), pl.col("se").round(3)).alias(f"{metric}[{s}]"),
                     pl.col("value").alias(f"_{metric}[{s}]"))
        keys = keys.join(c, on=["experiment", "model", "transform"], how="left")
    sort_col = [c for c in keys.columns if c.startswith("_")][0]
    keys = keys.sort(sort_col, descending=True, nulls_last=True)
    shown = [c for c in keys.columns if not c.startswith("_")]
    lines = [f"## {bench}" + (" (MAF-matched negatives: D2/D3 models have AF confounding)" if bench in AF_CONFOUNDED else ""), "",
             "Positives: " + ", ".join(f"{k} {v}" for k, v in npos.items()), "",
             "| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    lines += ["| " + " | ".join("" if x is None else str(x) for x in row) + " |" for row in keys.select(shown).iter_rows()]
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    m = collect()
    m.write_csv(OUT / "metrics_all.tsv", separator="\t")
    md = ["# Leaderboard (auto-generated: python -m glm.eval.leaderboard)", "",
          "Values are point estimate ± SE. transform: minus_llr = -LLR, abs_llr = |LLR|, llr = signed LLR, score = external score (oriented).",
          "`[fwd]` uses the forward strand only (DART-Eval convention); no suffix = mean of forward and reverse complement.", ""]
    md += [table(m, b) + "\n" for b in sorted(m["benchmark"].unique())]
    (OUT / "leaderboard.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUT / 'leaderboard.md'}")


if __name__ == "__main__":
    main()
