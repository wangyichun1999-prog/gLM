"""Build benchmarks in a unified format: data/benchmark/<name>/{variants.parquet, external_scores/<model>.parquet, README.md}.

Variant table: chrom ("chr1"), pos (1-based, hg38), ref, alt, label (bool); QTLs also have effect (alt relative to ref),
plus source metadata and the stratum columns from annotate.annotate(). ref must match hg38; mismatches raise, or (DART tables with unoriented alleles) are oriented by rule.
External scores: chrom/pos/ref/alt/score, oriented so larger = more likely pathogenic / more positive effect.

Usage: python -m glm.eval.benchmarks [name ...] (no name rebuilds all)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from glm import paths
from glm.data.genome import Genome
from glm.eval.annotate import annotate

DATA = paths.DATA
RAW = DATA / "raw"
HG38 = DATA / "ref/hg38.fa"
CHAIN_HG19_TO_HG38 = DATA / "ref/hg19ToHg38.over.chain.gz"
KEY = ["chrom", "pos", "ref", "alt"]


def _check_ref(df: pl.DataFrame, genome: Genome) -> None:
    ref_g = [genome.fetch(c, p - 1, p).upper() for c, p in zip(df["chrom"], df["pos"])]
    bad = (pl.Series(ref_g) != df["ref"]).sum()
    assert bad == 0, f"{bad} variants have ref inconsistent with hg38"


def _orient_by_reference(df: pl.DataFrame, genome: Genome, effect_allele: str) -> tuple[pl.DataFrame, int]:
    """DART tables only give allele1/allele2. Use hg38 to set ref/alt and flip effect and external scores to "alt relative to ref".
    effect_allele: which allele the source effect refers to ("allele1" or "allele2"). Rows where neither allele is ref are dropped."""
    ref_g = pl.Series([genome.fetch(c, p - 1, p).upper() for c, p in zip(df["chrom"], df["pos"])])
    df = df.with_columns(_g=ref_g)
    a1_is_ref, a2_is_ref = pl.col("allele1") == pl.col("_g"), pl.col("allele2") == pl.col("_g")
    n_drop = df.filter(~a1_is_ref & ~a2_is_ref).height
    df = df.filter(a1_is_ref | a2_is_ref)
    # effect refers to effect_allele; sign is unchanged when effect_allele is alt
    other = "allele2" if effect_allele == "allele1" else "allele1"
    sign = pl.when(pl.col(other) == pl.col("_g")).then(1.0).otherwise(-1.0)
    df = df.with_columns(
        ref=pl.when(a1_is_ref).then(pl.col("allele1")).otherwise(pl.col("allele2")),
        alt=pl.when(a1_is_ref).then(pl.col("allele2")).otherwise(pl.col("allele1")),
        _sign=sign,
    )
    return df, n_drop


def _liftover_hg19_to_hg38(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """UCSC liftOver (single base). Sites landing on the reverse strand get allele1/allele2 complemented. Rows that fail or land off main chromosomes are dropped; returns the drop count.
    Original coordinates are kept in chrom_hg19 / pos_hg19."""
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    df = df.with_row_index("_i").with_columns(chrom_hg19=pl.col("chrom"), pos_hg19=pl.col("pos"))
    with tempfile.TemporaryDirectory() as tmp:
        bed_in, bed_out, unmapped = (Path(tmp) / x for x in ("in.bed", "out.bed", "unmapped.bed"))
        df.select("chrom", (pl.col("pos") - 1).alias("start"), "pos", pl.col("_i").cast(pl.String), pl.lit(0).alias("score"), pl.lit("+").alias("strand")) \
            .write_csv(bed_in, separator="\t", include_header=False)
        subprocess.run(["liftOver", str(bed_in), str(CHAIN_HG19_TO_HG38), str(bed_out), str(unmapped)], check=True)
        lifted = pl.read_csv(bed_out, separator="\t", has_header=False,
                             new_columns=["chrom", "start", "end", "_i", "_score", "_strand"], schema_overrides={"_i": pl.UInt32})
    lifted = lifted.filter(pl.col("chrom").str.contains(r"^chr[0-9XY]+$") & (pl.col("end") - pl.col("start") == 1))
    out = df.drop("chrom", "pos").join(lifted.select("_i", "chrom", pl.col("end").alias("pos"), "_strand"), on="_i", how="inner")
    flip = pl.col("_strand") == "-"
    out = out.with_columns(
        allele1=pl.when(flip).then(pl.col("allele1").replace_strict(comp)).otherwise(pl.col("allele1")),
        allele2=pl.when(flip).then(pl.col("allele2").replace_strict(comp)).otherwise(pl.col("allele2")),
    ).drop("_i", "_strand")
    return out, df.height - out.height


def _write(name: str, variants: pl.DataFrame, external: dict[str, pl.Series], readme: str) -> None:
    out = DATA / "benchmark" / name
    (out / "external_scores").mkdir(parents=True, exist_ok=True)
    assert variants.select(KEY).is_unique().all(), "variant table has duplicate chrom/pos/ref/alt"
    variants = annotate(variants)
    variants.write_parquet(out / "variants.parquet")
    for model, score in external.items():
        assert len(score) == variants.height
        variants.select(KEY).with_columns(score=score.cast(pl.Float64)).write_parquet(out / "external_scores" / f"{model}.parquet")
    n_pos = int(variants["label"].sum())
    readme += (f"\n## Size\n- {variants.height} variants, {n_pos} positives, {variants.height - n_pos} negatives\n"
               f"- External scores ({len(external)}): {', '.join(sorted(external))}\n"
               f"- Generated by: `python -m glm.eval.benchmarks {name}` (src/glm/eval/benchmarks.py)\n")
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"[{name}] {variants.height} variants, {n_pos} positives, {len(external)} external scores -> {out}")


def _traitgym(name: str, tg_dir: str, gpnstar_repo: str, title: str) -> None:
    """TraitGym matched_9. The GPN-Star releases of the same datasets (omim_traitgym / ukb_finemapped_nc_traitgym) have identical variants;
    their predictions/*.parquet align row by row with test.parquet; raw scores are smaller = more pathogenic (LLR direction), negated here.
    Check: after negation, CADD / GPN-MSA / Evo2-7B AUPRC_by_chrom_wavg match the published TraitGym values (CADD.plus.RawScore, *_LLR.minus.score)
    to 4 decimals. Some models have NaNs; they are kept and handled at evaluation."""
    v = pl.read_parquet(RAW / f"hf/songlab__TraitGym/{tg_dir}/test.parquet")
    g = pl.read_parquet(RAW / f"hf/{gpnstar_repo}/test.parquet")
    assert v.select(["chrom", "pos", "ref", "alt", "label"]).equals(g.select(["chrom", "pos", "ref", "alt", "label"]))
    v = v.with_columns(chrom="chr" + pl.col("chrom"))
    _check_ref(v, Genome(str(HG38)))
    external = {p.stem: -pl.read_parquet(p)["score"] for p in sorted((RAW / f"hf/{gpnstar_repo}/predictions").glob("*.parquet"))}
    readme = (f"# {name}\n\n{title}\n\n- Variants: `raw/hf/songlab__TraitGym/{tg_dir}/test.parquet` (= `{gpnstar_repo}/test.parquet`)\n"
              f"- External scores: `raw/hf/{gpnstar_repo}/predictions/`, row-aligned with variants; raw scores smaller = more pathogenic, negated so larger = more pathogenic; NaN kept\n"
              "- Metric: AUPRC per chromosome, averaged weighted by variant count (TraitGym convention); SE by bootstrap over chromosomes\n")
    _write(name, v, external, readme)


def build_traitgym_mendelian_v1():
    _traitgym("traitgym_mendelian_v1", "mendelian_traits_matched_9", "songlab__omim_traitgym",
              "TraitGym Mendelian (OMIM non-coding pathogenic variants, 9 matched negatives per positive)")


def build_traitgym_complex_v1():
    _traitgym("traitgym_complex_v1", "complex_traits_matched_9", "songlab__ukb_finemapped_nc_traitgym",
              "TraitGym complex traits (UKB fine-mapped non-coding PIP>0.9 positives, 9 matched negatives each)")


def _arsenal_released(path: Path, key_cols: list[str]) -> pl.DataFrame:
    """DART-Eval per-variant scores released by the ARSENAL authors: allele*_scores = sum of log-likelihoods over the 350 bp window (variant masked); their difference is the single-site LLR."""
    return pl.read_csv(path, separator="\t", columns=key_cols + ["allele1_scores", "allele2_scores"], infer_schema_length=0) \
        .with_columns(pl.col(key_cols[1]).cast(pl.Int64), pl.col("allele1_scores", "allele2_scores").cast(pl.Float64))


def build_dart_african_caqtl_v1():
    """DART-Eval task 5 African caQTL. Keep IsUsed & in_peaks (ARSENAL/DART-Eval convention); label = significant caQTL.
    beta is the effect of allele2 relative to allele1 (DART-Eval correlates allele2_scores - allele1_scores with beta)."""
    raw = pl.read_csv(RAW / "dart_eval_task5/Afr.CaQTLS.tsv", separator="\t", infer_schema_length=100000)
    raw = raw.filter(pl.col("IsUsed") & pl.col("in_peaks")).rename({"chr_hg38": "chrom", "pos_hg38": "pos"})
    ars = _arsenal_released(RAW / "arsenal_v3_synapse/ARSENAL/dart_eval_task_5/african.tsv", ["chr_hg38", "pos_hg38", "allele1", "allele2"]) \
        .rename({"chr_hg38": "chrom", "pos_hg38": "pos"})
    raw = raw.join(ars, on=["chrom", "pos", "allele1", "allele2"], how="left", validate="1:1")
    df, n_drop = _orient_by_reference(raw, Genome(str(HG38)), effect_allele="allele2")
    df = df.with_columns(
        effect=pl.col("beta") * pl.col("_sign"),
        _arsenal=(pl.col("allele2_scores") - pl.col("allele1_scores")) * pl.col("_sign"),
        _chrombpnet=pl.col("pred.chrombpnet.encsr000emt.variantscore.logfc") * pl.col("_sign"),
        label=pl.col("label").cast(pl.Boolean),
    )
    v = df.select(KEY + ["label", "effect", "snp_id", "dbsnp_rsid", "pval", "se", "distance"])
    external = {"ARSENAL_released": df["_arsenal"], "ChromBPNet_GM12878": df["_chrombpnet"]}
    readme = ("# dart_african_caqtl_v1\n\nDART-Eval task 5: African LCL caQTL (Synapse syn60756043 `Afr.CaQTLS.tsv`).\n\n"
              "- Filter: IsUsed & in_peaks (ARSENAL/DART-Eval convention); label = significant caQTL\n"
              "- allele1/allele2 oriented to ref/alt with hg38; `effect` = beta of alt relative to ref (source beta is allele2 relative to allele1)\n"
              f"- Variants where neither allele is the hg38 ref were dropped: {n_drop}\n"
              "- Metrics: Pearson/Spearman of signed LLR vs effect on positives (ARSENAL reports Pearson 0.150); AUPRC/AUROC of |LLR| for positives vs negatives\n"
              "- External scores: ARSENAL_released (authors' per-variant scores, LLR alt-ref, GRCh38 no-alt genome); "
              "ChromBPNet_GM12878 (ENCSR000EMT logFC included in the table, supervised reference)\n")
    _write("dart_african_caqtl_v1", v, external, readme)


def build_dart_yoruba_dsqtl_v1():
    """DART-Eval task 5 Yoruba LCL dsQTL. Keep var.isused; label = var.label==1.
    Note: source coordinates are hg19 (UCSC spot check: 30/30 match hg19, only about half match hg38 by chance); lifted over to hg38 here.
    The ARSENAL authors' scores correlate 0.9999 per variant with our hg38 scores, so DART-Eval used the hg19 reference for this task. obs.estimate is the effect of allele1 relative to allele2 (DART-Eval correlates allele1_scores - allele2_scores with it)."""
    raw = pl.read_csv(RAW / "dart_eval_task5/yoruban.dsqtls.benchmarking.tsv", separator="\t", infer_schema_length=100000)
    raw = raw.filter(pl.col("var.isused")).rename({"var.chrom": "chrom", "var.pos": "pos", "var.allele1": "allele1", "var.allele2": "allele2"})
    ars = _arsenal_released(RAW / "arsenal_v3_synapse/ARSENAL/dart_eval_task_5/yoruban.tsv", ["var.chrom", "var.pos", "var.allele1", "var.allele2"]) \
        .rename({"var.chrom": "chrom", "var.pos": "pos", "var.allele1": "allele1", "var.allele2": "allele2"})
    raw = raw.join(ars, on=["chrom", "pos", "allele1", "allele2"], how="left", validate="1:1")
    raw, n_unlifted = _liftover_hg19_to_hg38(raw)
    df, n_drop = _orient_by_reference(raw, Genome(str(HG38)), effect_allele="allele1")
    df = df.with_columns(
        effect=pl.col("obs.estimate") * pl.col("_sign"),
        _arsenal=(pl.col("allele1_scores") - pl.col("allele2_scores")) * pl.col("_sign"),
        _chrombpnet=pl.col("pred.chrombpnet.encsr000emt.varscore.logfc") * pl.col("_sign"),
        label=pl.col("var.label") == 1,
    )
    v = df.select(KEY + ["label", "effect", pl.col("var.rsid").alias("rsid"), "chrom_hg19", "pos_hg19"])
    external = {"ARSENAL_released": df["_arsenal"], "ChromBPNet_GM12878": df["_chrombpnet"]}
    readme = ("# dart_yoruba_dsqtl_v1\n\nDART-Eval task 5: Yoruba LCL dsQTL (Synapse syn60756039 `yoruban.dsqtls.benchmarking.tsv`).\n\n"
              "- **Source coordinates are hg19** (not labeled in column names; UCSC spot check 30/30 match hg19). Converted to hg38 with UCSC liftOver (hg19ToHg38); "
              "original coordinates kept in chrom_hg19/pos_hg19\n"
              f"- Dropped for failed liftOver or non-main chromosome: {n_unlifted}; dropped after liftOver because neither allele is the hg38 ref: {n_drop}\n"
              "- Filter: var.isused; label = var.label==1 (significant dsQTL), negatives var.label==-1\n"
              "- allele1/allele2 oriented to ref/alt with hg38; `effect` = obs.estimate of alt relative to ref (source is allele1 relative to allele2)\n"
              "- Metrics: Pearson/Spearman of signed LLR vs effect on positives (ARSENAL reports Pearson 0.390); "
              "AUPRC/AUROC of |LLR| for positives vs negatives\n"
              "- External scores: ARSENAL_released (authors' per-variant scores computed on hg19; per-variant correlation 0.9999 with our lifted-over scores); "
              "ChromBPNet_GM12878 (logFC included in the table, supervised reference; sign assumed to match obs.estimate, recheck if the correlation is negative)\n")
    _write("dart_yoruba_dsqtl_v1", v, external, readme)


# Kircher et al. 2019 (Nat Commun 10:3583) saturation mutagenesis MPRA: one primary experiment per element (fixed in advance); cell lines from about.md in the authors' data portal
MPRA_CANONICAL = {  # element -> (primary experiment, cell line, species)
    "BCL11A": ("BCL11A", "HEL 92.1.7", "human"), "F9": ("F9", "HepG2", "human"), "FOXE1": ("FOXE1", "HeLa", "human"),
    "GP1BB": ("GP1BA", "HEL 92.1.7", "human"), "HBB": ("HBB", "HEL 92.1.7", "human"), "HBG1": ("HBG1", "HEL 92.1.7", "human"),
    "HNF4A": ("HNF4A", "HEK293T", "human"), "IRF4": ("IRF4", "SK-MEL-28", "human"), "IRF6": ("IRF6", "HaCaT", "human"),
    "LDLR": ("LDLR", "HepG2", "human"), "MSMB": ("MSMB", "HEK293T", "human"), "MYCrs11986220": ("MYCrs11986220", "LNCaP", "human"),
    "MYCrs6983267": ("MYCrs6983267", "HEK293T", "human"), "PKLR": ("PKLR-48h", "K562", "human"), "RET": ("RET", "Neuro-2a", "mouse"),
    "SORT1": ("SORT1", "HepG2", "human"), "TCF7L2": ("TCF7L2", "MIN6", "mouse"), "TERT": ("TERT-HEK", "HEK293T", "human"),
    "UC88": ("UC88", "Neuro-2a", "mouse"), "ZFAND3": ("ZFAND3", "MIN6", "mouse"), "ZRS": ("ZRSh-13", "NIH/3T3", "mouse"),
}
MPRA_REPLICATE = {"LDLR": "LDLR.2", "SORT1": "SORT1.2"}  # independently built second library (authors call it a replicate), used for the reproducibility ceiling
# ENCODE biosamples for C1 (cell-type conditioning): exact = same cell line; proxy = closest substitute; none for mouse cell lines
MPRA_BIOSAMPLE = {"HepG2": ("ENCSR399UGX", "exact"), "HeLa": ("ENCSR642OII", "exact"), "K562": ("ENCSR913HQX", "exact"),
                  "HEK293T": ("ENCSR815PML", "exact"), "LNCaP": ("ENCSR941SRR", "exact"), "SK-MEL-28": ("ENCSR765VUX", "proxy"),
                  "HaCaT": ("ENCSR173MJK", "proxy"), "HEL 92.1.7": ("ENCSR913HQX", "proxy")}


def build_mpra_kircher_v1():
    """Kircher 2019 saturation mutagenesis MPRA (21 elements, GRCh38, SNVs only). One primary experiment per element (MPRA_CANONICAL; TERT uses HEK293T, PKLR the authors' 48 h).
    label = authors' significance threshold pValue < 1e-5; effect = log2 expression effect (Coefficient, alt relative to ref)."""
    raw = RAW / "kircher2019_mpra"
    d = pl.read_csv(raw / "elements.tsv.gz", separator="\t", null_values="NA", schema_overrides={"Chrom": pl.String})
    d = d.filter((pl.col("Release") == "GRCh38") & pl.col("Alt").is_in(["A", "C", "G", "T"]))
    exp2el = {e: el for el, (e, _, _) in MPRA_CANONICAL.items()}
    assert set(exp2el) <= set(d["Element"].unique()), set(exp2el) - set(d["Element"].unique())
    v = d.filter(pl.col("Element").is_in(list(exp2el))).select(
        ("chr" + pl.col("Chrom")).alias("chrom"), pl.col("Pos").alias("pos"), pl.col("Ref").alias("ref"), pl.col("Alt").alias("alt"),
        (pl.col("pValue") < 1e-5).alias("label"), pl.col("Coefficient").alias("effect"), pl.col("pValue").alias("pvalue"),
        pl.col("Barcodes").alias("barcodes"), pl.col("Element").alias("experiment"))
    v = v.with_columns(element=pl.col("experiment").replace_strict(exp2el),
                       cell_line=pl.col("experiment").replace_strict({e: MPRA_CANONICAL[el][1] for e, el in exp2el.items()}),
                       cell_species=pl.col("experiment").replace_strict({e: MPRA_CANONICAL[el][2] for e, el in exp2el.items()}))
    v = v.with_columns(bios_annotation=pl.col("cell_line").replace_strict({k: a for k, (a, _) in MPRA_BIOSAMPLE.items()}, default=None),
                       bios_match=pl.col("cell_line").replace_strict({k: m for k, (_, m) in MPRA_BIOSAMPLE.items()}, default="none"))
    rep = d.filter(pl.col("Element").is_in(list(MPRA_REPLICATE.values()))).select(
        ("chr" + pl.col("Chrom")).alias("chrom"), pl.col("Pos").alias("pos"), pl.col("Ref").alias("ref"), pl.col("Alt").alias("alt"),
        pl.col("Coefficient").alias("effect_rep"))
    v = v.join(rep, on=KEY, how="left").sort("chrom", "pos", "alt")
    # element-level cCRE: the cCRE overlapping the tested interval most (MPRA tests the whole element, so all variants use its node features; null if none)
    cc = pl.read_csv(RAW / "screen_v4_hg38/GRCh38-cCREs.bed", separator="\t", has_header=False,
                     new_columns=["chrom", "start", "end", "rdhs_id", "ccre_id", "ccre_class"])
    span = v.group_by("experiment").agg(pl.col("chrom").first(), (pl.col("pos").min() - 1).alias("s"), pl.col("pos").max().alias("e"))
    best = {}
    for r in span.iter_rows(named=True):
        ov = cc.filter((pl.col("chrom") == r["chrom"]) & (pl.col("end") > r["s"]) & (pl.col("start") < r["e"])).with_columns(
            (pl.min_horizontal("end", pl.lit(r["e"])) - pl.max_horizontal("start", pl.lit(r["s"]))).alias("ov")).sort("ov", descending=True)
        best[r["experiment"]] = ov["ccre_id"][0] if ov.height else None
    v = v.with_columns(element_ccre_id=pl.col("experiment").replace_strict(best, return_dtype=pl.String))
    _check_ref(v, Genome(str(HG38)))
    n_el = v["element"].n_unique()
    per = v.group_by("element").agg(pl.len().alias("n"), pl.col("label").sum().alias("n_sig")).sort("element")
    reps = "; ".join(f"{el}: Pearson {v.filter(pl.col('element') == el).select(pl.corr('effect', 'effect_rep')).item():.3f}" for el in MPRA_REPLICATE)
    readme = ("# mpra_kircher_v1\n\n"
              "Kircher et al. 2019 (Nat Commun 10:3583) saturation mutagenesis MPRA, 21 regulatory elements (20 disease-associated promoters / enhancers + the ultraconserved enhancer UC88). "
              "Source `data/raw/kircher2019_mpra` (data/elements.tsv.gz from github kircherlab/MPRA_SaturationMutagenesis, GRCh38 rows).\n\n"
              "- SNVs only (1 bp deletions removed); one primary experiment per element (MPRA_CANONICAL in `src/glm/eval/benchmarks.py`, fixed in advance): TERT uses HEK293T (3 glioma lines also exist), "
              "PKLR the authors' 48 h, LDLR / SORT1 the first library, ZRS uses ZRSh-13\n"
              "- label = authors' significance threshold pValue < 1e-5; effect = log2 expression effect (Coefficient, alt relative to ref); experiment / element / cell_line / cell_species\n"
              f"- Reproducibility ceiling (correlation of effect_rep from an independently built second library with effect): {reps}\n"
              "- For capacity checks only (not production scoring): bios_annotation / bios_match (exact = ENCODE has the same line: HepG2, HeLa-S3, K562, HEK293T, LNCaP; proxy = SK-MEL-28 for SK-MEL-5, "
              "keratinocyte for HaCaT, K562 for HEL 92.1.7; none = mouse lines Neuro-2a / MIN6 / NIH3T3). MPRA is a plasmid reporter, "
              "so the element's endogenous chromatin state is only a proxy for the cell line's TF environment\n"
              "- element_ccre_id: the cCRE overlapping the tested interval most (metadata, diagnostics only; production scoring uses the variant's own ccre_id per the unified rule, AGENT.md 3.7)\n"
              "- Metrics (task = mpra): within each experiment, AUROC of |score| for significant vs not, Pearson / Spearman of signed score vs effect (all and significant variants), "
              "then averaged across experiments (SE = between-experiment SD / sqrt(n)); unsigned external scores (CADD, phyloP) AUROC only\n"
              f"- {n_el} elements; variants / significant per element: " + ", ".join(f"{r['element']} {r['n']}/{r['n_sig']}" for r in per.iter_rows(named=True)) + "\n")
    _write("mpra_kircher_v1", v, {}, readme)


BUILDERS = {
    "traitgym_mendelian_v1": build_traitgym_mendelian_v1,
    "traitgym_complex_v1": build_traitgym_complex_v1,
    "dart_african_caqtl_v1": build_dart_african_caqtl_v1,
    "dart_yoruba_dsqtl_v1": build_dart_yoruba_dsqtl_v1,
    "mpra_kircher_v1": build_mpra_kircher_v1,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or BUILDERS:
        BUILDERS[name]()
