"""Unified metrics. All functions take numpy arrays; scores are already oriented (see SCORE_TRANSFORMS).

- Disease/trait (TraitGym): AUPRC/AUROC per chromosome, averaged weighted by n; SE = std over 1000 bootstraps of chromosome rows
  (matches TraitGym get_metric_by_block_weighted_average; point estimates identical, SE differs slightly by RNG).
  For strata with few positives, pooled AUPRC with SE from bootstrap resampling positives and negatives separately.
- QTL (DART-Eval): Pearson/Spearman of signed score vs effect on positives; AUPRC/AUROC of |score| for positives vs negatives.
"""
import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from glm.eval.annotate import PHYLOP_CONSERVED

BENCH_TASK = {  # benchmark -> task type
    "traitgym_mendelian_v1": "disease",
    "traitgym_complex_v1": "disease",
    "dart_african_caqtl_v1": "qtl",
    "dart_yoruba_dsqtl_v1": "qtl",
    "mpra_kircher_v1": "mpra",
}
TEST_CHROMS = {"chr5", "chr10", "chr14", "chr18", "chr20", "chr22"}
METRIC_FN = {"AUPRC": average_precision_score, "AUROC": roc_auc_score}

# LLR = log p(alt) - log p(ref). Disease: -LLR (less likely alt = more pathogenic) and |LLR|; QTL: signed LLR
SCORE_TRANSFORMS = {
    "disease": {"minus_llr": lambda x: -x, "abs_llr": np.abs},
    "qtl": {"llr": lambda x: x},
    "mpra": {"llr": lambda x: x},
}


def by_chrom_weighted(metric: str, label, score, chrom, n_boot=1000, seed=0):
    fn = METRIC_FN[metric]
    chroms = np.unique(chrom)
    n = np.array([(chrom == c).sum() for c in chroms])
    vals = np.empty(len(chroms))
    for i, c in enumerate(chroms):
        m = chrom == c
        assert 0 < label[m].sum() < m.sum(), f"{c} has only one label class, cannot compute {metric}"
        vals[i] = fn(label[m], score[m])
    point = (vals * n).sum() / n.sum()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, len(chroms), len(chroms))
        boots.append((vals[k] * n[k]).sum() / n[k].sum())
    return point, float(np.std(boots, ddof=1))


def pooled(metric: str, label, score, n_boot=100, seed=0):
    fn = METRIC_FN[metric]
    point = fn(label, score)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(label), np.flatnonzero(~label)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(fn(label[idx], score[idx]))
    return point, float(np.std(boots, ddof=1))


def correlation(kind: str, x, y, n_boot=1000, seed=0):
    fn = {"Pearson": lambda a, b: pearsonr(a, b)[0], "Spearman": lambda a, b: spearmanr(a, b)[0]}[kind]
    point = fn(x, y)
    rng = np.random.default_rng(seed)
    boots = [fn(x[k], y[k]) for k in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    return float(point), float(np.std(boots, ddof=1))


def strata(v: pl.DataFrame) -> dict[str, np.ndarray]:
    """Stratum labels: column name -> stratum (string) of each variant."""
    p = v["phylop241"].to_numpy()
    bins = np.select([np.isnan(p), p < 0, p < 1, p < PHYLOP_CONSERVED], ["NA", "<0", "0-1", "1-2.27"], ">=2.27")
    fp = v["in_footprint"].to_numpy()
    out = {
        "conservation": np.where(np.isnan(p), "NA", np.where(p >= PHYLOP_CONSERVED, "conserved", "nonconserved")),
        "phylop241_bin": bins,
        "footprint": np.where(fp, "in_footprint", "no_footprint"),
        "footprint_x_conservation": np.where(fp & (p < PHYLOP_CONSERVED), "footprint_nonconserved",
                                             np.where(fp, "footprint_conserved", "no_footprint")),
        "ccre_class": v["ccre_class"].to_numpy(),
        "in_ccre": np.where(v["ccre_class"].to_numpy() == "none", "no_ccre", "in_ccre"),
        "test_chrom": np.where(np.isin(v["chrom"].to_numpy(), list(TEST_CHROMS)), "test_chrom", "other_chrom"),
    }
    if "consequence" in v.columns:
        out["consequence"] = v["consequence"].to_numpy()
    return out


def evaluate(v: pl.DataFrame, task: str, model: str, transform: str, score: np.ndarray) -> list[dict]:
    """task: "disease", "qtl" or "mpra". Returns long-format rows: model, transform, stratum_col, stratum, metric, value, se, n, n_pos."""
    label = v["label"].to_numpy().astype(bool)
    rows = []

    def add(col, s, metric, value, se, mask):
        rows.append(dict(model=model, transform=transform, stratum_col=col, stratum=s, metric=metric,
                         value=float(value), se=float(se), n=int(mask.sum()), n_pos=int(label[mask].sum())))

    allm = np.ones(len(label), bool)
    if task == "disease":
        chrom = v["chrom"].to_numpy()
        for metric in ("AUPRC", "AUROC"):
            add("all", "all", f"{metric}_by_chrom_wavg", *by_chrom_weighted(metric, label, score, chrom), allm)
            add("all", "all", metric, *pooled(metric, label, score), allm)
        for col, lab in strata(v).items():
            for s in np.unique(lab):
                m = lab == s
                if 0 < label[m].sum() < m.sum():
                    add(col, s, "AUPRC", *pooled("AUPRC", label[m], score[m]), m)
    elif task == "qtl":
        eff = v["effect"].to_numpy()
        for kind in ("Pearson", "Spearman"):
            add("all", "all", f"{kind}_pos", *correlation(kind, score[label], eff[label]), label)
        for metric in ("AUPRC", "AUROC"):
            add("all", "all", f"{metric}_abs", *pooled(metric, label, np.abs(score)), allm)
        for col, lab in strata(v).items():
            for s in np.unique(lab):
                m = (lab == s) & label
                if m.sum() >= 20:
                    add(col, s, "Pearson_pos", *correlation("Pearson", score[m], eff[m]), m)
    elif task == "mpra":  # saturation MPRA: compute within each experiment, then average (SE = between-experiment std / sqrt(n))
        eff, exp = v["effect"].to_numpy(), v["experiment"].to_numpy()
        cons = strata(v)["conservation"]
        per: dict[str, list[float]] = {}

        def put(metric, e, value, m):
            per.setdefault(metric, []).append(value)
            add("experiment", e, metric, value, np.nan, m)
        for e in np.unique(exp):
            m = exp == e
            put("AUROC_abs", e, roc_auc_score(label[m], np.abs(score[m])), m)
            put("Pearson", e, pearsonr(score[m], eff[m])[0], m)
            put("Spearman", e, spearmanr(score[m], eff[m])[0], m)
            put("Pearson_sig", e, pearsonr(score[m & label], eff[m & label])[0] if (m & label).sum() >= 10 else np.nan, m & label)
            for c in ("conserved", "nonconserved"):  # stratify by site conservation within experiment; both need >= 10
                mc = m & (cons == c)
                if label[mc].sum() >= 10 and (~label[mc]).sum() >= 10:
                    put(f"AUROC_abs_{c}", e, roc_auc_score(label[mc], np.abs(score[mc])), mc)
        for metric, vals in per.items():
            x = np.array(vals, float)
            x = x[np.isfinite(x)]
            add("all", "all", f"{metric}_mean", x.mean(), x.std(ddof=1) / np.sqrt(len(x)), allm)
            rows[-1]["n"] = len(x)  # number of experiments averaged
    else:
        raise ValueError(task)
    return rows
