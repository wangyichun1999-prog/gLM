"""E172 (seed replicate of E169) vs frozen GPN-Star 200m and vs E169: paired bootstrap (thesis v2, 2026-12-02)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl, stats
R = os.environ.get('GLM_ROOT', '.') + '/res'; D = os.environ.get('GLM_ROOT', '.') + '/data/benchmark'
runs = {'E169': f'{R}/E169_reliable_internal/reliable_eval/step006000', 'E172': f'{R}/E172_reliable_internal_seed2/reliable_eval/step006000'}
rows = []
for bench in ['traitgym_mendelian_v1', 'traitgym_complex_v1', 'dart_yoruba_dsqtl_v1', 'dart_african_caqtl_v1', 'mpra_kircher_v1']:
    v = pl.read_parquet(f'{D}/{bench}/variants.parquet')
    s = {k: pl.read_parquet(f'{p}/{bench}.parquet') for k, p in runs.items()}
    for k in s: assert s[k].select(['chrom', 'pos', 'ref', 'alt']).equals(v.select(['chrom', 'pos', 'ref', 'alt']))
    base = s['E169']['llr_base_cal'].to_numpy(); assert np.allclose(base, s['E172']['llr_base_cal'].to_numpy(), equal_nan=True)
    sc = {'frozen': base, 'E169': s['E169']['llr_new_cal'].to_numpy(), 'E172': s['E172']['llr_new_cal'].to_numpy()}
    y = v['label'].to_numpy().astype(int); phy = v['phylop241'].to_numpy()
    for st, m in [('all', np.ones(len(v), bool)), ('nonconserved', np.isfinite(phy) & (phy < 2.27))]:
        if bench.startswith('traitgym'):
            g = v['match_group'].to_numpy()[m]
            for order in (['frozen', 'E169', 'E172'], ['E169', 'E172']):
                b = stats.boot(stats.ap, y[m], {k: -sc[k][m] for k in order}, groups=g)
                for k in order[1:]:
                    rows.append(dict(bench=bench, stratum=st, metric='AP', vs=order[0], run=k, est=b['est'][k], base=b['est'][order[0]], diff=b['diff'][k], lo=b['diff_ci'][k][0], hi=b['diff_ci'][k][1], n=int(m.sum()), npos=int(y[m].sum())))
        elif bench.startswith('dart'):
            e = v['effect'].to_numpy(); pm = m & (y == 1) & np.isfinite(e)
            for order in (['frozen', 'E169', 'E172'], ['E169', 'E172']):
                b = stats.boot_pearson({k: sc[k][pm] for k in order}, e[pm])
                for k in order[1:]:
                    rows.append(dict(bench=bench, stratum=st, metric='r_pos', vs=order[0], run=k, est=b['est'][k], base=b['est'][order[0]], diff=b['diff'][k], lo=b['diff_ci'][k][0], hi=b['diff_ci'][k][1], n=int(pm.sum()), npos=int(pm.sum())))
        else:
            el = v['element'].to_numpy()[m]
            for order in (['frozen', 'E169', 'E172'], ['E169', 'E172']):
                b = stats.boot_mpra(y[m], {k: np.abs(sc[k][m]) for k in order}, el)
                for k in order[1:]:
                    rows.append(dict(bench=bench, stratum=st, metric='AUROC_within_element_absLLR', vs=order[0], run=k, est=b['est'][k], base=b['est'][order[0]], diff=b['diff'][k], lo=b['diff_ci'][k][0], hi=b['diff_ci'][k][1], n=int(m.sum()), npos=int(y[m].sum())))
out = pl.DataFrame(rows)
out.write_csv('deliverables/thesis_v2/tables/fig7D_E172_seed_replicate.tsv', separator='\t')
with pl.Config(tbl_rows=60, tbl_cols=12, fmt_float='mixed'): print(out.with_columns(pl.col(['est', 'base', 'diff', 'lo', 'hi']).round(4)))
