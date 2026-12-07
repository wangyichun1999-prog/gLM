"""Thesis Fig 7B (2026-12-02): forgetting of the GPN-Star base head when GPN-Star-M447-25m is fine-tuned (G2 runs).
Score = base-head calibrated LLR (llr_cal) of each fine-tuned checkpoint; disease uses -llr_cal. Reference = the original
GPN-Star-M447-25m llr_cal from the E114/E125 pipeline (same variants, same calibration table). Paired cluster bootstrap over
TraitGym match groups (stats.py, B=1000). Reads only existing score parquets. Output tables/fig7B_forgetting.tsv.
Runs: E127 = fine-tune with the original GPN-Star objective only (molecular loss weight 0; lr 3e-5; 16 conserved windows/step);
E124 = + molecular head loss on cCRE windows (lr 3e-5); E126 = E124 design + site-level DNase/footprint targets + 1 kb context,
lr 1e-5 (step 8,000 of E126 = same number of molecular samples as E124 step 4,000).
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats  # noqa: E402
import style  # noqa: E402
from glm.eval.metrics import by_chrom_weighted  # noqa: E402

R = os.environ.get('GLM_ROOT', '.') + '/res'
D = os.environ.get('GLM_ROOT', '.') + '/data/benchmark'
K = ['chrom', 'pos', 'ref', 'alt']
RUNS = {  # display -> (run id, eval folder, column prefix)
    'GPN-Star M447 (original)': ('GPN-Star-M447-25m', f'{R}/E114_unified_rule_U1/E109_ep090', 'E109_ep090_U1.'),
    'Original objective only, 4k steps': ('E127 step 4000', f'{R}/E127_starmol_staronly/eval/step004000_nocalib', 'E127_starmol_staronly@4000.'),
    '+ molecular loss, 4k steps': ('E124 step 4000', f'{R}/E124_starmol_g2/eval/step004000', 'E124_starmol_g2@4000.'),
    '+ molecular loss, 8k steps': ('E124 step 8000', f'{R}/E124_starmol_g2/eval/step008000', 'E124_starmol_g2@8000.'),
    '+ site targets, 1 kb, lower lr, 4k': ('E126 step 4000', f'{R}/E126_starmol_site_ctx/eval/step004000', 'E126_starmol_site_ctx@4000.'),
    '+ site targets, 1 kb, lower lr, 8k': ('E126 step 8000', f'{R}/E126_starmol_site_ctx/eval/step008000', 'E126_starmol_site_ctx@8000.'),
}


def main():
    rows = []
    for bench in ['traitgym_mendelian_v1', 'traitgym_complex_v1']:
        v = pl.read_parquet(f'{D}/{bench}/variants.parquet')
        y = v['label'].to_numpy().astype(bool)
        grp = v['match_group'].to_numpy()
        chrom = v['chrom'].to_numpy()
        p241 = v['phylop241'].to_numpy().astype(float)
        S = {}
        for name, (rid, d, pre) in RUNS.items():
            s = pl.read_parquet(f'{d}/benchmark/{bench}/scores.parquet')
            assert s.select(K).equals(v.select(K)), (name, bench)
            x = -s[pre + 'llr_cal'].to_numpy().astype(float)
            assert np.isfinite(x).all(), (name, bench)
            S[name] = x
        for subset, msk in [('all', np.ones(len(y), bool)), ('nonconserved', np.isfinite(p241) & (p241 < 2.27)),
                            ('conserved', np.isfinite(p241) & (p241 >= 2.27))]:
            res = stats.boot(stats.ap, y[msk], {k: x[msk] for k, x in S.items()}, groups=grp[msk])
            for k in S:
                rows.append({'bench': bench, 'subset': subset, 'model': k, 'run': RUNS[k][0], 'metric': 'AP (-llr_cal)',
                             'value': res['est'][k], 'ci_lo': res['ci'][k][0], 'ci_hi': res['ci'][k][1],
                             'diff_vs_original': res['diff'][k], 'diff_ci_lo': res['diff_ci'][k][0], 'diff_ci_hi': res['diff_ci'][k][1],
                             'AP_by_chrom_wavg': by_chrom_weighted('AUPRC', y, S[k], chrom)[0] if subset == 'all' else np.nan,
                             'n': int(msk.sum()), 'npos': int(y[msk].sum()), 'n_match_groups': int(len(np.unique(grp[msk]))),
                             'source': f'{RUNS[k][1]}/benchmark/{bench}/scores.parquet'})
            print(bench, subset, {k: (round(res['est'][k], 4), round(res['diff'][k], 4), tuple(round(z, 4) for z in res['diff_ci'][k])) for k in S}, flush=True)
    out = pl.DataFrame(rows)
    out.write_csv(style.TAB_DIR / 'fig7B_forgetting.tsv', separator='\t')
    print('wrote', out.height)


if __name__ == '__main__':
    main()
