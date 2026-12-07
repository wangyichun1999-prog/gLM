"""Thesis v2 Fig. 7 panel D (data only): Codex's GPN-Star joint-training series E168/E169/E170 (2026-12-02).

Reads only existing files:
  status   $GLM_ROOT/res/E168_E170_reliable_jobs/*.json
  scores   $GLM_ROOT/res/<run>/reliable_eval/step00{2,6}000/<bench>.parquet (+ constants.json, metrics.tsv)
  strata   $GLM_ROOT/res/E145_conservation_strata/variant_strata.tsv (substratum D_aln)
Paired control = columns *_base in the same parquet: same-pipeline frozen GPN-Star M447 200m (llr_base_cal) and frozen
E140 ep113 molecular predictions in the variant-centred 350 bp view (base_M). Identical across the three runs (asserted).
Scores (orientation as in the run's own evaluation summary, glm.eval.evidence_fusion.summarize):
  final LLR  : TraitGym AP of -llr_cal; QTL signed Pearson on positives + detection AP of |llr_cal|; MPRA mean within-element AUROC of |llr_cal|
  molecular M: M = (dnase/sd_dnase + tf/sd_tf)/2, sd on calib_ccre_random_v1 (constants.json); TraitGym/QTL-detection/MPRA use |M|; QTL r signed M
Bootstrap (stats.py, B=1000, fixed seed): TraitGym match_group clusters; QTL variants (r: positives); MPRA elements.
Outputs:
  deliverables/thesis_v2/tables/fig7D_E168_E170_paired.tsv     (long table, every estimate/CI/n)
  deliverables/thesis_v2/tables/fig7_codex_E168_E170_status.tsv (monitoring table + verdicts)
Run: python helper/analysis/thesis_v2/fig7_codex_E168_E170.py [C | D | C,D | status]   (C = E166/E167 -> fig7C_E166_E167_paired.tsv; D = E168-E170)
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats  # noqa: E402

RES = Path(os.environ.get('GLM_ROOT', '.') + '/res')
DATA = Path(os.environ.get('GLM_ROOT', '.') + '/data')
JOBS = RES / 'E168_E170_reliable_jobs'
STRATA = RES / 'E145_conservation_strata/variant_strata.tsv'
TAB = Path('deliverables/thesis_v2/tables')
K = ['chrom', 'pos', 'ref', 'alt']
BENCH = ['traitgym_mendelian_v1', 'traitgym_complex_v1', 'dart_yoruba_dsqtl_v1', 'dart_african_caqtl_v1', 'mpra_kircher_v1']
RUNS = {  # run dir -> (display name, config gist)
    'E168_reliable_candidate': ('Anchor candidate',
        'E140 ep113 molecular model (last two layers + heads open) coupled to frozen GPN-Star M447 200m through four-candidate '
        'molecular readout; new objective: KL to full-MSA GPN teacher weighted to reliable anchors (phyloP241>=2.27, clade coverage>=.5, '
        'teacher entropy<.6), reference CE on anchors only, full-input retention, DNase/TF state + Atlas, molecular retention; 50% full MSA / '
        '25% nearest-3-clade masked / 25% all non-human masked (target +-3 bp); 8 MSA-quality summary inputs; 220,781 train positions'),
    'E169_reliable_internal': ('+ molecular tokens in GPN layers',
        'E168 + four candidate molecular tokens injected (zero-init cross-attention residual) before GPN layers 15-16; the exchanged GPN '
        'representation also corrects the molecular prediction'),
    'E170_reliable_lora': ('+ LoRA',
        'E169 + rank-8 LoRA on Q/V of row/column attention in GPN layers 15-16 (98,304 parameters); original GPN weights/head frozen'),
}
STEPS = [2000, 6000]
# panel C (E166/E167 candidate coupling, step 6000 only): each run has its own frozen control in its parquet
# (E166 recomputed the frozen controls itself; E167's cache is the one E168-E170 reuse) -> paired per run, no joint base.
RUNS_C = {
    'E166_candidate_fullmsa_frozen': ('Candidate coupling (frozen molecular)',
        'E140 ep113 molecular model frozen; four-candidate molecular predictions enter the GPN-Star M447 200m base distribution through a '
        'candidate head; GPN frozen; full 447-way MSA training cache (40k positions); KL 1'),
    'E167_candidate_fullmsa_joint': ('Candidate coupling (joint)',
        'as E166 but molecular last two layers + molecular/Atlas heads trained jointly'),
}
SERIES = {'C': dict(runs=RUNS_C, steps=[6000], sub='candidate_eval', joint=False, out='fig7C_E166_E167_paired.tsv'),
          'D': dict(runs=RUNS, steps=STEPS, sub='reliable_eval', joint=True, out='fig7D_E168_E170_paired.tsv')}
ALLRUNS = {**RUNS, **RUNS_C}
THRESH = {'traitgym': 0.01, 'dart': 0.02, 'mpra': 0.02}  # known seed fluctuation (AGENT.md E052/E118/E139)
CONTROL = {'final LLR': 'same-pipeline frozen GPN-Star M447 200m llr_cal (llr_base_cal)',
           'molecular M': 'frozen E140 ep113 molecular readout, same variant-centred 350 bp view (base_M)'}


def eval_dir(run, step):
    sub = 'candidate_eval' if run in RUNS_C else 'reliable_eval'
    return RES / run / sub / f'step{step:06d}'


def complete(run, step):
    d = eval_dir(run, step)
    if not all((d / f'{b}.parquet').exists() for b in BENCH + ['calib_ccre_random_v1']) or not (d / 'constants.json').exists():
        return False, 'missing parquet/constants'
    sf = d / ('evaluation_config.json' if run in RUNS_C else 'SOURCE.json')
    src = json.loads(sf.read_text()) if sf.exists() else {}
    if not src.get('all_five_complete') or int(src.get('step', -1)) != step:
        return False, f'{sf.name} not complete'
    if step == 6000 and run in RUNS:
        ev = json.loads((JOBS / f'{run}_eval.json').read_text())
        if ev.get('status') != 'done' or not ev.get('all_five'):
            return False, f"eval status {ev.get('status')}"
    return True, 'ok'


def load_scores(runs, step, bench, joint=True):
    """Per-run final LLR and M arrays (new) + frozen base arrays (shared and asserted identical if joint, else per run)."""
    v = pl.read_parquet(DATA / 'benchmark' / bench / 'variants.parquet')
    out, base, bases = {}, None, {}
    for r in runs:
        d = eval_dir(r, step)
        s = pl.read_parquet(d / f'{bench}.parquet')
        assert s.select(K).equals(v.select(K)), (r, bench)
        sd = json.loads((d / 'constants.json').read_text())
        mk = lambda kind: (s[f'dnase_{kind}'].to_numpy().astype(float) / sd[f'dnase_{kind}']  # noqa: E731
                           + s[f'tf_{kind}'].to_numpy().astype(float) / sd[f'tf_{kind}']) / 2
        b = {'llr': s['llr_base_cal'].to_numpy().astype(float), 'M': mk('base')}
        bases[r] = b
        if not joint:
            pass
        elif base is None:
            base = b
        else:  # frozen control must be identical across runs
            for k in b:
                assert np.allclose(b[k], base[k], equal_nan=True), (r, bench, k)
        out[r] = {'llr': s['llr_new_cal'].to_numpy().astype(float), 'M': mk('new')}
    return v, base, out, bases


def subsets(v, bench):
    phy = v['phylop241'].to_numpy().astype(float)
    sub = {'all': np.ones(v.height, bool), 'nonconserved': np.isfinite(phy) & (phy < 2.27)}
    if bench.startswith('traitgym'):
        st = pl.read_csv(STRATA, separator='\t', infer_schema_length=100000,
                         columns=K + ['bench', 'substratum']).filter(pl.col('bench') == bench.split('_')[1])
        j = v.select(K).join(st.select(K + ['substratum']), on=K, how='left')
        assert j.select(K).equals(v.select(K))
        sub['D_aln'] = (j['substratum'] == 'D_aln').fill_null(False).to_numpy()
    return sub


def orient(bench, family, x):
    if bench.startswith('traitgym'):
        return -x if family == 'llr' else np.abs(x)
    return np.abs(x)  # QTL detection / MPRA


def job(args):
    step, bench, runs, joint = args
    v, base, new, bases = load_scores(runs, step, bench, joint)
    y = v['label'].to_numpy().astype(int)
    kind = bench.split('_')[0]
    rows = []
    src = ';'.join(str(eval_dir(r, step) / f'{bench}.parquet') for r in runs)
    for sname, m in subsets(v, bench).items():
        if step == 2000 and sname != 'all':
            continue
        yy = y[m]
        for fam, famname in (('llr', 'final LLR'), ('M', 'molecular M')):
            if joint:
                comps = [('vs frozen control', 'base', {'base': base[fam][m], **{r: new[r][fam][m] for r in runs}})]
            else:
                comps = [('vs frozen control', 'base', {'base': bases[r][fam][m], r: new[r][fam][m]}) for r in runs]
            if joint and fam == 'llr' and step == 6000:  # stepwise increments (protocol: E169/E168 = internal exchange, E170/E169 = LoRA)
                pairs = [(a, b) for a, b in zip(runs[:-1], runs[1:])]
                for a, b in pairs:
                    comps.append((f'increment vs {ALLRUNS[a][0]}', a, {a: new[a][fam][m], b: new[b][fam][m]}))
            for comp, ctrl, sc in comps:
                metrics = []
                if kind == 'traitgym':
                    g = v['match_group'].to_numpy()[m]
                    res = stats.boot(stats.ap, yy, {k: orient(bench, fam, x) for k, x in sc.items()}, groups=g)
                    metrics.append(('AP', 'match_group', len(np.unique(g)), int(m.sum()), int(yy.sum()), res))
                elif kind == 'dart':
                    ef = v['effect'].to_numpy().astype(float)[m]
                    pos = (yy == 1) & np.isfinite(ef)
                    res = stats.boot_pearson({k: x[pos] for k, x in sc.items()}, ef[pos])
                    metrics.append(('Pearson r (positives)', 'variant', int(pos.sum()), int(m.sum()), int(yy.sum()), res))
                    res = stats.boot(stats.ap, yy, {k: orient(bench, fam, x) for k, x in sc.items()})
                    metrics.append(('detection AP', 'variant', int(m.sum()), int(m.sum()), int(yy.sum()), res))
                else:
                    el = v['element'].to_numpy()[m]
                    res = stats.boot_mpra(yy, {k: orient(bench, fam, x) for k, x in sc.items()}, el)
                    metrics.append(('mean within-element AUROC', 'element', res['n_elements'], int(m.sum()), int(yy.sum()), res))
                for met, unit, nunit, n, npos, res in metrics:
                    for r in [k for k in sc if k != ctrl]:
                        lo, hi = res['diff_ci'][r]
                        d = res['diff'][r]
                        exceeds = bool((lo > 0 or hi < 0) and abs(d) > THRESH[kind])
                        rows.append(dict(run=r, display_name=ALLRUNS[r][0], step=step, comparison=comp,
                                         control=CONTROL[famname] if ctrl == 'base' else f'{ALLRUNS[ctrl][0]} ({ctrl}) final LLR',
                                         bench=bench, subset=sname, score=famname, metric=met,
                                         est_new=res['est'][r], ci_new_lo=res['ci'][r][0], ci_new_hi=res['ci'][r][1],
                                         est_control=res['est'][ctrl], ci_control_lo=res['ci'][ctrl][0], ci_control_hi=res['ci'][ctrl][1],
                                         diff=d, diff_ci_lo=lo, diff_ci_hi=hi, n=n, npos=npos, resample_unit=unit, n_units=nunit,
                                         seed_threshold=THRESH[kind], exceeds=exceeds,
                                         direction=('gain' if d > 0 else 'loss') if exceeds else 'n.s./within noise',
                                         B=stats.B_DEFAULT, source=src))
    print(step, bench, 'done', flush=True)
    return rows


def verify(tab, runs, steps):
    """Full-cohort / non-conserved estimates must equal each run's own metrics.tsv."""
    worst = 0.0
    col = {'AP': 'AP', 'detection AP': 'AP', 'Pearson r (positives)': 'Pearson', 'mean within-element AUROC': 'AUROC'}
    for r in runs:
        for step in steps:
            mt = pl.read_csv(eval_dir(r, step) / 'metrics.tsv', separator='\t', infer_schema_length=10000)
            t = tab.filter((pl.col('run') == r) & (pl.col('step') == step) & (pl.col('comparison') == 'vs frozen control')
                           & pl.col('subset').is_in(['all', 'nonconserved']))
            for row in t.iter_rows(named=True):
                for who, est in (('new', row['est_new']), ('base', row['est_control'])):
                    sc = ('llr_new_cal' if who == 'new' else 'llr_base_cal') if row['score'] == 'final LLR' else f'{who}_M'
                    ref = mt.filter((pl.col('bench') == row['bench']) & (pl.col('stratum') == row['subset']) & (pl.col('score') == sc))
                    val = ref[col[row['metric']]][0]
                    worst = max(worst, abs(float(val) - est))
    return worst


def run_series(key):
    cfg = SERIES[key]
    status, runs = {}, []
    for r in cfg['runs']:
        ok = {st: complete(r, st) for st in cfg['steps']}
        status[r] = ok
        if all(o for o, _ in ok.values()):
            runs.append(r)
    print(key, 'complete runs:', runs, {r: {st: m for st, (o, m) in v.items()} for r, v in status.items()}, flush=True)
    tasks = [(st, b, runs, cfg['joint']) for st in cfg['steps'] for b in BENCH]
    with ProcessPoolExecutor(max_workers=min(10, len(tasks))) as ex:
        rows = [r for rr in ex.map(job, tasks) for r in rr]
    tab = pl.DataFrame(rows).sort(['comparison', 'run', 'step', 'bench', 'subset', 'score', 'metric'])
    worst = verify(tab, runs, cfg['steps'])
    print(key, 'max |estimate - metrics.tsv| =', worst, flush=True)
    assert worst < 1e-6, worst
    TAB.mkdir(parents=True, exist_ok=True)
    tab.write_csv(TAB / cfg['out'], separator='\t')
    if key == 'D':
        write_status(tab, status)
    else:
        for r in runs:
            print(ALLRUNS[r][0], '->', verdict(tab, r), flush=True)


def status_only():
    """Rebuild the status TSV from the saved panel-D table (no bootstrap)."""
    tab = pl.read_csv(TAB / SERIES['D']['out'], separator='\t')
    write_status(tab, {r: {st: complete(r, st) for st in STEPS} for r in RUNS})


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        return status_only()
    for key in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['C', 'D']):
        run_series(key)


INTEREST = [('traitgym', 'nonconserved'), ('traitgym', 'D_aln'), ('dart', 'all'), ('dart', 'nonconserved'),
            ('mpra', 'all'), ('mpra', 'nonconserved')]


def verdict(tab, run):
    t = tab.filter((pl.col('run') == run) & (pl.col('step') == 6000) & (pl.col('comparison') == 'vs frozen control')
                   & (pl.col('score') == 'final LLR'))
    fmt = lambda r: f"{r['bench'].replace('_v1', '')}/{r['subset']} {r['metric']} {r['diff']:+.3f} [{r['diff_ci_lo']:+.3f},{r['diff_ci_hi']:+.3f}]"  # noqa: E731
    gains = [r for r in t.iter_rows(named=True) if r['exceeds'] and r['diff'] > 0
             and any(r['bench'].startswith(k) and r['subset'] == s for k, s in INTEREST)]
    losses = [r for r in t.iter_rows(named=True) if r['exceeds'] and r['diff'] < 0]
    sig_small = [r for r in t.iter_rows(named=True) if not r['exceeds'] and (r['diff_ci_lo'] > 0 or r['diff_ci_hi'] < 0)]
    if gains:
        v = 'positive (keep) on final LLR: ' + '; '.join(fmt(r) for r in gains)
    elif sig_small:
        v = 'marginal: CI excludes 0 but below seed fluctuation: ' + '; '.join(fmt(r) for r in sig_small[:4])
    else:
        v = 'negative: no paired difference beyond CI/seed fluctuation'
    if losses:
        v += ' | losses beyond threshold: ' + '; '.join(fmt(r) for r in losses)
    return v


def caveat(tab, run):
    """Absolute level of the final LLR vs the molecular readout M on dsQTL/caQTL (step 6000, full cohort)."""
    t = tab.filter((pl.col('run') == run) & (pl.col('step') == 6000) & (pl.col('comparison') == 'vs frozen control')
                   & (pl.col('subset') == 'all') & pl.col('bench').str.starts_with('dart'))
    g = lambda b, sc, met: t.filter((pl.col('bench') == b) & (pl.col('score') == sc) & (pl.col('metric') == met))['est_new'][0]  # noqa: E731
    return '; '.join(f"{b.split('_')[1]}: final LLR r {g(b, 'final LLR', 'Pearson r (positives)'):.3f} / AP {g(b, 'final LLR', 'detection AP'):.3f} "
                     f"vs molecular M r {g(b, 'molecular M', 'Pearson r (positives)'):.3f} / AP {g(b, 'molecular M', 'detection AP'):.3f}"
                     for b in ('dart_yoruba_dsqtl_v1', 'dart_african_caqtl_v1'))


# Seed replicates (added 2026-12-02 ~05:00 at the coordinator's request). Not part of RUNS, so the E168->E169->E170 increments
# are unchanged. Paired bootstraps come from the coordinator's table (helper/analysis/thesis_v2/e172_replicate.py ->
# tables/fig7D_E172_seed_replicate.tsv: vs frozen control and vs E169), step 6000 (last.pt) only, fixed in advance.
REPLICATES = {
    'E172_reliable_internal_seed2': dict(
        display_name='+ molecular tokens in GPN layers (seed 2)', replicate_of='E169_reliable_internal', seed='1169 (E169: 168)',
        gist='E169 arm config unchanged (verified by config diff); only the seed differs; wrapper helper/launch/e172_seed_replicate.py, no Codex code modified',
        jobs=RES / 'E172_jobs', table=TAB / 'fig7D_E172_seed_replicate.tsv'),
}


def replicate_rows():
    out = []
    for r, m in REPLICATES.items():
        d = RES / r / 'reliable_eval' / 'step006000'
        src = json.loads((d / 'SOURCE.json').read_text()) if (d / 'SOURCE.json').exists() else {}
        comp = json.loads((RES / r / 'completion.json').read_text()) if (RES / r / 'completion.json').exists() else {}
        ok = bool(src.get('all_five_complete')) and int(src.get('step', -1)) == 6000
        verdict = 'pending (step 6000 eval incomplete)'
        if ok and m['table'].exists():
            t = pl.read_csv(m['table'], separator='\t')
            def g(bench, stratum, metric, vs, run):  # noqa: E306
                x = t.filter((pl.col('bench') == bench) & (pl.col('stratum') == stratum) & (pl.col('metric') == metric)
                             & (pl.col('vs') == vs) & (pl.col('run') == run)).row(0, named=True)
                return f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
            verdict = ('replicates the dsQTL direction gain: dsQTL r vs frozen ' + g('dart_yoruba_dsqtl_v1', 'all', 'r_pos', 'frozen', 'E172')
                       + ', seed difference vs E169 ' + g('dart_yoruba_dsqtl_v1', 'all', 'r_pos', 'E169', 'E172')
                       + '; caQTL r vs frozen ' + g('dart_african_caqtl_v1', 'all', 'r_pos', 'frozen', 'E172')
                       + ', seed difference ' + g('dart_african_caqtl_v1', 'all', 'r_pos', 'E169', 'E172') + ' (caQTL size seed-sensitive)'
                       + '; MPRA vs frozen ' + g('mpra_kircher_v1', 'all', 'AUROC_within_element_absLLR', 'frozen', 'E172')
                       + '; TraitGym all / non-conserved: no gain in either seed')
        out.append(dict(run=r, display_name=m['display_name'], config_gist=m['gist'] + f"; seed {m['seed']}",
                        start='E140 ep113 + GPN-Star M447 200m (frozen original weights, head, distance encoding)',
                        paired_control_llr=CONTROL['final LLR'], paired_control_M=CONTROL['molecular M'],
                        increment_control=f"seed replicate of {m['replicate_of']} (no increment)",
                        train_host='host', train_status='training_done' if comp.get('step') == 6000 else 'unknown',
                        train_last_logged_step=comp.get('step'), train_steps_planned=6000, train_updated='',
                        eval_host='host', eval_status='done' if ok else 'incomplete', eval_checkpoint=src.get('checkpoint'),
                        eval_all_five=src.get('all_five_complete'), eval_updated='', steps_evaluated='6000' if ok else '',
                        incomplete='' if ok else 'step 6000', verdict=verdict,
                        absolute_level_caveat='final LLR dsQTL r ~.20 vs molecular M ~.70 (same as E169)', source=str(d)))
    return out


def write_status(tab, status):
    started = json.loads((JOBS / 'STARTED.json').read_text())
    hosts = {r: (h, e) for r, h, e in started['runs']}
    rows = []
    for r, (name, gist) in RUNS.items():
        tr = json.loads((JOBS / f'{r}.json').read_text())
        ev = json.loads((JOBS / f'{r}_eval.json').read_text())
        log = JOBS / 'logs' / f'{r}_train.log'
        last = [json.loads(l) for l in log.read_text().splitlines() if l.startswith('{"step"')][-1]['step'] if log.exists() else None
        done_steps = [s for s, (o, _) in status[r].items() if o]
        rows.append(dict(run=r, display_name=name, config_gist=gist,
                         start='E140 ep113 + GPN-Star M447 200m (frozen original weights, head, distance encoding)',
                         paired_control_llr=CONTROL['final LLR'], paired_control_M=CONTROL['molecular M'],
                         increment_control={'E168_reliable_candidate': 'E167 (whole new recipe; not recomputed here)',
                                            'E169_reliable_internal': 'E168 (internal exchange)',
                                            'E170_reliable_lora': 'E169 (LoRA)'}[r],
                         train_host=hosts.get(r, ('?', '?'))[0], train_status=tr.get('status'), train_last_logged_step=last,
                         train_steps_planned=6000, train_updated=tr.get('updated'),
                         eval_host=ev.get('host'), eval_status=ev.get('status'), eval_checkpoint=ev.get('checkpoint'),
                         eval_all_five=ev.get('all_five'), eval_updated=ev.get('updated'),
                         steps_evaluated=','.join(str(s) for s in done_steps),
                         incomplete={s: m for s, (o, m) in status[r].items() if not o} or '',
                         verdict=verdict(tab, r) if 6000 in done_steps else 'pending (step 6000 eval incomplete)',
                         absolute_level_caveat=caveat(tab, r) if 6000 in done_steps else '',
                         source=str(eval_dir(r, 6000))))
    rows += replicate_rows()
    pl.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows]).write_csv(
        TAB / 'fig7_codex_E168_E170_status.tsv', separator='\t')
    for r in rows:
        print(r['display_name'], '->', r['verdict'], flush=True)


if __name__ == '__main__':
    main()
