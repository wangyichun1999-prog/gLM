"""Full five-benchmark scores for the candidate molecular bottleneck.

The primary score is one base distribution's calibrated alt/ref LLR. Molecular
diagnostics use the same variant-centred windows in the new and frozen model.
"""
import argparse, json, time
import numpy as np
import polars as pl
import torch
from glm.paths import DATA, RES
from glm.model.candidate_molecular import CandidateModel, config, N_DNASE
from glm.data.genome import Genome, BASE_INDEX, encode, revcomp_tokens
from glm.data.msa import COMPLEMENT
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.model.molhead import mol_targets
from glm.eval.unified_eval import element_windows
from glm.eval.evidence_fusion import BENCH, K, summarize

@torch.no_grad()
def score(model, teacher, bench, batch, n=0):
    genome = Genome(str(DATA/'ref/hg38.fa'))
    v = pl.read_parquet(DATA/'benchmark'/bench/'variants.parquet')
    if n:
        v = v.head(n)
    ref = np.array([BASE_INDEX[x] for x in v['ref']])
    alt = np.array([BASE_INDEX[x] for x in v['alt']])
    msa = np.load(DATA/'benchmark'/bench/'msa/m447_w256.u8.npy', mmap_mode='r')
    tab = BiosampleTable('ccre_biosample_state_v1'); tf = CageTable('tf_remap2022_v1')
    _, _, idx = element_windows(genome, v, 'D4_v1', tab.n_ccre)
    dn = np.stack([mol_targets(tab, int(i))[0][:tab.n] > 0 for i in idx])
    tt = np.stack([tf.targets(int(i)) >= tf.active if i < tab.n_ccre else np.zeros(tf.n, bool) for i in idx])
    columns = {k: np.zeros(len(v), np.float32) for k in
               ['llr_new', 'llr_base', 'dnase_new', 'tf_new', 'dnase_base', 'tf_base']}
    atlas_columns = {f'atlas_{j}_new': np.zeros(len(v), np.float32) for j in range(10)}
    t0 = time.monotonic()
    for start in range(0, len(v), batch):
        j = np.arange(start, min(start+batch, len(v)))
        ss = np.stack([encode(genome.fetch(c, int(p)-1-175, int(p)-1+175))
                       for c, p in v[j].select('chrom', 'pos').iter_rows()])
        assert np.array_equal(ss[:, 175], ref[j])
        mm = np.asarray(msa[j]).copy()
        assert np.all((mm[:, 128, 0] == ref[j]+1) | (mm[:, 128, 0] == 0))
        for rc in range(2):
            s = revcomp_tokens(ss).copy() if rc else ss.copy()
            m = COMPLEMENT[mm[:, ::-1]].copy() if rc else mm.copy()
            ri = 3-ref[j] if rc else ref[j]; ai = 3-alt[j] if rc else alt[j]
            st = torch.from_numpy(s.astype(np.int64)).cuda()
            mt = torch.from_numpy(m).cuda()
            pos = torch.full((len(j),), 174 if rc else 175, dtype=torch.long, device='cuda')
            h, base = model.evolution(st, mt, pos)
            features, pm, at = model.candidates(st, pos)
            new, _ = model.decode(features, h, base)
            ix = torch.arange(len(j), device='cuda')
            rr = torch.from_numpy(ri).cuda(); aa = torch.from_numpy(ai).cuda()
            for key, logits in [('new', new), ('base', base)]:
                columns['llr_'+key][j] += ((logits[ix, aa]-logits[ix, rr])/2).cpu().numpy()
            frozen_pm = pm if teacher is model else teacher.candidates(st, pos)[1]
            for key, prediction in [('new', pm), ('base', frozen_pm)]:
                difference = prediction[ix, aa]-prediction[ix, rr]
                for name, sl, active in [('dnase', slice(0, N_DNASE), dn[j]), ('tf', slice(N_DNASE, None), tt[j])]:
                    d = difference[:, sl]
                    ac = torch.from_numpy(active).cuda()
                    value = torch.where(ac.any(1), (d*ac).sum(1)/ac.sum(1).clamp_min(1), d.mean(1))
                    columns[name+'_'+key][j] += (value/2).cpu().numpy()
            slot = aa-(aa > rr).long()
            av = at[ix, rr, slot].cpu().numpy()/2
            for k in range(10):
                atlas_columns[f'atlas_{k}_new'][j] += av[:, k]
        if start == 0 or start % (batch*100) == 0:
            print(bench, start, len(v), 'seconds', round(time.monotonic()-t0), flush=True)
    cal = pl.read_parquet(DATA/'pretrained/gpn_star'/model.cfg['star_base']/'calibration_table/llr.parquet')
    lut = dict(zip(cal['pentanuc_mut'], cal['llr_neutral_mean']))
    means = np.array([lut.get(''.join('-ACGT?'[int(t)] for t in p)+'_'+a, np.nan)
                      for p, a in zip(np.asarray(msa[:len(v), 126:131, 0]), v['alt'])])
    for kind in ['new', 'base']:
        columns['llr_'+kind+'_cal'] = columns['llr_'+kind]-means
    columns.update(atlas_columns)
    return v.select(K).with_columns(**{k: pl.Series(x) for k, x in columns.items()})

def main(run, checkpoint, batch, n, benches=None):
    torch.set_num_threads(4)
    ck = torch.load(RES/run/'ckpt'/checkpoint, map_location='cpu', weights_only=False)
    model = CandidateModel(ck['config'], with_star=True)
    assert set(ck['weights']) == {k for k, p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(ck['weights'], strict=False); model.cuda().eval()
    teacher = CandidateModel(config('E162_candidate_frozen')).cuda().eval() if ck['config']['train_seq_layers'] else model
    out = RES/run/'candidate_eval'/f"step{ck['step']:06d}"
    out.mkdir(parents=True, exist_ok=True)
    selected=benches or BENCH
    for b in ['calib_ccre_random_v1']+selected:
        dest = out/(b+('.smoke' if n else '')+'.parquet')
        if not dest.exists():
            score(model, teacher, b, batch, n).write_parquet(dest)
    if not n:
        summarize(out)
    meta_name='evaluation_config.json' if benches is None else 'evaluation_partial_'+'_'.join(selected)+'.json'
    (out/meta_name).write_text(json.dumps(dict(step=ck['step'], checkpoint=checkpoint,
        n=n, benches=selected, all_five_complete=not bool(n) and all((out/(b+'.parquet')).exists() for b in BENCH), final_score='single candidate base distribution calibrated LLR',
        molecular_diagnostic='variant-centered 350 bp in both student and frozen E140; different from earlier cCRE-centered M',
        atlas_outputs='normalized outgoing effect predictions; no extra combination in primary score',
        no_benchmark_outcome_fitting=True), indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--checkpoint', default='last.pt')
    p.add_argument('--batch', type=int, default=24); p.add_argument('--n', type=int, default=0)
    p.add_argument('--benches', nargs='+', choices=BENCH); a = p.parse_args()
    main(a.run, a.checkpoint, a.batch, a.n, a.benches)
