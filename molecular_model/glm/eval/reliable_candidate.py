"""All five fixed benchmarks for E168--170, including molecular and residual diagnostics."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score

from glm.paths import DATA, RES
from glm.model.reliable_candidate import load_model
from glm.model.candidate_molecular import N_DNASE
from glm.data.genome import Genome, BASE_INDEX, encode, revcomp_tokens
from glm.data.msa import COMPLEMENT
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.model.molhead import mol_targets
from glm.eval.unified_eval import element_windows
from glm.eval.evidence_fusion import BENCH, K, summarize

FROZEN_SOURCE = 'E167_candidate_fullmsa_joint/candidate_eval/step006000'


@torch.no_grad()
def score(model, bench, batch_size, n=0, use_cache=True):
    genome = Genome(str(DATA/'ref/hg38.fa'))
    v = pl.read_parquet(DATA/'benchmark'/bench/'variants.parquet')
    if n: v = v.head(n)
    ref = np.array([BASE_INDEX[x] for x in v['ref']])
    alt = np.array([BASE_INDEX[x] for x in v['alt']])
    msa = np.load(DATA/'benchmark'/bench/'msa/m447_w256.u8.npy', mmap_mode='r')
    tab = BiosampleTable('ccre_biosample_state_v1'); tf = CageTable('tf_remap2022_v1')
    _, _, idx = element_windows(genome, v, 'D4_v1', tab.n_ccre)
    dn = np.stack([mol_targets(tab, int(i))[0][:tab.n]>0 for i in idx])
    tt = np.stack([tf.targets(int(i))>=tf.active if i<tab.n_ccre else np.zeros(tf.n, bool) for i in idx])
    columns = {k:np.zeros(len(v), np.float32) for k in
        ['llr_new','llr_base','dnase_new','tf_new','dnase_base','tf_base']}
    cached = None
    if use_cache:
        cached = pl.read_parquet(RES/FROZEN_SOURCE/(bench+'.parquet'))
        if n: cached = cached.head(n)
        assert cached.select(K).equals(v.select(K)), 'Frozen control cache cohort mismatch'
        for key in ['llr_base','dnase_base','tf_base']:
            columns[key] = cached[key].to_numpy().copy()
    for k in range(10): columns[f'atlas_{k}_new'] = np.zeros(len(v), np.float32)
    t0 = time.monotonic()
    for start in range(0, len(v), batch_size):
        j = np.arange(start, min(start+batch_size, len(v)))
        ss = np.stack([encode(genome.fetch(c, int(p)-1-175, int(p)-1+175))
                       for c,p in v[j].select('chrom','pos').iter_rows()])
        assert np.array_equal(ss[:,175], ref[j])
        mm = np.asarray(msa[j]).copy()
        assert np.all((mm[:,128,0]==ref[j]+1)|(mm[:,128,0]==0))
        for rc in range(2):
            s = revcomp_tokens(ss).copy() if rc else ss.copy()
            m = COMPLEMENT[mm[:,::-1]].copy() if rc else mm.copy()
            ri = 3-ref[j] if rc else ref[j]; ai = 3-alt[j] if rc else alt[j]
            st = torch.from_numpy(s.astype(np.int64)).cuda()
            mt = torch.from_numpy(m).cuda()
            pos = torch.full((len(j),),174 if rc else 175,dtype=torch.long,device='cuda')
            if cached is None:
                _, base, masked = model.teacher_evolution(st, mt, pos)
            else:
                masked = model.masked_msa(st,mt,pos)
            out = model(st, masked, pos)
            frozen_pm = model.teacher_candidates(st,pos)[1] if cached is None else None
            ix = torch.arange(len(j),device='cuda')
            rr = torch.from_numpy(ri).cuda(); aa = torch.from_numpy(ai).cuda()
            logits_list = [('new',out['logits'])]+([('base',base)] if cached is None else [])
            for key, logits in logits_list:
                columns['llr_'+key][j] += ((logits[ix,aa]-logits[ix,rr])/2).cpu().numpy()
            molecular_list = [('new',out['molecular'])]+([('base',frozen_pm)] if cached is None else [])
            for key, pm in molecular_list:
                delta = pm[ix,aa]-pm[ix,rr]
                for name,sl,active in [('dnase',slice(0,N_DNASE),dn[j]),('tf',slice(N_DNASE,None),tt[j])]:
                    d = delta[:,sl]; ac = torch.from_numpy(active).cuda()
                    val = torch.where(ac.any(1),(d*ac).sum(1)/ac.sum(1).clamp_min(1),d.mean(1))
                    columns[name+'_'+key][j] += (val/2).cpu().numpy()
            slots = aa-(aa>rr).long()
            av = out['atlas'][ix,rr,slots].cpu().numpy()/2
            for k in range(10): columns[f'atlas_{k}_new'][j] += av[:,k]
        if start==0 or start%(batch_size*200)==0:
            print(bench,start,len(v),'seconds',round(time.monotonic()-t0),flush=True)
    cal = pl.read_parquet(DATA/'pretrained/gpn_star'/model.cfg['star_base']/'calibration_table/llr.parquet')
    lut = dict(zip(cal['pentanuc_mut'],cal['llr_neutral_mean']))
    means = np.array([lut.get(''.join('-ACGT?'[int(t)] for t in p)+'_'+a,np.nan)
                      for p,a in zip(np.asarray(msa[:len(v),126:131,0]),v['alt'])])
    for kind in ['new','base']: columns['llr_'+kind+'_cal'] = columns['llr_'+kind]-means
    columns['learned_residual'] = columns['llr_new']-columns['llr_base']
    return v.select(K).with_columns(**{k:pl.Series(x) for k,x in columns.items()})


def main(run, checkpoint, batch, n=0, benches=None):
    torch.set_num_threads(4)
    model, ck = load_model(run, checkpoint, with_teacher=True)
    out = RES/run/'reliable_eval'/f"step{ck['step']:06d}"
    out.mkdir(parents=True, exist_ok=True)
    evaluation_source = Path(__file__).read_bytes()
    (out/'evaluation_code.py').write_bytes(evaluation_source)
    selected = benches or BENCH
    for b in ['calib_ccre_random_v1']+selected:
        path = out/(b+('.smoke' if n else '')+'.parquet')
        if not path.exists():
            s = score(model,b,batch,n)
            tmp = path.with_suffix('.tmp'); s.write_parquet(tmp); tmp.replace(path)
    if not n:
        summarize(out)
        rows = []
        for b in BENCH:
            path = out/(b+'.parquet')
            if not path.exists(): continue
            s = pl.read_parquet(path); v = pl.read_parquet(DATA/'benchmark'/b/'variants.parquet')
            y = v['label'].to_numpy().astype(bool); x = s['learned_residual'].to_numpy()
            groups = [np.ones(len(v),bool)] if not b.startswith('mpra') else [v['element'].to_numpy()==el for el in v['element'].unique()]
            groups = [g for g in groups if len(np.unique(y[g]))==2]
            det = -x if b.startswith('traitgym') else abs(x)
            rows.append(dict(bench=b, residual_AP=float(np.mean([average_precision_score(y[g],det[g]) for g in groups])), residual_sd=float(x.std())))
        pl.DataFrame(rows).write_csv(out/'residual_diagnostics.tsv', separator='\t')
    name = 'SOURCE.json' if benches is None else 'SOURCE_'+'_'.join(selected)+'.json'
    (out/name).write_text(json.dumps(dict(run=run,step=ck['step'],checkpoint=checkpoint,n=n,
        benches=selected,all_five_complete=not n and all((out/(b+'.parquet')).exists() for b in BENCH),
        final_score='single candidate distribution calibrated alt/ref LLR; no benchmark fitted mixture',
        molecular='same variant-centred 350bp view in student and original E140',
        teacher='original M447 200M with LoRA and molecular exchange disabled',
        frozen_prediction_cache=FROZEN_SOURCE,
        evaluation_code_sha256=hashlib.sha256(evaluation_source).hexdigest(),
        calibration='original GPN neutral table retained; raw scores and residual also saved',
        no_benchmark_outcomes_in_training=True),indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--checkpoint',default='last.pt')
    p.add_argument('--batch',type=int,default=16);p.add_argument('--n',type=int,default=0)
    p.add_argument('--benches',nargs='+',choices=BENCH);a=p.parse_args()
    main(a.run,a.checkpoint,a.batch,a.n,a.benches)
