"""Evaluate explicit interaction prototypes with both frozen baselines retained.

Molecular scores use existing element-centered 350-bp views. Evolution scores
use variant-centered 256-bp MSA + masked 350-bp sequence; full published M447
input and calibration are retained. No benchmark-label fitting.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from glm.paths import DATA,RES
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.data.genome import Genome,BASE_INDEX,encode,revcomp_tokens,MASK_TOKEN
from glm.data.msa import variant_msa,COMPLEMENT
from glm.model.molhead import mol_targets
from glm.model.evidence_fusion import load_adapter
from glm.eval.unified_eval import element_windows

K=['chrom','pos','ref','alt']
BENCH=['traitgym_mendelian_v1','traitgym_complex_v1','dart_yoruba_dsqtl_v1','dart_african_caqtl_v1','mpra_kircher_v1']


@torch.no_grad()
def score(model,cfg,bench,batch_size,n=0):
    genome=Genome(str(DATA/'ref/hg38.fa'));tab=BiosampleTable('ccre_biosample_state_v1');tf=CageTable('tf_remap2022_v1')
    v=pl.read_parquet(DATA/'benchmark'/bench/'variants.parquet')
    if n:v=v.head(n)
    tok,off,idx=element_windows(genome,v,'D4_v1',tab.n_ccre)
    alt=np.array([BASE_INDEX[x] for x in v['alt']]);ref=np.array([BASE_INDEX[x] for x in v['ref']])
    raw_msa=np.load(DATA/'benchmark'/bench/'msa/m447_w256.u8.npy',mmap_mode='r')
    assert raw_msa.shape[1:]==(256,447) and raw_msa.shape[0]>=len(v)
    orth=np.load(DATA/'annot/orth447_D4_v1/orth.u8.npy',mmap_mode='r')
    species=pl.read_parquet(DATA/'annot/orth447_D4_v1/species.parquet')['m447'].to_numpy()
    active_dn=np.stack([mol_targets(tab,int(i))[0][:tab.n]>0 for i in idx])
    active_tf=np.stack([tf.targets(int(i))>=tf.active if i<tab.n_ccre else np.zeros(tf.n,bool) for i in idx])
    cols={x:np.zeros(len(v),np.float32) for x in ['dnase_new','tf_new','dnase_base','tf_base','llr_new','llr_base']}
    t0=time.monotonic()
    for start in range(0,len(v),batch_size):
        j=np.arange(start,min(start+batch_size,len(v)));b=len(j)
        observed=np.asarray(raw_msa[j,128,0]);assert np.all((observed==ref[j]+1)|(observed==0))
        r=tok[j].astype(np.int64);a=r.copy();a[np.arange(b),off[j]]=alt[j]
        mr=np.zeros((b,256,447),np.uint8)
        for jj,row in enumerate(j):
            if idx[row]<tab.n_ccre:
                o=np.asarray(orth[idx[row],:,97:353]).T
                mr[jj][:,species]=np.where(o<4,o+1,0)
            else:mr[jj][:,species]=np.asarray(raw_msa[row])[:,species]
        mr[:,:,0]=np.where(r[:,47:303]<4,r[:,47:303]+1,0)
        ma=mr.copy();ma[:,:,0]=np.where(a[:,47:303]<4,a[:,47:303]+1,0)
        # Four views preserve exactly the pre-existing molecule scoring windows.
        ds=[];bs=[]
        for tt,mm in [(r,mr),(a,ma),(revcomp_tokens(r),COMPLEMENT[mr[:,::-1]]),(revcomp_tokens(a),COMPLEMENT[ma[:,::-1]])]:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(torch.from_numpy(np.ascontiguousarray(tt)).cuda(),torch.from_numpy(np.ascontiguousarray(mm)).cuda())
            ds.append(out['molecular'].float());bs.append(out['base_molecular'].float())
        for kind,ls in [('new',ds),('base',bs)]:
            delta=((ls[1]-ls[0])+(ls[3]-ls[2]))/2
            for key,sl,mask in [('dnase',slice(0,tab.n),active_dn[j]),('tf',slice(4*tab.n,4*tab.n+tf.n),active_tf[j])]:
                d=delta[:,sl];ac=torch.from_numpy(mask).cuda()
                cols[key+'_'+kind][j]=torch.where(ac.any(1),(d*ac).sum(1)/ac.sum(1).clamp_min(1),d.mean(1)).cpu().numpy()
        del ds,bs,out
        if cfg['train_evolution']:
            ss=np.stack([encode(genome.fetch(c,int(p)-1-175,int(p)-1+175)) for c,p in v[j].select('chrom','pos').iter_rows()])
            assert np.array_equal(ss[:,175],ref[j])
            mm=np.asarray(raw_msa[j]).copy()
            # Explicitly retain hg38 human context at unaligned positions.
            mm[:,:,0]=np.where(ss[:,47:303]<4,ss[:,47:303]+1,0)
            ll={k:np.zeros(b,np.float32) for k in ['new','base']}
            for rc in [False,True]:
                s=revcomp_tokens(ss).copy() if rc else ss.copy()
                m=COMPLEMENT[mm[:,::-1]].copy() if rc else mm.copy()
                center=127 if rc else 128;sp=174 if rc else 175
                s[:,sp]=MASK_TOKEN;m[:,center,0]=5
                ri=(3-ref[j]) if rc else ref[j];ai=(3-alt[j]) if rc else alt[j]
                with torch.autocast('cuda',dtype=torch.bfloat16):out=model(torch.from_numpy(s).cuda(),torch.from_numpy(m).cuda())
                for kind,key in [('new','evolution'),('base','base_evolution')]:
                    p=out[key][:,center].float().cpu().numpy();ll[kind]+=(p[np.arange(b),ai]-p[np.arange(b),ri])/2
            for k,x in ll.items():cols['llr_'+k][j]=x
        if start==0 or (start//batch_size)%100==0:print(bench,start,len(v),'elapsed',round(time.monotonic()-t0),flush=True)
    if cfg['train_evolution']:
        cal=pl.read_parquet(DATA/'pretrained/gpn_star'/cfg['star_base']/'calibration_table/llr.parquet')
        lut=dict(zip(cal['pentanuc_mut'],cal['llr_neutral_mean']))
        pp=np.asarray(raw_msa[:len(v),126:131,0])
        means=np.array([lut.get(''.join('-ACGT?'[int(t)] for t in p)+'_'+a,np.nan) for p,a in zip(pp,v['alt'])])
        for kind in ['new','base']:cols['llr_'+kind+'_cal']=cols['llr_'+kind]-means
    else:
        del cols['llr_new'],cols['llr_base']
    return v,cols


def summarize(out):
    cal=pl.read_parquet(out/'calib_ccre_random_v1.parquet')
    sd={c:float(cal[c].to_numpy().astype(float).std()) for c in ['dnase_new','tf_new','dnase_base','tf_base']}
    assert min(sd.values())>0
    (out/'constants.json').write_text(json.dumps(sd,indent=2));rows=[]
    for b in BENCH:
        p=out/(b+'.parquet')
        if not p.exists():continue
        s=pl.read_parquet(p);v=pl.read_parquet(DATA/'benchmark'/b/'variants.parquet');assert s.select(K).equals(v.select(K))
        y=v['label'].to_numpy().astype(bool);phy=v['phylop241'].to_numpy()
        scores={kind+'_M':(s['dnase_'+kind].to_numpy()/sd['dnase_'+kind]+s['tf_'+kind].to_numpy()/sd['tf_'+kind])/2 for kind in ['new','base']}
        for c in ['llr_new_cal','llr_base_cal']:
            if c in s.columns:scores[c]=s[c].to_numpy()
        for st,mask in [('all',np.ones(len(v),bool)),('nonconserved',np.isfinite(phy)&(phy<2.27)),('conserved',np.isfinite(phy)&(phy>=2.27))]:
            for name,x in scores.items():
                ok=mask&np.isfinite(x);detect=-x if b.startswith('traitgym') and name.startswith('llr') else abs(x)
                groups=[ok] if not b.startswith('mpra') else [ok&(v['element'].to_numpy()==el) for el in v['element'].unique()]
                groups=[g for g in groups if g.sum()>2 and len(np.unique(y[g]))==2]
                if not groups:continue
                r=dict(bench=b,stratum=st,score=name,n=int(ok.sum()),npos=int(y[ok].sum()),AP=float(np.mean([ap(y[g],detect[g]) for g in groups])),AUROC=float(np.mean([auc(y[g],detect[g]) for g in groups])),Pearson=None)
                if 'effect' in v.columns:
                    ef=v['effect'].to_numpy();gg=[g&np.isfinite(ef)&(y if b.startswith('dart') else True) for g in groups]
                    rr=[np.corrcoef(x[g],ef[g])[0,1] for g in gg if g.sum()>2 and np.std(x[g])>0];r['Pearson']=float(np.mean(rr)) if rr else None
                rows.append(r)
    pl.DataFrame(rows,infer_schema_length=None).write_csv(out/'metrics.tsv',separator='\t')


def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--checkpoint',default='last.pt');p.add_argument('--benches',default=','.join(['calib_ccre_random_v1']+BENCH));p.add_argument('--batch-size',type=int,default=16);p.add_argument('--n',type=int,default=0);p.add_argument('--summarize-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(4)
    out=RES/a.run/'interaction_eval'/Path(a.checkpoint).stem;out.mkdir(parents=True,exist_ok=True)
    if a.summarize_only:summarize(out);return
    model,ck=load_adapter(a.run,a.checkpoint)
    for b in a.benches.split(','):
        dest=out/(b+('.smoke' if a.n else '')+'.parquet')
        if dest.exists():continue
        v,cols=score(model,ck['config'],b,a.batch_size,a.n)
        v.select(K).with_columns(**{k:pl.Series(x) for k,x in cols.items()}).write_parquet(dest)
    if not a.n and (out/'calib_ccre_random_v1.parquet').exists():summarize(out)
    (out/'evaluation_config.json').write_text(json.dumps({'checkpoint':a.checkpoint,'step':ck['step'],'n':a.n,'benches':a.benches,'no_label_fitting':True},indent=2))


if __name__=='__main__':main()
