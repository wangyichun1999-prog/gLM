"""Sequence-only MLM scores and predetermined DNase cell readouts.

No benchmark outcome fitting. All cells are chosen from assay identity, not
performance. Intended for E165/E149 reciprocal comparison and E140 cell tests.
"""
import argparse,json,time,types
from pathlib import Path
import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from glm.paths import DATA,RES
from glm.train.mlm import build_model
from glm.model.unified import UnifiedModel
from glm.data.genome import Genome,BASE_INDEX,MASK_TOKEN,revcomp_tokens
from glm.data.biosample import BiosampleTable
from glm.model.molhead import mol_targets
from glm.eval.unified_eval import element_windows,corpus_flank,model_order
from glm.eval.evidence_fusion import BENCH,K

def metrics(v,scores):
    rows=[];y=v['label'].to_numpy().astype(bool);phy=v['phylop241'].to_numpy()
    is_mpra='element' in v.columns;is_qtl='effect' in v.columns and not is_mpra
    for st,mask in [('all',np.ones(len(v),bool)),('nonconserved',np.isfinite(phy)&(phy<2.27)),('conserved',np.isfinite(phy)&(phy>=2.27))]:
        for name,x in scores.items():
            x=np.asarray(x);keep=mask&np.isfinite(x)
            gs=[keep&(v['element'].to_numpy()==e) for e in v['element'].unique()] if is_mpra else [keep]
            gs=[g for g in gs if g.sum()>2 and len(np.unique(y[g]))==2]
            if not gs:continue
            detect=-x if name=='null_llr' and not (is_mpra or is_qtl) else abs(x)
            rr=dict(score=name,stratum=st,n=int(keep.sum()),npos=int(y[keep].sum()),AP=float(np.mean([average_precision_score(y[g],detect[g]) for g in gs])),AUROC=float(np.mean([roc_auc_score(y[g],detect[g]) for g in gs])),Pearson=None)
            if 'effect' in v.columns:
                e=v['effect'].to_numpy();r=[]
                for g in gs:
                    g=g&np.isfinite(e)&(y if is_qtl else True)
                    if g.sum()>2 and np.std(x[g])>0:r.append(np.corrcoef(x[g],e[g])[0,1])
                if r:rr['Pearson']=float(np.mean(r))
            rows.append(rr)
    return rows

@torch.no_grad()
def run(run,checkpoint,channels=False,batch=48,n=0,benches=None):
    torch.set_num_threads(4)
    ck=torch.load(RES/run/'ckpt'/checkpoint,map_location='cpu',weights_only=False)
    model=build_model(ck['config']);model.load_state_dict(ck['model']);model.cuda().eval()
    view=types.SimpleNamespace(seq=model)
    forward=types.MethodType(UnifiedModel.seq_forward,view)
    tab=BiosampleTable('ccre_biosample_state_v1')
    anno=pl.read_csv(DATA/'annot/ccre_biosample_state_v1/biosamples.tsv',separator='\t')
    cells={}
    for name in ['GM12878','K562','HepG2']:
        q=anno.filter((pl.col('biosample')==name)&(~pl.col('description').str.contains('treated')))
        assert len(q),name
        cells[name]=q['col'].to_list()
    out=RES/run/'sequence_channels'/f"ep{ck['epoch']:03d}"
    if n:out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    genome=Genome(str(DATA/'ref/hg38.fa'));flank=corpus_flank(ck['config']['corpus']);allrows=[]
    for bench in benches or BENCH:
        dest=out/(bench+'.parquet');v=pl.read_parquet(DATA/'benchmark'/bench/'variants.parquet')
        if n:v=v.head(n)
        if dest.exists():
            old=pl.read_parquet(dest);assert old.select(K).equals(v.select(K))
            scores={k:old[k].to_numpy() for k in old.columns if k not in K}
        else:
            tok,off,idx=element_windows(genome,v,ck['config']['corpus'],tab.n_ccre,flank)
            ref=np.array([BASE_INDEX[x] for x in v['ref']]);alt=np.array([BASE_INDEX[x] for x in v['alt']])
            scores={k:np.zeros(len(v),np.float32) for k in ['null_llr']+(['dnase_all','dnase_active']+['dnase_'+k for k in cells] if channels else [])}
            t0=time.monotonic()
            for start in range(0,len(v),batch):
                jj=np.arange(start,min(start+batch,len(v)));b=len(jj)
                raw=tok[jj].astype(np.int64);pos=flank+off[jj]
                masked=raw.copy();masked[np.arange(b),pos]=MASK_TOKEN
                inp=np.concatenate([model_order(masked,flank),model_order(revcomp_tokens(masked),flank)])
                with torch.autocast('cuda',dtype=torch.bfloat16):h,_=forward(torch.from_numpy(inp).cuda(),return_mol=False)
                ii=torch.arange(b,device='cuda');pf=torch.from_numpy(off[jj]).cuda();pr=349-pf
                hpos=torch.cat([h[ii,pf],h[ii+b,pr]])
                logit=model.head(hpos.float()).reshape(2,b,-1)
                r=torch.from_numpy(ref[jj]).cuda();a=torch.from_numpy(alt[jj]).cuda()
                scores['null_llr'][jj]=((logit[0,ii,a]-logit[0,ii,r]+logit[1,ii,3-a]-logit[1,ii,3-r])/2).cpu().numpy()
                if channels:
                    al=raw.copy();al[np.arange(b),pos]=alt[jj]
                    inp=np.concatenate([model_order(x,flank) for x in [raw,al,revcomp_tokens(raw),revcomp_tokens(al)]])
                    with torch.autocast('cuda',dtype=torch.bfloat16):hh,_=forward(torch.from_numpy(inp).cuda(),return_mol=False)
                    pred=model.mol_head(hh.float())[:,:tab.n].reshape(4,b,-1)
                    d=((pred[1]-pred[0]+pred[3]-pred[2])/2).cpu().numpy()
                    active=np.stack([mol_targets(tab,int(i))[0][:tab.n]>0 for i in idx[jj]])
                    scores['dnase_all'][jj]=d.mean(1)
                    scores['dnase_active'][jj]=np.where(active.any(1),(d*active).sum(1)/np.maximum(active.sum(1),1),d.mean(1))
                    for name,cols in cells.items():scores['dnase_'+name][jj]=d[:,cols].mean(1)
                if start==0 or start%(batch*100)==0:print(run,bench,start,len(v),'seconds',round(time.monotonic()-t0),flush=True)
            v.select(K).with_columns(**{k:pl.Series(x) for k,x in scores.items()}).write_parquet(dest)
        allrows.extend([dict(bench=bench,**r) for r in metrics(v,scores)])
        pl.DataFrame(allrows,infer_schema_length=None).write_csv(out/'metrics.tsv',separator='\t')
    (out/'SOURCE.json').write_text(json.dumps(dict(run=run,checkpoint=checkpoint,epoch=ck['epoch'],step=ck['step'],channels=channels,
        cell_columns=cells,cell_selection='All untreated rows with exact biosample name; chosen before evaluation. QTL matched cell GM12878; K562/HepG2 mismatched controls.',
        readout='Uncalibrated masked null LLR; independent of molecular readout. DNase ref/alt logit difference, both strands, cCRE-centred window.',
        all_five_complete=(not n and set(benches or BENCH)==set(BENCH)),no_outcome_fitting=True),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--checkpoint',default='epoch019.pt');p.add_argument('--channels',action='store_true');p.add_argument('--batch',type=int,default=48);p.add_argument('--n',type=int,default=0);p.add_argument('--benches',nargs='+');a=p.parse_args()
    run(a.run,a.checkpoint,a.channels,a.batch,a.n,a.benches)
