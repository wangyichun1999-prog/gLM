"""Save per-variant DNase Δlogit for ALL 1,321 biosample channels (thesis v2 task 2.2; inference only).

Same forward/readout as glm.eval.sequence_channels (cCRE-centred window, ref/alt both strands,
unconditioned null path); writes float16 matrix (n_variants x n_channels) + active mask per benchmark.
No outcome labels used.  Usage: python all_channels.py RUN CHECKPOINT [--batch 16]
"""
import argparse,json,time,types
import numpy as np, polars as pl, torch
from glm.paths import DATA,RES
from glm.train.mlm import build_model
from glm.model.unified import UnifiedModel
from glm.data.genome import Genome,BASE_INDEX,revcomp_tokens
from glm.data.biosample import BiosampleTable
from glm.model.molhead import mol_targets
from glm.eval.unified_eval import element_windows,corpus_flank,model_order
BENCHES=['dart_yoruba_dsqtl_v1','dart_african_caqtl_v1','mpra_kircher_v1']

@torch.no_grad()
def main(run,checkpoint,batch):
    torch.set_num_threads(4)
    ck=torch.load(RES/run/'ckpt'/checkpoint,map_location='cpu',weights_only=False)
    model=build_model(ck['config']);model.load_state_dict(ck['model']);model.cuda().eval()
    forward=types.MethodType(UnifiedModel.seq_forward,types.SimpleNamespace(seq=model))
    tab=BiosampleTable('ccre_biosample_state_v1')
    out=RES/run/'all_channels'/f"ep{ck['epoch']:03d}";out.mkdir(parents=True,exist_ok=True)
    genome=Genome(str(DATA/'ref/hg38.fa'));flank=corpus_flank(ck['config']['corpus'])
    for bench in BENCHES:
        if (out/f'{bench}.npz').exists():continue
        v=pl.read_parquet(DATA/'benchmark'/bench/'variants.parquet')
        tok,off,idx=element_windows(genome,v,ck['config']['corpus'],tab.n_ccre,flank)
        alt=np.array([BASE_INDEX[x] for x in v['alt']])
        D=np.zeros((len(v),tab.n),np.float16);A=np.zeros((len(v),tab.n),bool);t0=time.monotonic()
        for start in range(0,len(v),batch):
            jj=np.arange(start,min(start+batch,len(v)));b=len(jj)
            raw=tok[jj].astype(np.int64);pos=flank+off[jj]
            al=raw.copy();al[np.arange(b),pos]=alt[jj]
            inp=np.concatenate([model_order(x,flank) for x in [raw,al,revcomp_tokens(raw),revcomp_tokens(al)]])
            with torch.autocast('cuda',dtype=torch.bfloat16):hh,_=forward(torch.from_numpy(inp).cuda(),return_mol=False)
            pred=model.mol_head(hh.float())[:,:tab.n].reshape(4,b,-1)
            D[jj]=((pred[1]-pred[0]+pred[3]-pred[2])/2).cpu().numpy().astype(np.float16)
            A[jj]=np.stack([mol_targets(tab,int(i))[0][:tab.n]>0 for i in idx[jj]])
            if start%(batch*200)==0:print(run,bench,start,len(v),round(time.monotonic()-t0),flush=True)
        np.savez(out/f'{bench}.npz',delta=D,active=A,in_ccre=np.asarray(idx)<tab.n_ccre)
    (out/'SOURCE.json').write_text(json.dumps(dict(run=run,checkpoint=checkpoint,epoch=ck['epoch'],step=ck['step'],
        channels=int(tab.n),readout='DNase ref/alt logit difference per channel, both strands, cCRE-centred window (as glm.eval.sequence_channels)',
        no_outcome_fitting=True,biosamples=str(DATA/'annot/ccre_biosample_state_v1/biosamples.tsv')),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('checkpoint');p.add_argument('--batch',type=int,default=16);a=p.parse_args()
    main(a.run,a.checkpoint,a.batch)
