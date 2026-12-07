"""E162-E164: direct candidate molecular predictions in a learned base distribution."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from glm.paths import DATA, RES
from glm.model.candidate_molecular import CandidateModel, config, ARMS, DATA_NAME, N_DNASE, N_FEATURE
from glm.data.genome import revcomp_tokens
from glm.data.msa import COMPLEMENT
from glm.utils.runinfo import write_run_info

def prepare(n=40000, batch=24):
    torch.set_num_threads(4)
    root = RES/DATA_NAME
    root.mkdir(exist_ok=True)
    assert not (root/'READY.json').exists(), 'Prepared data already exist'
    src = RES/'E150_E153_interaction_data200k'
    elems = pl.read_parquet(src/'elements.parquet')
    raw = np.load(src/'seq.npy', mmap_mode='r')
    orth = np.load(src/'orth.npy', mmap_mode='r')
    species = np.load(src/'species.npy')
    z = np.load(src/'z.npy', mmap_mode='r')
    apos = np.load(RES/'E159_E161_atlas8/positions.npy', mmap_mode='r')
    ay = np.load(RES/'E159_E161_atlas8/atlas.npy', mmap_mode='r')
    order = np.random.default_rng(162).permutation(len(elems))
    rows, slots = [], []
    for r in order:
        packed = raw[r, apos[r]]
        good = np.isfinite(ay[r]).all((1, 2)) & ((packed & 7) < 4) & ((packed & 8) == 0)
        hit = np.flatnonzero(good)
        if len(hit):
            rows.append(int(r)); slots.append(int(hit[0]))
        if len(rows) == n:
            break
    assert len(rows) == n
    rows, slots = np.array(rows), np.array(slots)
    seq = (np.asarray(raw[rows]) & 7).astype(np.uint8)
    pos = np.asarray(apos[rows, slots], np.int64)
    targets = np.asarray(ay[rows, slots], np.float16)
    np.save(root/'seq.npy', seq); np.save(root/'position.npy', pos)
    np.save(root/'atlas.npy', targets); np.save(root/'state.npy', np.asarray(z[rows]))
    elems[rows].with_columns(position_in_350=pl.Series(pos)).write_parquet(root/'elements.parquet')
    arrays = {
        'features': np.lib.format.open_memmap(root/'features.npy', mode='w+', dtype=np.float16, shape=(n, 2, 4, N_FEATURE)),
        'context': np.lib.format.open_memmap(root/'context.npy', mode='w+', dtype=np.float16, shape=(n, 2, 1024)),
        'base_logits': np.lib.format.open_memmap(root/'base_logits.npy', mode='w+', dtype=np.float32, shape=(n, 2, 4)),
    }
    model = CandidateModel(config('E162_candidate_frozen'), with_star=True, load_scales=False).cuda().eval()
    t0 = time.monotonic()
    with torch.no_grad():
        for start in range(0, n, batch):
            stop = min(start+batch, n)
            s0 = seq[start:stop].astype(np.int64); pp0 = pos[start:stop]
            o = np.asarray(orth[rows[start:stop]])
            m0 = np.zeros((len(o), 256, 447), np.uint8)
            m0[:, :, species] = np.where(o < 4, o+1, 0)
            for rc in range(2):
                ss = revcomp_tokens(s0).copy() if rc else s0.copy()
                pp = 349-pp0 if rc else pp0.copy()
                mm = COMPLEMENT[m0[:, ::-1]].copy() if rc else m0.copy()
                st, pt, mt = [torch.from_numpy(a).cuda() for a in (ss, pp, mm)]
                features, _, _ = model.candidates(st, pt)
                h, p = model.evolution(st, mt, pt)
                arrays['features'][start:stop, rc] = features.cpu().numpy()
                arrays['context'][start:stop, rc] = h.cpu().numpy()
                arrays['base_logits'][start:stop, rc] = p.cpu().numpy()
                if start == 0:
                    changed = st.clone(); ix = torch.arange(len(st), device='cuda')
                    changed[ix, pt] = (changed[ix, pt]+1) % 4
                    ff, _, _ = model.candidates(changed, pt)
                    hh, qq = model.evolution(changed, mt, pt)
                    assert torch.equal(ff, features), 'reference identity entered candidate generation'
                    assert torch.equal(hh, h) and torch.equal(qq, p), 'reference identity entered masked MSA'
            if start == 0 or start % (batch*50) == 0:
                print('prepare', stop, n, 'seconds', round(time.monotonic()-t0), flush=True)
    for a in arrays.values():
        a.flush()
    train = ~elems[rows]['chrom'].is_in(['chr2', 'chr9']).to_numpy()
    total = np.zeros(N_FEATURE, np.float64); square = total.copy(); dsquare = total.copy(); count = 0
    for start in range(0, n, 128):
        keep = train[start:start+128]
        a = np.asarray(arrays['features'][start:start+128][keep], np.float64)
        total += a.sum((0, 1, 2)); square += (a*a).sum((0, 1, 2))
        dsquare += ((a-a.mean(2, keepdims=True))**2).sum((0, 1, 2))
        count += len(a)*8
    mean = total/count
    np.savez(root/'scales.npz', feature_mean=mean.astype(np.float32),
             feature_std=np.sqrt(np.maximum(square/count-mean**2, .25)).astype(np.float32),
             difference_std=np.sqrt(np.maximum(dsquare/count, .0004)).astype(np.float32))
    (root/'READY.json').write_text(json.dumps(dict(n=n, train_n=int(train.sum()), validation_n=int((~train).sum()),
        sequence='350 bp; target position 47..302; four symmetric candidate replacements',
        teacher='frozen M447 200M with target human base masked; 128 cached nonhuman species',
        features='1321 DNase + 1011 TF logits; Atlas outgoing mean/max/std for ten modalities',
        label_exclusion='same Atlas benchmark-excluded pool; no benchmark outcomes',
        checks=['reference-overwrite invariance in candidate and masked GPN paths'],
        seconds=time.monotonic()-t0), indent=2))

class CandidateData(Dataset):
    def __init__(self, split, data_name=DATA_NAME):
        root = RES/data_name
        assert (root/'READY.json').exists()
        e = pl.read_parquet(root/'elements.parquet')
        val = e['chrom'].is_in(['chr2', 'chr9']).to_numpy()
        self.rows = np.flatnonzero(val if split == 'val' else ~val)
        self.train = split == 'train'
        self.data = {k: np.load(root/(k+'.npy'), mmap_mode='r') for k in
                     ['seq', 'position', 'atlas', 'state', 'features', 'context', 'base_logits']}
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]; rc = np.random.randint(2) if self.train else 0
        s = np.array(self.data['seq'][r], dtype=np.int64)
        pos = int(self.data['position'][r])
        a = np.array(self.data['atlas'][r], dtype=np.float32)
        if rc:
            s = revcomp_tokens(s).copy(); pos = 349-pos; a = a[::-1].copy()
        return (torch.from_numpy(s), torch.tensor(pos), torch.from_numpy(a),
                *[torch.tensor(self.data[k][r], dtype=torch.float32) if k == 'state' else
                  torch.tensor(self.data[k][r, rc], dtype=torch.float32)
                  for k in ['state', 'features', 'context', 'base_logits']])

def check_decoder(model, features, context, base):
    p, _ = model.decode(features, context, base)
    perm = torch.tensor([2, 0, 3, 1], device=features.device)
    shuffled, _ = model.decode(features[:, perm], context, base[:, perm])
    assert torch.allclose(shuffled, p[:, perm], atol=2e-6, rtol=1e-6), 'candidate permutation failed'
    _, equal = model.decode(features.mean(1, keepdim=True).expand_as(features), context, base)
    assert equal.abs().max() < 2e-6, 'equal molecular candidates must get equal corrections'

def loss(model, batch, cfg, test_gradient=False):
    seq, pos, atlas, state, frozen, context, base = batch
    ref = seq[torch.arange(len(seq), device=seq.device), pos]
    if cfg['train_seq_layers']:
        features, pm, at = model.candidates(seq, pos)
    else:
        # Match the live float32 molecular decoder used by the joint arms and
        # evaluation; the float16 cache is only a retention/scaling reference.
        with torch.no_grad():
            features, _, _ = model.candidates(seq, pos)
        pm = at = None
    p, residual = model.decode(features, context, base)
    q = base.softmax(-1); entropy = -(q*q.clamp_min(1e-8).log()).sum(-1)/np.log(4)
    ce = (F.cross_entropy(p, ref, reduction='none')*entropy).mean()
    kl = (F.kl_div(p.log_softmax(-1), q, reduction='none').sum(-1)*(1-entropy)).mean()
    base_loss = ce+cfg['anchor_weight']*kl
    molecular = atl = retention = torch.zeros((), device=seq.device)
    gradient = 0.
    if test_gradient and cfg['train_seq_layers']:
        gradient = float(torch.autograd.grad(base_loss, features, retain_graph=True)[0].norm())
        assert gradient > 0, 'base objective must reach molecular predictions'
    if pm is not None:
        ix = torch.arange(len(seq), device=seq.device)
        pr = pm[ix, ref]
        molecular = F.binary_cross_entropy_with_logits(pr[:, :N_DNASE], state[:, :N_DNASE])
        molecular = molecular+cfg['tf_weight']*F.binary_cross_entropy_with_logits(pr[:, N_DNASE:], state[:, N_DNASE:])
        atl = F.huber_loss(at[ix, ref], atlas, delta=1.)
        retention = F.smooth_l1_loss((features-frozen)/model.feature_std, torch.zeros_like(features))
    total = base_loss+molecular+cfg['atlas_weight']*atl+cfg['prediction_retention']*retention
    stats = dict(ce=float(ce.detach()), kl=float(kl.detach()), molecular=float(molecular.detach()),
                 atlas=float(atl.detach()), retention=float(retention.detach()), residual_std=float(residual.detach().std()),
                 base_gradient_through_molecular_predictions=gradient)
    return total, stats

def train(run, smoke=False):
    cfg = config(run); cfg['smoke'] = smoke
    if smoke:
        cfg.update(experiment=run+'_smoke', max_steps=4, batch_size=4)
    torch.set_num_threads(4); torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    out = RES/cfg['experiment']; out.mkdir(exist_ok=True)
    assert not (out/'ckpt/last.pt').exists(), 'Refuse accidental restart'
    (out/'ckpt').mkdir(exist_ok=True); (out/'logs').mkdir(exist_ok=True)
    write_run_info(out, cfg)
    model = CandidateModel(cfg).cuda().train()
    decoder = list(model.decoder.parameters())
    encoder = [p for p in model.seq.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([dict(params=decoder, lr=cfg['lr']), dict(params=encoder, lr=cfg['lr_backbone'])], weight_decay=.01)
    loader = DataLoader(CandidateData('train', cfg.get('candidate_data', DATA_NAME)), batch_size=cfg['batch_size'], shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)
    val = DataLoader(CandidateData('val', cfg.get('candidate_data', DATA_NAME)), batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
    it = iter(loader); rows = []; t0 = time.monotonic()
    for step in range(1, cfg['max_steps']+1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader); b = next(it)
        b = tuple(x.cuda(non_blocking=True) for x in b)
        if step == 1:
            with torch.no_grad():
                ff = model.candidates(b[0], b[1])[0]
                assert torch.allclose(ff, b[4], atol=.035, rtol=.004), 'cached candidate predictions differ'
                p, r = model.decode(ff, b[5], b[6]); assert r.abs().max() == 0
                assert torch.equal(p, b[6]); check_decoder(model, ff, b[5], b[6])
        optimizer.zero_grad(set_to_none=True)
        ll, stats = loss(model, b, cfg, test_gradient=step == 2)
        ll.backward(); gn = torch.nn.utils.clip_grad_norm_(decoder+encoder, 1.)
        assert torch.isfinite(gn) and torch.isfinite(ll)
        optimizer.step()
        if step == 1 or step % 20 == 0 or smoke:
            row = dict(step=step, **stats, grad_norm=float(gn), seconds_per_step=(time.monotonic()-t0)/step,
                       peak_gb=torch.cuda.max_memory_allocated()/1e9)
            rows.append(row); pl.DataFrame(rows).write_csv(out/'logs/train.tsv', separator='\t')
            print(json.dumps(row), flush=True)
        stop = time.monotonic()-t0 > cfg['max_hours']*3600
        if step % cfg['save_every'] == 0 or step == cfg['max_steps'] or stop:
            model.eval(); validation = []
            with torch.no_grad():
                for j, vb in enumerate(val):
                    if j == cfg.get('validation_batches', 8):
                        break
                    vb = tuple(x.cuda() for x in vb)
                    vl, vs = loss(model, vb, cfg); validation.append(float(vl))
                check_decoder(model, b[4], b[5], b[6])
            ck = dict(config=cfg, weights=model.trainable_weights(), step=step, val_loss=float(np.mean(validation)), elapsed_seconds=time.monotonic()-t0)
            torch.save(ck, out/'ckpt/last.pt.tmp'); os.replace(out/'ckpt/last.pt.tmp', out/'ckpt/last.pt')
            torch.save(ck, out/'ckpt'/f'step{step:06d}.pt'); model.train()
        if stop:
            break
    (out/'completion.json').write_text(json.dumps(dict(step=step, elapsed_seconds=time.monotonic()-t0,
        no_benchmark_outcome_fitting=True, candidate_symmetry_checked=True,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)), indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['prepare', 'train'])
    p.add_argument('run', nargs='?', choices=list(ARMS)); p.add_argument('--n', type=int, default=40000)
    p.add_argument('--batch', type=int, default=24); p.add_argument('--smoke', action='store_true'); a = p.parse_args()
    if a.command == 'prepare':
        prepare(a.n, a.batch)
    else:
        train(a.run, a.smoke)
