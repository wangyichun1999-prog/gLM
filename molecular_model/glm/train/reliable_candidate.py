"""E168--170: reliable evolutionary anchors and candidate molecular supervision."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from glm.paths import RES
from glm.data.genome import revcomp_tokens
from glm.data.msa import COMPLEMENT
from glm.model.candidate_molecular import N_DNASE
from glm.model.reliable_candidate import ARMS, DATA_NAME, ReliableCandidate, config
from glm.utils.runinfo import write_run_info


class ReliableData(Dataset):
    def __init__(self, split):
        root = RES/DATA_NAME
        assert (root/'READY.json').exists()
        e = pl.read_parquet(root/'elements.parquet')
        self.seq = np.load(root/'seq.npy', mmap_mode='r')
        self.msa = np.load(root/'full_msa.npy', mmap_mode='r')
        self.state = np.load(root/'state.npy', mmap_mode='r')
        self.pos = np.load(root/'positions.npy')
        self.atlas = np.load(root/'atlas8.npy', mmap_mode='r')
        self.phylo = np.load(root/'phylop241.npy')
        good = np.load(root/'eligible.npy')
        val = e['chrom'].is_in(['chr2', 'chr9']).to_numpy()
        self.train = split == 'train'
        self.rows, self.slots = np.nonzero(good & ((~val) if self.train else val)[:, None])
        assert len(self.rows)
        self.anchors = self.phylo[self.rows, self.slots] >= 2.27

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r, k = self.rows[i], self.slots[i]
        s = np.array(self.seq[r], dtype=np.int64)
        m = np.array(self.msa[r], dtype=np.int64)
        p = int(self.pos[r, k]); a = np.array(self.atlas[r, k], dtype=np.float32)
        if self.train and np.random.random() < .5:
            s = revcomp_tokens(s).copy(); m = COMPLEMENT[m[::-1]].copy()
            p = 349-p; a = a[::-1].copy()
        return dict(seq=torch.from_numpy(s), msa=torch.from_numpy(m), pos=torch.tensor(p),
                    atlas=torch.from_numpy(a), state=torch.tensor(self.state[r], dtype=torch.float32),
                    deep_anchor=torch.tensor(bool(self.anchors[i])))


def objectives(model, b, cfg, corrupt=True, gradient_check=False):
    seq, msa, pos = b['seq'], b['msa'], b['pos']
    ix = torch.arange(len(seq), device=seq.device)
    ref = seq[ix, pos]
    _, teacher, masked = model.teacher_evolution(seq, msa, pos)
    q = teacher.softmax(-1)
    entropy = -(q*q.clamp_min(1e-8).log()).sum(-1)/np.log(4)
    quality = model.quality(masked, pos)
    reliable = b['deep_anchor'] & (quality[:, 2] >= .5) & (entropy < .6)
    # No high-entropy reference reconstruction. Weak sites get soft retention.
    weights = .05+.95*reliable.float()
    selected = torch.rand(len(seq), device=seq.device) < cfg['corruption_probability'] if corrupt else torch.zeros(len(seq), device=seq.device, dtype=torch.bool)
    wide = torch.rand(len(seq), device=seq.device) < .5
    student_msa = model.corrupt(masked, pos, selected, wide)
    features, pm, at = model.candidates(seq, pos)
    frozen, frozen_pm, frozen_at = model.teacher_candidates(seq, pos)
    out = model(seq, student_msa, pos, features, pm, at)
    p = out['logits']
    kl_each = F.kl_div(p.log_softmax(-1), q, reduction='none').sum(-1)
    transfer = (kl_each*weights).sum()/weights.sum()
    ce_each = F.cross_entropy(p, ref, reduction='none')
    ce = (ce_each*reliable).sum()/reliable.sum().clamp_min(1)
    full_w = (~selected).float()*(1-entropy)
    anchor = (kl_each*full_w).sum()/full_w.sum().clamp_min(1)
    evo_loss = cfg['teacher_weight']*transfer+cfg['reference_weight']*ce+cfg['full_anchor_weight']*anchor
    pr = out['molecular'][ix, ref]
    molecular = F.binary_cross_entropy_with_logits(pr[:, :N_DNASE], b['state'][:, :N_DNASE])
    molecular += cfg['tf_weight']*F.binary_cross_entropy_with_logits(pr[:, N_DNASE:], b['state'][:, N_DNASE:])
    atlas = F.huber_loss(out['atlas'][ix, ref], b['atlas'])
    retain = F.smooth_l1_loss((out['features']-frozen)/model.feature_std, torch.zeros_like(frozen))
    delta = out['features']-out['features'].mean(1, keepdim=True)
    td = frozen-frozen.mean(1, keepdim=True)
    effect = F.smooth_l1_loss((delta-td)/model.difference_std, torch.zeros_like(delta))
    total = evo_loss+molecular+cfg['atlas_weight']*atlas+cfg['molecular_retention']*retain+cfg['effect_retention']*effect
    grads = {}
    if gradient_check:
        grad = torch.autograd.grad(evo_loss, features, retain_graph=True, allow_unused=True)[0]
        grads['evolution_to_molecular_gradient'] = 0. if grad is None else float(grad.norm())
        assert grads['evolution_to_molecular_gradient'] > 0
        hg = (torch.autograd.grad(molecular+cfg['atlas_weight']*atlas, out['context'], retain_graph=True, allow_unused=True)[0]
              if out['context'].requires_grad else None)
        grads['molecular_to_context_gradient'] = 0. if hg is None else float(hg.norm())
        if cfg['internal_exchange']:
            assert grads['molecular_to_context_gradient'] > 0
        if model.lora_modules:
            gg = torch.autograd.grad(molecular+cfg['atlas_weight']*atlas,
                [m.b for m in model.lora_modules], retain_graph=True, allow_unused=True)
            grads['molecular_to_lora_gradient'] = sum(float(g.norm()) for g in gg if g is not None)
            assert grads['molecular_to_lora_gradient'] > 0
    stats = dict(loss=float(total.detach()), teacher_kl=float(transfer.detach()),
        reference_ce=float(ce.detach()), full_anchor_kl=float(anchor.detach()),
        molecular=float(molecular.detach()), atlas=float(atlas.detach()),
        retention=float(retain.detach()), effect_retention=float(effect.detach()),
        reliable_fraction=float(reliable.float().mean()), corrupted_fraction=float(selected.float().mean()),
        teacher_entropy=float(entropy.mean()), llr_correction_std=float((p-teacher).detach().std()), **grads)
    return total, stats


@torch.no_grad()
def check_invariance(model, b, initial=False):
    seq, msa, pos = b['seq'][:2], b['msa'][:2], b['pos'][:2]
    _, teacher, masked = model.teacher_evolution(seq, msa, pos)
    out = model(seq, masked, pos)
    changed = seq.clone(); ix = torch.arange(len(seq), device=seq.device)
    changed[ix, pos] = (changed[ix, pos]+1)%4
    cm = model.masked_msa(changed, msa, pos)
    other = model(changed, cm, pos)
    assert torch.equal(cm, masked), 'Reference identity leaked through MSA'
    assert torch.allclose(out['logits'], other['logits'], atol=1e-5, rtol=1e-5), 'Reference identity leaked into final logits'
    assert torch.allclose(out['molecular'], other['molecular'], atol=1e-5, rtol=1e-5)
    if initial:
        assert torch.equal(out['logits'], teacher), ('Initialization changed GPN', (out['logits']-teacher).abs().max())
    return float((out['logits']-teacher).abs().max())


def train(run, smoke=False, tag='smoke'):
    cfg = config(run)
    if smoke:
        cfg.update(experiment=run+'_'+tag, max_steps=6, batch_size=4, validation_batches=2)
    torch.set_num_threads(4); torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    out = RES/cfg['experiment']; out.mkdir(exist_ok=True)
    assert not (out/'ckpt/last.pt').exists(), 'Refuse accidental restart'
    (out/'ckpt').mkdir(exist_ok=True); (out/'logs').mkdir(exist_ok=True)
    write_run_info(out, cfg)
    model = ReliableCandidate(cfg, with_teacher=True).cuda().train()
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [dict(params=[p for n,p in parameters if not n.startswith(('seq.', 'star.'))], lr=cfg['lr']),
              dict(params=[p for n,p in parameters if n.startswith('seq.')], lr=cfg['lr_backbone']),
              dict(params=[p for n,p in parameters if n.startswith('star.')], lr=cfg['lr_lora'])]
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    # Parameter-count differences must not change data/strand/corruption draws.
    torch.manual_seed(cfg['seed']+1); np.random.seed(cfg['seed']+1)
    ds = ReliableData('train'); val_ds = ReliableData('val')
    aa = ds.anchors
    weights = np.where(aa, cfg['anchor_sampling']/aa.sum(), (1-cfg['anchor_sampling'])/(~aa).sum())
    sampler = WeightedRandomSampler(torch.tensor(weights), cfg['max_steps']*cfg['batch_size'], replacement=True,
                                  generator=torch.Generator().manual_seed(cfg['seed']))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], sampler=sampler, num_workers=2, pin_memory=True, persistent_workers=True)
    val = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
    logs = []; t0 = time.monotonic(); first_batch = None
    original = model.star.head_out.weight.detach().clone()
    for step, batch in enumerate(loader, 1):
        b = {k:v.cuda(non_blocking=True) for k,v in batch.items()}
        if step == 1:
            first_batch = b
            check_invariance(model, b, initial=True)
            frozen_names = [n for n,p in model.star.named_parameters() if p.requires_grad]
            assert all('.parametrizations.weight.0.' in n for n in frozen_names)
            assert bool(frozen_names) == bool(cfg['lora_rank'])
            print(json.dumps(dict(stage='initialized',trainable_parameters=sum(p.numel() for _,p in parameters),
                                  train_positions=len(ds),anchor_positions=int(aa.sum()),star_trainable=frozen_names)),flush=True)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = objectives(model, b, cfg, gradient_check=(step==4))
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for _,p in parameters], 1.)
        assert torch.isfinite(gn) and torch.isfinite(loss)
        optimizer.step()
        # Warmup-free continuation with a mild cosine decay; lower backbone LR.
        frac = .2+.8*.5*(1+np.cos(np.pi*step/cfg['max_steps']))
        for group, lr in zip(optimizer.param_groups, [cfg['lr'], cfg['lr_backbone'], cfg['lr_lora']]):
            group['lr'] = lr*frac
        if step==1 or step==4 or step%20==0 or smoke:
            row = dict(step=step, **stats, grad_norm=float(gn), seconds_per_step=(time.monotonic()-t0)/step,
                       peak_gb=torch.cuda.max_memory_allocated()/1e9)
            logs.append(row); pl.DataFrame(logs, infer_schema_length=None).write_csv(out/'logs/train.tsv', separator='\t')
            print(json.dumps(row),flush=True)
        stop = time.monotonic()-t0 > cfg['max_hours']*3600
        if step%cfg['save_every']==0 or step==cfg['max_steps'] or stop:
            model.eval(); check_invariance(model, first_batch)
            torch.save(dict(config=cfg, weights=model.trainable_weights(), step=step,
                            elapsed_seconds=time.monotonic()-t0), out/'ckpt/last.pt.tmp')
            os.replace(out/'ckpt/last.pt.tmp', out/'ckpt/last.pt')
            # Atomic files allow the evaluation watcher to start immediately.
            path = out/'ckpt'/f'step{step:06d}.pt'
            torch.save(dict(config=cfg, weights=model.trainable_weights(), step=step), str(path)+'.tmp')
            os.replace(str(path)+'.tmp', path)
            values = []
            with torch.no_grad():
                for j, vb in enumerate(val):
                    if j==cfg['validation_batches']: break
                    _, vs = objectives(model, {k:v.cuda() for k,v in vb.items()}, cfg, corrupt=False)
                    values.append(vs)
            pl.DataFrame(values).write_csv(out/'logs'/f'validation_{step:06d}.tsv', separator='\t')
            assert torch.equal(original, model.star.head_out.weight)
            model.train()
        if stop or step==cfg['max_steps']: break
    (out/'completion.json').write_text(json.dumps(dict(step=step, elapsed_seconds=time.monotonic()-t0,
        trainable_parameters=sum(p.numel() for _,p in parameters), no_benchmark_outcomes=True,
        original_GPN_head_unchanged=True, reference_invariance_checked=True), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('run', choices=ARMS); p.add_argument('--smoke', action='store_true')
    p.add_argument('--tag', default='smoke'); a = p.parse_args()
    train(a.run, a.smoke, a.tag)
