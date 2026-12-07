"""Reliable-anchor candidate coupling, with internal exchange and optional LoRA.

No reference-allele indicator is an input. All four molecular candidates are
constructed symmetrically; the GPN target nucleotide is masked in both inputs.
"""
import copy
import math
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from glm.model.candidate_molecular import CandidateModel, N_FEATURE, N_DNASE

ARMS = {
    'E168_reliable_candidate': dict(internal_exchange=False, lora_rank=0),
    'E169_reliable_internal': dict(internal_exchange=True, lora_rank=0),
    'E170_reliable_lora': dict(internal_exchange=True, lora_rank=8),
}
DATA_NAME = 'E168_E170_reliable_data'


def config(run):
    return dict(experiment=run, seq_run='E140_ss_A_atlas', seq_ckpt='epoch113.pt',
                star_base='gpn-star-hg38-m447-200m', train_seq_layers=2,
                candidate_data='E166_E167_fullmsa_data', data=DATA_NAME,
                seed=168, max_steps=6000, batch_size=16, max_hours=6,
                save_every=2000, validation_batches=32, lr=2e-4,
                lr_backbone=5e-6, lr_lora=2e-5, tf_weight=2.07,
                atlas_weight=.528, molecular_retention=.2, effect_retention=.1,
                teacher_weight=1., reference_weight=.1, full_anchor_weight=.5,
                anchor_sampling=.5, corruption_probability=.5,
                **ARMS[run])


class LowRankWeight(nn.Module):
    """Parametrization also covers optimized GPN code that reads .weight directly."""
    def __init__(self, out_features, in_features, rank):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, in_features))
        self.b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.enabled = True

    def forward(self, original):
        return original + self.b @ self.a if self.enabled else original


class MolecularExchange(nn.Module):
    def __init__(self, h=1024, d=128):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, d))
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, h)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, context, tokens):
        q = self.q(context)
        weights = torch.softmax((q[:, None]*self.k(tokens)).sum(-1)/math.sqrt(q.shape[-1]), -1)
        return self.out((weights[..., None]*self.v(tokens)).sum(1))


class ReliableCandidate(CandidateModel):
    def __init__(self, cfg, with_teacher=False):
        super().__init__(cfg, with_star=True)
        self.teacher_seq = copy.deepcopy(self.seq).requires_grad_(False).eval() if with_teacher else None
        self.lora_modules = []
        if cfg['lora_rank']:
            for layer in self.star.layers[-2:]:
                for name in ['row_q', 'row_v', 'col_q', 'col_v']:
                    linear = getattr(layer, name)
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(cfg['seed']+len(self.lora_modules))
                        adapter = LowRankWeight(linear.out_features, linear.in_features, cfg['lora_rank'])
                    parametrize.register_parametrization(linear, 'weight', adapter)
                    self.lora_modules.append(adapter)
        self.fusion = nn.ModuleDict({
            'token': nn.Sequential(nn.Linear(N_FEATURE*2, 128), nn.GELU()),
            'quality': nn.Sequential(nn.Linear(8, 128), nn.GELU()),
            'to_state': nn.Linear(128, N_DNASE+1011),
            'to_atlas': nn.Linear(128, 30),
        })
        for name in ['to_state', 'to_atlas']:
            nn.init.zeros_(self.fusion[name].weight); nn.init.zeros_(self.fusion[name].bias)
        self.exchanges = nn.ModuleList([MolecularExchange(), MolecularExchange()]) if cfg['internal_exchange'] else nn.ModuleList()
        labels = self.star.info.labels
        size = np.bincount(labels)
        weights = 1. / size[labels]
        weights[labels == labels[0]] = 0  # exclude the target's clade, as in GPN
        self.register_buffer('species_weight', torch.tensor(weights, dtype=torch.float32), persistent=False)
        distance = self.star.info.pairwise[0]
        order = sorted((c for c in range(len(size)) if c != labels[0]),
                       key=lambda c: float(distance[labels == c].mean()))
        self.register_buffer('nearest_clades', torch.tensor(order[:3]), persistent=False)
        self.register_buffer('human_distance', torch.tensor(distance, dtype=torch.float32), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        if self.teacher_seq is not None:
            self.teacher_seq.eval()
        return self

    @contextmanager
    def original_star(self):
        before = [x.enabled for x in self.lora_modules]
        for x in self.lora_modules:
            x.enabled = False
        try:
            yield
        finally:
            for x, old in zip(self.lora_modules, before):
                x.enabled = old

    @torch.no_grad()
    def teacher_candidates(self, seq, pos):
        assert self.teacher_seq is not None
        current = self.seq
        try:
            self.seq = self.teacher_seq
            return self.candidates(seq, pos)
        finally:
            self.seq = current

    def masked_msa(self, seq, msa, pos):
        m = msa.clone().long()
        m[:, :, 0] = torch.where(seq[:, 47:303] < 4, seq[:, 47:303]+1, 0)
        m[torch.arange(len(seq), device=seq.device), pos-47, 0] = 5
        return m

    def corrupt(self, msa, pos, selected, wide):
        """Remove nearest three clades, or all nonhuman clades, at target +/- 3 bp."""
        m = msa.clone()
        labels = self.star.clade_labels
        three = (labels[:, None] == self.nearest_clades[None]).any(-1)
        all_nonhuman = torch.arange(len(labels), device=msa.device) != 0
        species = torch.where(wide[:, None], all_nonhuman[None], three[None]) & selected[:, None]
        positions = (torch.arange(256, device=m.device)[None]-(pos-47)[:, None]).abs() <= 3
        m.masked_fill_(positions[..., None] & species[:, None], 5)
        return m

    def quality(self, msa, pos):
        site = msa[torch.arange(len(msa), device=msa.device), pos-47]
        valid = (site >= 1) & (site <= 4)
        weighted = valid.float()*self.species_weight
        alleles = F.one_hot((site-1).clamp(0, 3), 4).float()*weighted[..., None]

        def freq(sl):
            counts = alleles[:, sl].sum(1)
            p = counts/counts.sum(-1, keepdim=True).clamp_min(1e-6)
            entropy = -(p*p.clamp_min(1e-8).log()).sum(-1)/math.log(4)
            return p, entropy

        pn, hn = freq(slice(1, 243)); pf, hf = freq(slice(243, None))
        _, ha = freq(slice(1, None))
        pm = (pn+pf)/2
        js = .5*((pn*(pn.clamp_min(1e-8)/pm.clamp_min(1e-8)).log()).sum(-1)
                 +(pf*(pf.clamp_min(1e-8)/pm.clamp_min(1e-8)).log()).sum(-1))/math.log(2)
        dist = (weighted*self.human_distance).sum(-1)/weighted.sum(-1).clamp_min(1e-6)
        return torch.stack([valid[:, 1:243].float().mean(-1), valid[:, 243:].float().mean(-1),
                            weighted.sum(-1)/self.species_weight.sum(), hn, hf, ha,
                            js, dist/self.human_distance.max()], -1)

    def tokens(self, features):
        absolute = ((features-self.feature_mean)/self.feature_std).clamp(-8, 8)
        delta = ((features-features.mean(1, keepdim=True))/self.difference_std).clamp(-10, 10)
        return self.fusion['token'](torch.cat([absolute, delta], -1))

    def star_context(self, msa, pos, tokens=None, adapted=True):
        star = self.star
        species = torch.zeros((len(msa), 1), dtype=torch.long, device=msa.device)
        ix = torch.arange(len(msa), device=msa.device)
        # Frozen first 14 layers never retain a training graph.
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            x = star.target_embed(msa[:, :, :1])
            src = star.pool(msa).to(torch.bfloat16)
            half = star.rope_table.shape[1]//2
            sin, cos = star.rope_table[:256, :half], star.rope_table[:256, half:]
            biases = star.col_bias(species)
            for j, layer in enumerate(star.layers[:-2]):
                x = layer(x, src, sin, cos, biases[j])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for k, layer in enumerate(star.layers[-2:]):
                if adapted and self.cfg['internal_exchange']:
                    h = x[ix, pos-47, 0]
                    addition = self.exchanges[k](h, tokens)
                    delta = torch.zeros_like(x)
                    delta[ix, pos-47, 0] = addition.to(x.dtype)
                    x = x+delta
                x = layer(x, src, sin, cos, biases[-2+k])
            h = x[ix, pos-47, 0]
            p = star.head_out(star.head_ln(F.gelu(star.head_dense(h))))[:, 1:5]
        return h.float(), p.float()

    @torch.no_grad()
    def teacher_evolution(self, seq, msa, pos):
        m = self.masked_msa(seq, msa, pos)
        with self.original_star():
            h, p = self.star_context(m, pos, adapted=False)
        return h, p, m

    def forward(self, seq, msa, pos, features=None, pm=None, atlas=None):
        if features is None:
            features, pm, atlas = self.candidates(seq, pos)
        tokens = self.tokens(features)
        h, base = self.star_context(msa, pos, tokens=tokens)
        common = self.decoder['context'](h)+self.fusion['quality'](self.quality(msa, pos))
        # Molecular loss now also trains the GPN context/LoRA through this path.
        joined = tokens*(1+torch.tanh(common[:, None])) + common[:, None]
        updated_pm = pm+self.fusion['to_state'](F.gelu(joined))
        updated_atlas = atlas+self.fusion['to_atlas'](F.gelu(joined)).reshape(len(seq), 4, 3, 10)
        updated_features = torch.cat([updated_pm, updated_atlas.mean(2), updated_atlas.amax(2),
                                      updated_atlas.std(2, unbiased=False)], -1)
        p, r = self.decode(updated_features, h, base)
        return dict(logits=p, residual=r, molecular=updated_pm, atlas=updated_atlas,
                    features=updated_features, context=h, star_logits=base)


def load_model(run, checkpoint='last.pt', device='cuda', with_teacher=False):
    from glm.paths import RES
    ck = torch.load(RES/run/'ckpt'/checkpoint, map_location='cpu', weights_only=False)
    model = ReliableCandidate(ck['config'], with_teacher=with_teacher)
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    assert set(ck['weights']) == expected, (set(ck['weights'])-expected, expected-set(ck['weights']))
    model.load_state_dict(ck['weights'], strict=False)
    return model.to(device).eval(), ck
