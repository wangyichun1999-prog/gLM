"""Candidate-symmetric molecular bottleneck for one evolutionary base distribution.

Every learned candidate correction passes through measured-task predictions.
No reference indicator or candidate-specific free logit branch is provided.
"""
import types
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from glm.paths import DATA, RES
from glm.model.unified import UnifiedModel
from glm.model.gpnstar import load_pretrained
from glm.train.mlm import build_model

N_DNASE, N_TF, N_FEATURE = 1321, 1011, 2362
DATA_NAME = 'E162_E164_candidate_data'
ARMS = {
    'E162_candidate_frozen': dict(train_seq_layers=0, anchor_weight=1.),
    'E163_candidate_joint': dict(train_seq_layers=2, anchor_weight=1.),
    'E164_candidate_joint_relaxed': dict(train_seq_layers=2, anchor_weight=.1),
    'E166_candidate_fullmsa_frozen': dict(train_seq_layers=0, anchor_weight=1., candidate_data='E166_E167_fullmsa_data', validation_batches=64),
    'E167_candidate_fullmsa_joint': dict(train_seq_layers=2, anchor_weight=1., candidate_data='E166_E167_fullmsa_data', validation_batches=64),
}

def config(run):
    return dict(experiment=run, seq_run='E140_ss_A_atlas', seq_ckpt='epoch113.pt',
                star_base='gpn-star-hg38-m447-200m', seed=162, max_steps=6000,
                batch_size=16, max_hours=3, save_every=2000, lr=3e-4,
                lr_backbone=1e-5, tf_weight=2.07, atlas_weight=.528,
                prediction_retention=.05, **ARMS[run])

class CandidateModel(nn.Module):
    def __init__(self, cfg, with_star=False, load_scales=True):
        super().__init__()
        self.cfg = cfg
        ck = torch.load(RES/cfg['seq_run']/'ckpt'/cfg['seq_ckpt'], map_location='cpu', weights_only=False)
        assert ck['epoch'] == 113
        self.seq = build_model(ck['config'])
        self.seq.load_state_dict(ck['model'])
        self.seq.requires_grad_(False)
        if cfg['train_seq_layers']:
            for layer in self.seq.layers[-cfg['train_seq_layers']:]:
                layer.requires_grad_(True)
            self.seq.mol_head.requires_grad_(True)
            self.seq.atlas_head.requires_grad_(True)
        self.seq_forward = types.MethodType(UnifiedModel.seq_forward, self)
        self.star = load_pretrained(DATA/'pretrained/gpn_star'/cfg['star_base']) if with_star else None
        if self.star is not None:
            self.star.requires_grad_(False).eval()
        d = 128
        self.decoder = nn.ModuleDict({
            'context': nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d), nn.GELU()),
            'background': nn.Sequential(nn.Linear(N_FEATURE, d), nn.GELU()),
            'absolute': nn.Linear(N_FEATURE, d),
            'difference': nn.Linear(N_FEATURE, d),
            'energy': nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)),
        })
        nn.init.zeros_(self.decoder['energy'][-1].weight)
        nn.init.zeros_(self.decoder['energy'][-1].bias)
        self.register_buffer('feature_mean', torch.zeros(N_FEATURE))
        self.register_buffer('feature_std', torch.ones(N_FEATURE))
        self.register_buffer('difference_std', torch.ones(N_FEATURE))
        if load_scales:
            z = np.load(RES/cfg.get('candidate_data', DATA_NAME)/'scales.npz')
            for key in ['feature_mean', 'feature_std', 'difference_std']:
                getattr(self, key).copy_(torch.from_numpy(z[key]))

    def train(self, mode=True):
        super().train(mode)
        self.seq.eval()  # deterministic candidate comparison; gradients remain enabled
        if self.star is not None:
            self.star.eval()
        return self

    def candidates(self, seq, pos):
        """The observed base is overwritten identically for all input references."""
        b = len(seq)
        x = seq.repeat_interleave(4, 0).clone()
        pp = pos.repeat_interleave(4)
        ix = torch.arange(4*b, device=x.device)
        x[ix, pp] = torch.arange(4, device=x.device).repeat(b)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden, _ = self.seq_forward(x, return_mol=False)
        # Preserve small allele differences when decoding molecular outputs.
        with torch.autocast('cuda', enabled=False):
            pm = self.seq.mol_head(hidden.float())
            pm = torch.cat([pm[:, :N_DNASE], pm[:, 4*N_DNASE:4*N_DNASE+N_TF]], -1).reshape(b, 4, -1)
            atlas = self.seq.atlas_head(hidden[ix, pp].float()).reshape(b, 4, 3, 10)
            features = torch.cat([pm, atlas.mean(2), atlas.amax(2), atlas.std(2, unbiased=False)], -1)
        assert features.shape[-1] == N_FEATURE
        return features, pm, atlas

    def decode(self, features, context, base_logits):
        """Same scalar energy function for every candidate, with no allele label input."""
        mean = features.mean(1, keepdim=True)
        absolute = ((features-self.feature_mean)/self.feature_std).clamp(-8, 8)
        delta = ((features-mean)/self.difference_std).clamp(-10, 10)
        bg = ((mean[:, 0]-self.feature_mean)/self.feature_std).clamp(-8, 8)
        common = self.decoder['context'](context.float()) + self.decoder['background'](bg)
        candidate = self.decoder['absolute'](absolute) + self.decoder['difference'](delta)
        coupled = candidate*(1+torch.tanh(common[:, None])) + common[:, None]
        r = self.decoder['energy'](coupled).squeeze(-1)
        r = r-r.mean(1, keepdim=True)
        return base_logits.float()+r, r

    @torch.no_grad()
    def evolution(self, seq, msa, pos):
        assert self.star is not None
        m = msa.clone().long()
        m[:, :, 0] = torch.where(seq[:, 47:303] < 4, seq[:, 47:303]+1, 0)
        ix = torch.arange(len(seq), device=seq.device)
        m[ix, pos-47, 0] = 5
        species = torch.zeros((len(seq), 1), dtype=torch.long, device=seq.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = self.star(m[:, :, :1], m, species, return_hidden=True)[ix, pos-47, 0]
            p = self.star.head_out(self.star.head_ln(F.gelu(self.star.head_dense(h))))[:, 1:5]
        return h.float(), p.float()

    def trainable_weights(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
