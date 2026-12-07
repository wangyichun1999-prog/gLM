"""Frozen GPN + molecular encoder with explicit trainable interaction (E150-E153).

Both base encoders stay in eval mode. The adapter consumes their position
representations AND base prediction / molecular prediction vectors. Its shared
two-layer sequence module changes molecular logits and (in bidirectional arms)
the four-base distribution. Zero output initialization preserves both baselines.
"""
import types
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from glm.paths import DATA, RES
from glm.model.gpnstar import load_pretrained
from glm.model.unified import UnifiedModel
from glm.train.mlm import build_model


class EvidenceFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        ck = torch.load(RES / cfg['seq_run'] / 'ckpt' / cfg['seq_ckpt'], map_location='cpu', weights_only=False)
        assert int(ck['epoch']) == cfg['seq_epoch'], (ck['epoch'], cfg)
        self.seq_cfg = ck['config']
        self.seq = build_model(self.seq_cfg)
        self.seq.load_state_dict(ck['model'])
        self.star = load_pretrained(DATA / 'pretrained/gpn_star' / cfg['star_base'])
        self.seq.requires_grad_(False); self.star.requires_grad_(False)
        self.seq.eval(); self.star.eval()
        self.seq_forward = types.MethodType(UnifiedModel.seq_forward, self)
        d, sm, se = cfg['adapter_dim'], self.seq.cfg.d_model, self.star.cfg.hidden_size
        layer = nn.TransformerEncoderLayer(d, 4, 2*d, dropout=.1, activation='gelu', batch_first=True, norm_first=True)
        self.adapter = nn.ModuleDict({
            'mol_position': nn.Sequential(nn.LayerNorm(sm), nn.Linear(sm, d)),
            'evo_position': nn.Sequential(nn.LayerNorm(se), nn.Linear(se, d)),
            'mol_prediction': nn.Sequential(nn.LayerNorm(self.seq.cfg.mol_out), nn.Linear(self.seq.cfg.mol_out, d)),
            'evo_prediction': nn.Linear(4, d),
            'interaction': nn.TransformerEncoder(layer, 2, enable_nested_tensor=False),
            'mol_delta': nn.Linear(d, sm), 'base_delta': nn.Linear(d, 4),
        })
        for name in ['mol_delta', 'base_delta']:
            nn.init.zeros_(self.adapter[name].weight); nn.init.zeros_(self.adapter[name].bias)

    def train(self, mode=True):
        super().train(mode); self.seq.eval(); self.star.eval()
        return self

    @torch.no_grad()
    def frozen(self, seq, msa):
        hm, pm = self.seq_forward(seq, return_mol=True)
        target = msa[:, :, :1].long()
        species = torch.zeros((len(seq), 1), dtype=torch.long, device=seq.device)
        he = self.star(target, msa.long(), species, return_hidden=True)[:, :, 0]
        pe = self.star.head_out(self.star.head_ln(F.gelu(self.star.head_dense(he))))[..., 1:5]
        return hm, pm, he, pe

    def forward(self, seq, msa):
        hm, pm, he, pe = self.frozen(seq, msa)
        z = self.adapter['mol_position'](hm[:, 47:303]) + self.adapter['mol_prediction'](pm).unsqueeze(1)
        if self.cfg['use_evolution']:
            z = z + self.adapter['evo_position'](he) + self.adapter['evo_prediction'](F.log_softmax(pe.float(), -1).to(he.dtype))
        z = self.adapter['interaction'](z)
        dm = self.adapter['mol_delta'](z)
        hm_new = torch.cat([hm[:, :47], hm[:, 47:303] + dm, hm[:, 303:]], 1)
        pm_new = self.seq.mol_head(hm_new)
        q = F.softmax(pe.float(), -1)
        uncertainty = -(q * q.clamp_min(1e-8).log()).sum(-1) / 1.38629436112
        de = self.cfg['max_logit_delta'] * torch.tanh(self.adapter['base_delta'](z).float() / self.cfg['max_logit_delta'])
        de = de - de.mean(-1, keepdim=True)
        enabled = float(self.cfg['train_evolution'])
        pe_new = pe.float() + enabled * uncertainty.square().unsqueeze(-1) * de
        return {'molecular': pm_new, 'base_molecular': pm, 'evolution': pe_new,
                'base_evolution': pe, 'uncertainty': uncertainty, 'residual': enabled * uncertainty.square().unsqueeze(-1) * de}


def load_adapter(run, checkpoint='last.pt', device='cuda'):
    path = Path(run)
    if not path.is_absolute(): path = RES / path
    ck = torch.load(path / 'ckpt' / checkpoint, map_location='cpu', weights_only=False)
    model = EvidenceFusion(ck['config'])
    model.adapter.load_state_dict(ck['adapter'])
    return model.to(device).eval(), ck
