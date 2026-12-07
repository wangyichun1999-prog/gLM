"""Explicit molecular head (E109+): predict element state z in each biosample from sequence; readout = delta log p(z_obs | sequence).
z = 4*n_bios binary outputs [DNase, H3K4me3, H3K27ac, CTCF] x biosamples, scored with a factor likelihood (logit_j = f_j(x) + Lambda_j u,
u ~ N(0, I_K), quasi-random points) to handle correlated biosamples; optional CAGE regression, TF-binding and TSS-activity outputs follow."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from glm.data.node_features import BIT

ASSAYS = ("dnase", "h3k4me3", "h3k27ac", "ctcf")


def normal_points(m: int, k: int, seed: int = 0) -> torch.Tensor:
    """Fixed quasi-random standard normal points (m, k): scrambled Sobol + inverse normal CDF."""
    u = torch.quasirandom.SobolEngine(k, scramble=True, seed=seed).draw(m).double().clamp(1e-6, 1 - 1e-6)
    return torch.special.ndtri(u).float()


class MolHead(nn.Module):
    """Focal-block hidden (B, L, d) -> per-output logit f(x) (B, J); also holds factor loadings Lambda (J, K).
    Pooling = [attention, mean]; last layer zero-initialized with bias = prior logit (outputs start at base rates)."""

    def __init__(self, d: int, n_out: int, n_factors: int, prior_logit: float = -3.0):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(2 * d)
        self.fc1 = nn.Linear(2 * d, d)
        self.fc2 = nn.Linear(d, n_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, prior_logit)
        self.load = nn.Parameter(torch.randn(n_out, n_factors) * 0.3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a = torch.softmax((h @ self.query) / h.shape[-1] ** 0.5, dim=1)  # (B, L)
        pooled = torch.cat([(a[..., None] * h).sum(1), h.mean(1)], dim=-1)
        return self.fc2(F.gelu(self.fc1(self.norm(pooled))))


def factor_loglik(logits: torch.Tensor, z: torch.Tensor, m: torch.Tensor, load: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """logits (B, J), z (B, J) in {0, 1}, m (B, J) bool (defined outputs), load (J, K), points (M, K) -> log p(z | x) (B,) (fp32)."""
    lg = logits.float()[:, None, :] + (points.to(logits.device) @ load.float().T)[None]  # (B, M, J)
    ll = -F.binary_cross_entropy_with_logits(lg, z.float()[:, None, :].expand_as(lg), reduction="none")
    ll = (ll * m[:, None, :]).sum(-1)  # (B, M)
    return torch.logsumexp(ll, dim=1) - math.log(points.shape[0])


def mol_targets(table, idx: int, cage=None, tf=None, tss=None) -> tuple[np.ndarray, np.ndarray]:
    """z and defined-mask for element idx, each (4*n_bios [+ n_cage],). table = BiosampleTable; idx >= table.n_ccre is a non-cCRE
    window (D4_v1 conserved window). With a CageTable, CAGE log1p(TPM) targets are appended (defined for every human element)."""
    n = table.n
    z, m = np.zeros(4 * n, np.float32), np.zeros(4 * n, bool)
    m[:n] = True
    if idx < table.n_ccre:
        b = np.asarray(table.bits[idx])
        dn = (b & BIT["dnase"]) > 0
        z[:n] = dn
        for a, assay in enumerate(ASSAYS[1:], 1):
            z[a * n:(a + 1) * n] = (b & BIT[assay]) > 0
            m[a * n:(a + 1) * n] = dn & (table.avail[:, a - 1] > 0)
    for t in (cage, tf, tss):  # TF binding and TSS activity (E130) are also defined for every human element
        if t is not None:
            z = np.concatenate([z, t.targets(idx)])
            m = np.concatenate([m, np.ones(t.n, bool)])
    return z, m


def cage_mse(pred: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Per-row mean of 0.5*(y - yhat)^2 over defined outputs (B,) (fp32)."""
    e = 0.5 * (pred.float() - y.float()) ** 2 * m
    return e.sum(1) / m.sum(1).clamp(min=1)


def tf_bce(logits: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Per-row mean BCE over defined outputs (B,) (fp32)."""
    e = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="none") * m
    return e.sum(1) / m.sum(1).clamp(min=1)


def effective_n(table, n_rows: int = 200_000, seed: int = 0) -> float:
    """Effective number of independent DNase high/low observations across biosamples: participation ratio (sum l)^2 / sum l^2
    of the correlation eigenvalues (n_rows random cCREs); ~4.5 for 1,321 biosamples. Diagnostic only (composite-likelihood mol_cl)."""
    idx = np.sort(np.random.default_rng(seed).choice(table.n_ccre, min(n_rows, table.n_ccre), replace=False))
    x = (np.asarray(table.bits[idx]) & BIT["dnase"]).astype(np.float32)
    x -= x.mean(0)
    sd = x.std(0)
    x /= np.where(sd > 0, sd, 1)
    ev = np.linalg.eigvalsh((x.T @ x) / len(x))
    return float(ev.sum() ** 2 / (ev ** 2).sum())

