"""Phylogenetic likelihood head (PhyloGPN-style, from E034): alignment used only in the training loss; inference is single-sequence.

Per position the model outputs F81 parameters (stationary pi, rate multiplier mu); loss = alignment-column NLL on the species tree given the human base,
via level-vectorized Felsenstein pruning on an NJ tree from GPN-Star M447 distances. Score: log pi_alt - log pi_ref; log mu = site conservation.
"""
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from glm import paths

PAIRWISE = str(paths.DATA / "raw/gpn_star_m447_phylo/phylo_dist/pairwise.npy")
ANNOT = str(paths.DATA / "annot")
N_PRIMATE = 243  # M447 columns 0-242 are primates (0 = human)


def neighbor_joining(d: np.ndarray) -> tuple[list[tuple[int, int, float]], int]:
    """d (n, n) distance matrix -> edges [(u, v, length)] of an unrooted binary tree; leaves 0..n-1, internal nodes n..; returns (edges, n_nodes)."""
    d = d.astype(np.float64).copy()
    active = list(range(len(d)))
    ids = list(range(len(d)))  # active index -> node id
    dist = {(i, j): d[i, j] for i in range(len(d)) for j in range(len(d))}
    edges, nxt = [], len(d)
    D = d.copy()
    while len(active) > 2:
        n = len(active)
        sub = D[np.ix_(active, active)]
        r = sub.sum(1)
        q = (n - 2) * sub - r[:, None] - r[None, :]
        np.fill_diagonal(q, np.inf)
        a, b = np.unravel_index(np.argmin(q), q.shape)
        ia, ib = active[a], active[b]
        la = 0.5 * sub[a, b] + (r[a] - r[b]) / (2 * (n - 2))
        lb = sub[a, b] - la
        u = nxt
        nxt += 1
        edges += [(u, ids[ia], max(la, 0.0)), (u, ids[ib], max(lb, 0.0))]
        new = 0.5 * (D[ia] + D[ib] - sub[a, b])  # distance from the new node to the rest (written to row / col ia)
        D[ia], D[:, ia] = new, new
        D[ia, ia] = 0.0
        ids[ia] = u
        active.remove(ib)
    ia, ib = active
    edges.append((ids[ia], ids[ib], max(D[ia, ib], 0.0)))
    del dist
    return edges, nxt


@dataclass
class Tree:
    """Binary tree rooted at leaf 0 (human), pruning organized by level. leaf_cols: storage column (OrthologStore k) of leaves 1.."""
    leaf_cols: np.ndarray        # (n_leaf - 1,): leaf i (i >= 1) -> storage column
    levels: list                 # per level (node, child 1, child 2, branch len 1, branch len 2), bottom-up
    root_child: int              # the only neighbor of the human leaf
    root_len: float
    n_nodes: int
    n_leaf: int


def build_tree(store_species: pl.DataFrame, which: str) -> Tree:
    """store_species: OrthologStore species.parquet (k, m447, dist). which = mam (all stored species) | pri (primates only)."""
    sp = store_species if which == "mam" else store_species.filter(pl.col("m447") < N_PRIMATE)
    assert which in ("mam", "pri") and sp.height >= 2
    m447 = np.concatenate([[0], sp["m447"].to_numpy()])
    pw = np.load(PAIRWISE)[np.ix_(m447, m447)]
    edges, n_nodes = neighbor_joining(pw)
    adj = [[] for _ in range(n_nodes)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    assert len(adj[0]) == 1
    root_child, root_len = adj[0][0]
    parent, children, length = {root_child: 0}, {}, {root_child: root_len}
    order, stack = [], [root_child]
    while stack:  # orient edges downward from the human neighbor
        u = stack.pop()
        order.append(u)
        children[u] = [v for v, _ in adj[u] if v != parent[u]]
        for v, w in adj[u]:
            if v != parent[u]:
                parent[v], length[v] = u, w
                stack.append(v)
    n_leaf = len(m447)
    height = {}
    for u in reversed(order):
        height[u] = 0 if u < n_leaf else 1 + max(height[c] for c in children[u])
    levels = []
    for h in range(1, max(height.values()) + 1):
        us = [u for u in order if u >= n_leaf and height[u] == h]
        assert all(len(children[u]) == 2 for u in us)
        levels.append((np.array(us), np.array([children[u][0] for u in us]), np.array([children[u][1] for u in us]),
                       np.array([length[children[u][0]] for u in us], np.float32), np.array([length[children[u][1]] for u in us], np.float32)))
    return Tree(leaf_cols=sp["k"].to_numpy(), levels=levels, root_child=root_child, root_len=float(root_len), n_nodes=n_nodes, n_leaf=n_leaf)


def f81_params(out: torch.Tensor):
    """Head output (..., 5) -> (log pi (..., 4), mu (...,), beta (...,))."""
    logpi = F.log_softmax(out[..., :4].float(), dim=-1)
    mu = F.softplus(out[..., 4].float())
    beta = 1.0 / (1.0 - logpi.exp().pow(2).sum(-1)).clamp(min=1e-4)
    return logpi, mu, beta


def phylo_nll(out: torch.Tensor, human: torch.Tensor, cols: torch.Tensor, tree: Tree) -> tuple[torch.Tensor, torch.Tensor]:
    """out (P, 5); human (P,) human base 0-3; cols (P, n_store) storage-column tokens (>= 4 = missing).
    Returns (per-position NLL / n aligned leaves (P,), n aligned leaves (P,))."""
    logpi, mu, beta = f81_params(out)
    pi = logpi.exp()
    rate = (beta * mu)[:, None]  # (P, 1)
    leaf_tok = cols[:, torch.as_tensor(tree.leaf_cols, device=cols.device)].long()  # (P, n_leaf − 1)
    obs = leaf_tok < 4
    L = torch.where(obs[..., None], F.one_hot(leaf_tok.clamp(max=3), 4).float(), torch.ones(1, device=out.device))
    nodes = [None] * tree.n_nodes
    for i in range(1, tree.n_leaf):
        nodes[i] = L[:, i - 1]
    logscale = torch.zeros(len(out), device=out.device)

    def message(part, t):  # propagate a child partial likelihood up a branch of length t
        a = torch.exp(-rate * t)
        return a * part + (1 - a) * (part * pi).sum(-1, keepdim=True)

    for us, c1, c2, t1, t2 in tree.levels:
        p1 = torch.stack([nodes[c] for c in c1], 1)  # (P, n_u, 4)
        p2 = torch.stack([nodes[c] for c in c2], 1)
        t1_, t2_ = torch.as_tensor(t1, device=out.device)[None, :, None], torch.as_tensor(t2, device=out.device)[None, :, None]
        a1, a2 = torch.exp(-rate[:, :, None] * t1_), torch.exp(-rate[:, :, None] * t2_)
        m1 = a1 * p1 + (1 - a1) * (p1 * pi[:, None]).sum(-1, keepdim=True)
        m2 = a2 * p2 + (1 - a2) * (p2 * pi[:, None]).sum(-1, keepdim=True)
        prod = m1 * m2
        s = prod.amax(-1, keepdim=True).clamp(min=1e-30)
        logscale = logscale + s.squeeze(-1).log().sum(1)
        prod = prod / s
        for j, u in enumerate(us):
            nodes[u] = prod[:, j]
    m = message(nodes[tree.root_child], tree.root_len)  # (P, 4)
    lik = m.gather(-1, human[:, None].long())[:, 0].clamp(min=1e-30)
    n_obs = obs.sum(1)
    return -(lik.log() + logscale) / n_obs.clamp(min=1), n_obs
