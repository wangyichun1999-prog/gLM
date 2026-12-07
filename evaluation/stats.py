"""Shared metrics + paired bootstrap for thesis v2 figures (2026-12-02).

Resampling units (thesis_requests/00_START.md §2.3):
  TraitGym  -> match_group (cluster bootstrap, multiplicity kept)
  QTL       -> variant
  MPRA      -> element (metric = mean over elements of within-element AUROC)
All functions: higher score = more likely positive. B default 1000, seed fixed.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

B_DEFAULT = 1000
SEED = 20261202

def ap(y, s):
    m = np.isfinite(s)
    return float(average_precision_score(y[m], s[m]))

def pearson(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])

def mpra_auroc(y, s, element):
    """Mean over elements of within-element AUROC (elements with both classes only)."""
    vals = []
    for e in np.unique(element):
        m = (element == e) & np.isfinite(s)
        if 0 < y[m].sum() < m.sum():
            vals.append(roc_auc_score(y[m], s[m]))
    return float(np.mean(vals))

def _cluster_index(groups, rng):
    """Indices for one cluster-bootstrap draw (resample clusters with replacement, keep multiplicity)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    pick = rng.integers(0, len(uniq), len(uniq))
    return np.concatenate([members[k] for k in pick])

def _precompute_members(groups):
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    return [order[bounds[k]:bounds[k + 1]] for k in range(len(uniq))]

def boot(metric, y, scores, groups=None, B=B_DEFAULT, seed=SEED, extra=None):
    """Point estimates and 95% percentile CIs for metric(y, s[, extra]) for each score in `scores`
    (dict name->array), plus paired differences vs the first score. Same resample for all scores.
    groups=None -> resample variants. Returns dict with 'est', 'ci', 'diff', 'diff_ci', 'p_le0'."""
    rng = np.random.default_rng(seed)
    names = list(scores)
    f = (lambda yy, ss, ee: metric(yy, ss, ee)) if extra is not None else (lambda yy, ss, ee: metric(yy, ss))
    est = {k: f(y, scores[k], extra) for k in names}
    members = _precompute_members(groups) if groups is not None else None
    draws = {k: [] for k in names}
    for _ in range(B):
        if members is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[k] for k in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        ee = extra[idx] if extra is not None else None
        for k in names:
            draws[k].append(f(yy, scores[k][idx], ee))
    D = {k: np.array(v) for k, v in draws.items()}
    base = names[0]
    out = {'est': est, 'ci': {k: tuple(np.percentile(D[k], [2.5, 97.5])) for k in names},
           'diff': {k: est[k] - est[base] for k in names},
           'diff_ci': {k: tuple(np.percentile(D[k] - D[base], [2.5, 97.5])) for k in names},
           'p_le0': {k: float(np.mean((D[k] - D[base]) <= 0)) for k in names}, 'n_boot': len(D[base])}
    return out

def boot_pearson(x_by_name, y, B=B_DEFAULT, seed=SEED):
    """Pearson r of each score with effect y (positives only, pass pre-masked arrays); paired vs first."""
    rng = np.random.default_rng(seed)
    names = list(x_by_name)
    est = {k: pearson(x_by_name[k], y) for k in names}
    D = {k: [] for k in names}
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        for k in names:
            D[k].append(pearson(x_by_name[k][idx], y[idx]))
    D = {k: np.array(v) for k, v in D.items()}
    base = names[0]
    return {'est': est, 'ci': {k: tuple(np.percentile(D[k], [2.5, 97.5])) for k in names},
            'diff': {k: est[k] - est[base] for k in names},
            'diff_ci': {k: tuple(np.percentile(D[k] - D[base], [2.5, 97.5])) for k in names}}

def boot_mpra(y, scores, element, B=B_DEFAULT, seed=SEED):
    """Element-level bootstrap of mean within-element AUROC; paired vs first score."""
    rng = np.random.default_rng(seed)
    names = list(scores)
    els = np.unique(element)
    per = {k: {} for k in names}
    for e in els:
        m = element == e
        if 0 < y[m].sum() < m.sum():
            for k in names:
                mm = m & np.isfinite(scores[k])
                per[k][e] = roc_auc_score(y[mm], scores[k][mm])
    valid = [e for e in els if e in per[names[0]]]
    A = {k: np.array([per[k][e] for e in valid]) for k in names}
    est = {k: float(A[k].mean()) for k in names}
    D = {k: [] for k in names}
    for _ in range(B):
        pick = rng.integers(0, len(valid), len(valid))
        for k in names:
            D[k].append(A[k][pick].mean())
    D = {k: np.array(v) for k, v in D.items()}
    base = names[0]
    return {'est': est, 'ci': {k: tuple(np.percentile(D[k], [2.5, 97.5])) for k in names},
            'diff': {k: est[k] - est[base] for k in names},
            'diff_ci': {k: tuple(np.percentile(D[k] - D[base], [2.5, 97.5])) for k in names},
            'n_elements': len(valid), 'per_element': {k: dict(zip(valid, A[k])) for k in names}}
