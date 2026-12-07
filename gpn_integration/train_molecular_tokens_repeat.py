"""E172 = seed replicate of Codex's E169_reliable_internal (thesis v2 §2.6, 2026-12-02).

Does not modify Codex's code: registers a new arm name with E169's exact arm settings and only changes the seed
(168 -> 1169), then calls Codex's own training entry point. Evaluation uses glm.eval.reliable_candidate unchanged
(model config is read from the checkpoint). Usage: python e172_seed_replicate.py [--smoke]
"""
import sys
import glm.model.reliable_candidate as M
import glm.train.reliable_candidate as T
RUN = 'E172_reliable_internal_seed2'
M.ARMS[RUN] = dict(M.ARMS['E169_reliable_internal'])
_orig = M.config
def config(run):
    c = _orig(run)
    if run == RUN:
        c['seed'] = 1169
        c['replicate_of'] = 'E169_reliable_internal'
    return c
M.config = config; T.config = config
T.train(RUN, smoke='--smoke' in sys.argv, tag='smoke')
