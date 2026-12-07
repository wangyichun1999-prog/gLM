"""Per-channel variant effects of the single-sequence molecular model (E183): logit diff (alt - ref) for every DNase biosample and TF channel.

Variant-centered 350 bp reference window, null node features, ref/alt x fwd/rev strands; output (n, n_dnase + n_tf) float16
(strand-averaged; DNase columns first, then TF columns in molecular-head order). Inference only, no labels.

Usage: python -m glm.eval.channel_effects RUN CKPT VARIANTS.parquet OUT.npy [--start S --end E --batch 256]
  VARIANTS.parquet needs columns chrom, pos (1-based), ref, alt.
"""
import argparse
import time
import types

import numpy as np
import polars as pl
import torch

from glm.data.biosample import BiosampleTable
from glm.data.genome import BASE_INDEX, Genome, encode, revcomp_tokens
from glm.eval.unified_eval import corpus_flank
from glm.model.molhead import mol_targets
from glm.model.unified import UnifiedModel
from glm.paths import DATA, RES
from glm.train.mlm import build_model

HALF = 175


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("ckpt")
    ap.add_argument("variants")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**12)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    torch.set_num_threads(4)
    ck = torch.load(RES / a.run / "ckpt" / a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    assert corpus_flank(cfg["corpus"]) == 0, "only 350 bp models are supported"
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.cuda().eval()
    forward = types.MethodType(UnifiedModel.seq_forward, types.SimpleNamespace(seq=model))
    tab = BiosampleTable("ccre_biosample_state_v1")
    n_dnase, nb = tab.n, len(mol_targets(tab, 0)[0])
    v = pl.read_parquet(a.variants, columns=["chrom", "pos", "ref", "alt"])[a.start:a.end]
    genome = Genome(str(DATA / "ref/hg38.fa"))
    chrom, pos0 = v["chrom"].to_list(), v["pos"].to_numpy().astype(np.int64) - 1
    ref = np.array([BASE_INDEX[x] for x in v["ref"]])
    alt = np.array([BASE_INDEX[x] for x in v["alt"]])
    out, t0 = None, time.time()
    for s in range(0, v.height, a.batch):
        e = min(s + a.batch, v.height)
        tok = np.stack([encode(genome.fetch(chrom[i], int(pos0[i]) - HALF, int(pos0[i]) + HALF)) for i in range(s, e)]).astype(np.int64)
        assert (tok[:, HALF] == ref[s:e]).all(), "window center does not match ref"
        al = tok.copy()
        al[:, HALF] = alt[s:e]
        inp = np.concatenate([tok, al, revcomp_tokens(tok), revcomp_tokens(al)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = forward(torch.from_numpy(inp).cuda(), return_mol=True)[1].float()
        lg = lg.view(4, e - s, -1)
        d = ((lg[1] - lg[0]) + (lg[3] - lg[2])) / 2
        if out is None:
            n_tf = d.shape[1] - nb
            assert n_tf > 0, d.shape
            out = np.zeros((v.height, n_dnase + n_tf), np.float16)
            print(f"{a.run} {a.ckpt}: DNase {n_dnase} columns, binary block {nb}, TF {n_tf} columns", flush=True)
        out[s:e] = torch.cat([d[:, :n_dnase], d[:, nb:]], 1).cpu().numpy().astype(np.float16)
        if (s // a.batch) % 100 == 0:
            print(f"{e}/{v.height}, {e / (time.time() - t0):.0f} variants/s", flush=True)
    np.save(a.out, out)
    print("written", a.out, flush=True)


if __name__ == "__main__":
    main()
