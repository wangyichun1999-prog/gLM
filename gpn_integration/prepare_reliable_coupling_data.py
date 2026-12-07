"""Reuse the full-MSA windows and all eight existing Atlas positions, CPU only."""
import argparse
import os
import json
from pathlib import Path
import numpy as np
import polars as pl


def main(out):
    root = Path(os.environ.get('GLM_ROOT', '.'))
    old = root/'res/E166_E167_fullmsa_data'
    src = root/'res/E150_E153_interaction_data200k'
    atlas_root = root/'res/E159_E161_atlas8'
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'READY.json').exists(), 'Do not replace prepared training data'
    e = pl.read_parquet(old/'elements.parquet')
    source = pl.read_parquet(src/'elements.parquet')
    lookup = {int(x):i for i, x in enumerate(source['idx'])}
    rows = np.array([lookup[int(x)] for x in e['idx']])
    positions = np.asarray(np.load(atlas_root/'positions.npy', mmap_mode='r')[rows])
    atlas = np.asarray(np.load(atlas_root/'atlas.npy', mmap_mode='r')[rows])
    packed = np.asarray(np.load(src/'seq.npy', mmap_mode='r')[rows])
    selected = np.take_along_axis(packed, positions, axis=1)
    good = np.isfinite(atlas).all((2, 3)) & ((selected & 7)<4) & ((selected & 8)==0)
    for j in range(1, positions.shape[1]):
        good[:, j] &= ~(positions[:, j, None] == positions[:, :j]).any(1)
    # The conservation annotation is a training stratification, not model input.
    track = np.load(root/'data/annot/phylop_D4_v1/phylop241.f16.npy', mmap_mode='r')
    pp = np.asarray(track[e['idx'].to_numpy()[:, None], positions+50], np.float32)
    assert np.array_equal(packed & 7, np.load(old/'seq.npy'))
    for name, arr in [('positions', positions), ('atlas8', atlas), ('eligible', good), ('phylop241', pp)]:
        np.save(out/(name+'.npy'), arr)
    e.write_parquet(out/'elements.parquet')
    val = e['chrom'].is_in(['chr2', 'chr9']).to_numpy()
    meta = dict(windows=len(e), positions=int(good.sum()),
        train_positions=int((good & ~val[:, None]).sum()),
        validation_positions=int((good & val[:, None]).sum()),
        deep_anchor_train_positions=int((good & ~val[:, None] & (pp>=2.27)).sum()),
        source_windows='E166_E167_fullmsa_data', source_targets='E159_E161_atlas8',
        exclusion='same benchmark-excluded Atlas cCRE pool; no benchmark outcomes',
        validation_chromosomes=['chr2','chr9'],
        shallow_information='MSA depth/coverage features only; no claim of independently certified primate constraint',
        conservation_source='phylop_D4_v1 float16 cache, same coordinates as sequence')
    (out/'READY.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out', type=Path)
    main(p.parse_args().out)
