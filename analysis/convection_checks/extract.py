"""Reproduce the two fixed dictionaries on identical noisy fields across splits."""
import argparse, sys, time, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def library(repo):
    sys.path.insert(0, str(repo / 'real_pde_the_well_eval'))
    sys.path.insert(0, str(repo / 'physics_extension'))
    import run_the_well_later_ablation as rwla
    import run_the_well_noise_eval as rwe
    return rwla, rwe


def init(repo):
    global c
    c, _ = library(repo)
    c._init_program_worker(str(repo / 'unified_formula_wm/program_patched.py'), 'rb_base')


def one(row):
    x, dx, dy, dt = row
    base = c._eval_single_clip_worker(row)
    ext, _ = c._extract_fam74_77(x[None], [dx], [dy], [dt])
    return np.concatenate([base, ext[0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='Root of the validation repository')
    parser.add_argument('--cache', type=Path, help='Optional path to rb_21x3.npz')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--draws', type=int, default=5, help='Additional seeds after the original draw')
    parser.add_argument('--include-mismatched', action='store_true',
                        help='Also emit 5%, 10%, and 15% caches (5 draws each) consumed by mismatched_noise.py --run')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    repo = args.repo.resolve()
    _, lib = library(repo)
    d = lib.load_or_stream_the_well_rb(args.cache or lib.DEFAULT_CACHE)
    clips = d['clips4']
    assert clips.shape == (63, 8, 4, 128, 128)
    assert np.array_equal(d['traj_idx'], np.tile([0,1,2],21))
    assert np.array_equal(d['ra'], np.repeat([1e6,1e8,1e10],21))
    assert np.allclose(d['pr'], np.tile(np.repeat([.1,.2,.5,1,2,5,10],3),3))
    start = time.monotonic()
    jobs = [(0, 0, 'features_0.npz')] + [(10, s, f'features_{s}.npz') for s in range(202610, 202611 + args.draws)]
    if args.include_mismatched:
        jobs.append((0, 0, 'feats_0pct_seed0.npz'))
        for lvl, seeds in [(5, [202605, 202651, 202652, 202653, 202654, 202655]),
                           (10, [202610, 202611, 202612, 202613, 202614, 202615]),
                           (15, [202699, 202691, 202692, 202693, 202694, 202695])]:
            for s in seeds:
                jobs.append((lvl, s, f'feats_{lvl}pct_seed{s}.npz'))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(repo,)) as pool:
        for lvl, seed, fname in jobs:
            dest = args.out / fname
            if dest.exists():
                print('Reusing',dest, flush=True)
                continue
            t = time.monotonic()
            x = clips if lvl == 0 else lib._add_channel_rms_noise(clips, float(lvl), seed)
            rows = zip(x,d['dx'],d['dy'],d['dt'])
            z = np.stack(list(pool.map(one,rows,chunksize=1)))
            assert z.shape == (63,1126) and np.isfinite(z).all()
            np.savez(dest, base=z[:,:1102], extension=z[:,1102:], ra=d['ra'], pr=d['pr'],
                     traj=d['traj_idx'], seed=seed, noise_pct=lvl)
            print('%s (noise=%d%%, seed=%d) in %.2fs, elapsed %.2fs'%(fname,lvl,seed,time.monotonic()-t,time.monotonic()-start),flush=True)


if __name__ == '__main__':
    main()
