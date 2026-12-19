"""Fetch the 63 eight-frame clips used in the convection checks from the public Well data.

Reads only frames 120-127 of trajectories 0-2 in each of the 21 validation files with
Rayleigh number 1e6, 1e8 and 1e10 (about 504 MiB in HTTP range requests). Requires numpy,
h5py and requests, and the validation checkout for its resampling routine.
"""
from pathlib import Path
import argparse, concurrent.futures as cf, io, json, sys, threading, time
import numpy as np
import requests
import h5py

ROOT = 'https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/resolve/main/'
LISTING = 'https://huggingface.co/api/datasets/polymathic-ai/rayleigh_benard/tree/main/data/valid'
thr = threading.local()


def get(url, a, b):
    if not hasattr(thr, 'client'):
        thr.client = requests.Session()
    for trial in range(3):
        try:
            with thr.client.get(url, headers={'Range': f'bytes={a}-{b-1}', 'Accept-Encoding': 'identity'},
                                timeout=24, stream=True) as r:
                if r.status_code != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {a}-{b-1}/'):
                    raise RuntimeError((r.status_code, r.headers.get('Content-Range'), a, b))
                buf = r.content
                assert len(buf) == b - a
                return buf
        except Exception as e:
            if trial == 2:
                raise RuntimeError((url.split('/')[-1], str(e)[:120]))
            time.sleep(trial + 1)


class Header(io.BytesIO):
    """Present the first 64 KiB of a file as the whole file so h5py can read its metadata."""
    def __init__(self, data, size):
        super().__init__(data)
        self.size = size

    def seek(self, offset, whence=0):
        return super().seek(self.size + offset, 0) if whence == 2 else super().seek(offset, whence)


def read(item, out, downsample, start):
    url = ROOT + item['path']
    dest = out / (Path(item['path']).stem + '.npz')
    if dest.exists():
        return dest
    head = get(url, 0, 65536)
    with h5py.File(Header(head, item['size']), 'r') as h:
        ra, pr = float(h.attrs['Rayleigh']), float(h.attrs['Prandtl'])
        info = {}
        for k in ['dimensions/x', 'dimensions/y', 'dimensions/time', 't0_fields/buoyancy',
                  't0_fields/pressure', 't1_fields/velocity']:
            d = h[k]
            assert d.chunks is None and d.dtype == np.dtype('<f4')
            info[k] = d.id.get_offset(), d.shape
    lo = min(o for k, (o, sh) in info.items() if k.startswith('dimensions'))
    hi = max(o + 4 * sh[0] for k, (o, sh) in info.items() if k.startswith('dimensions'))
    assert hi - lo < 64000
    dim = get(url, lo, hi)

    def coord(key):
        o, sh = info['dimensions/' + key]
        return np.frombuffer(dim, dtype='<f4', count=sh[0], offset=o - lo).astype(float)

    x, y, t = map(coord, ['x', 'y', 'time'])
    dx, dy, dt = (x[-1] - x[0]) / 127, (y[-1] - y[0]) / 127, t[1] - t[0]
    clips = np.zeros((3, 8, 4, 128, 128), np.float32)
    for k, ch in [('t0_fields/buoyancy', 0), ('t0_fields/pressure', 1), ('t1_fields/velocity', 2)]:
        offset, shape = info[k]
        assert shape[:4] == (5, 200, 512, 128)
        stride = 4 * int(np.prod(shape[2:]))
        for j in range(3):
            a = offset + (200 * j + 120) * stride
            arr = np.frombuffer(get(url, a, a + 8 * stride), dtype='<f4').reshape((8, 512, 128, -1))
            for q in range(arr.shape[-1]):
                clips[j, :, ch + q] = downsample(arr[..., q])
    assert np.isfinite(clips).all() and (clips.std((1, 3, 4)) > 0).all()
    np.savez(dest, clips4=clips, ra=np.full(3, ra), pr=np.full(3, pr), dx=np.full(3, dx),
             dy=np.full(3, dy), dt=np.full(3, dt), traj_idx=np.arange(3))
    print('loaded', ra, pr, round(time.perf_counter() - start, 1), flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='Root of the validation repository')
    parser.add_argument('--out', type=Path, required=True, help='Directory for per-file and combined caches')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo.resolve() / 'real_pde_the_well_eval'))
    import run_the_well_noise_eval as w
    listing = requests.get(LISTING, timeout=30)
    listing.raise_for_status()
    items = [i for i in listing.json() if any(v in i['path'] for v in ['Rayleigh_1e6_', 'Rayleigh_1e8_', 'Rayleigh_1e10_'])]
    assert len(items) == 21
    start = time.perf_counter()
    with cf.ThreadPoolExecutor(5) as pool:
        ds = [dict(np.load(p)) for p in pool.map(lambda i: read(i, args.out, w._downsample_2d_to_128, start), items)]
    ds.sort(key=lambda d: (d['ra'][0], d['pr'][0]))
    assert len({(d['ra'][0], d['pr'][0]) for d in ds}) == 21
    np.savez(args.out / 'rb_21x3.npz', **{k: np.concatenate([d[k] for d in ds]) for k in ds[0]})
    print('done', round(time.perf_counter() - start, 1))


if __name__ == '__main__':
    main()
