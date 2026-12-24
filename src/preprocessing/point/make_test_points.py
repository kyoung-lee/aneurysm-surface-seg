import argparse
import os
import zlib
from pathlib import Path

import numpy as np


def case_index(name, n, npoint, seed):
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    pool = np.arange(n)
    if n < 1000:
        pool = np.concatenate([pool, rng.choice(n, 1000 - n, replace=True)])
    pick = rng.choice(len(pool), npoint, replace=len(pool) < npoint)
    return pool[pick].astype(np.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--roots', nargs='+', required=True, help='test set roots, each containing test/*.txt')
    p.add_argument('--out', type=str, required=True, help='output .npz')
    p.add_argument('--npoint', type=int, default=2048)
    p.add_argument('--seed', type=int, default=20261105)
    args = p.parse_args()

    names, n_rows, idx = [], [], []
    for root in args.roots:
        d = Path(root) / 'test'
        files = sorted(f for f in os.listdir(d) if f.endswith('.txt'))
        for f in files:
            n = np.loadtxt(d / f).shape[0]
            names.append(f)
            n_rows.append(n)
            idx.append(case_index(f, n, args.npoint, args.seed))
        print(f'{d}: {len(files)} fragments')
    if len(set(names)) != len(names):
        raise ValueError('file names collide between test sets')

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, names=np.array(names), n_rows=np.array(n_rows), idx=np.stack(idx),
             seed=args.seed, npoint=args.npoint)
    print(f'wrote {args.out} ({len(names)} fragments)')


if __name__ == '__main__':
    main()
