#!/usr/bin/env python3
"""Convert Grand Tour prism_position.tar (as downloaded) to TUM: t x y z qx qy qz qw.

Coordinates are copied unchanged: prism position in leica_total_station. The data has no
orientation, so the quaternion is a placeholder 0 0 0 1. Requires numpy and Zarr v2.

  gt_to_tum.py prism_position.tar ETH-1_prism.txt    # one file
  gt_to_tum.py ground-truth-raw/ ground-truth/       # every <SEQ>/**/prism_position.tar
"""
import argparse
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import zarr


def convert(source, target):
    with tempfile.TemporaryDirectory(prefix='prism_') as tmp:
        with tarfile.open(str(source)) as archive:
            for m in archive.getmembers():
                if not (m.isfile() or m.isdir()) or m.name.startswith('/') or '..' in m.name.split('/'):
                    raise ValueError('Unsafe TAR entry: ' + m.name)
            archive.extractall(tmp)
        group = zarr.open_group(str(Path(tmp) / 'prism_position'), mode='r')
        t = group['timestamp'][:]
        point = group['point'][:]
    if not len(t) or point.shape != (len(t), 3):
        raise ValueError('{}: unexpected shapes {} {}'.format(source, t.shape, point.shape))
    if not (np.diff(t) > 0).all() or not np.isfinite(point).all():
        raise ValueError('{}: timestamps not increasing or non-finite values'.format(source))
    data = np.column_stack([t, point, np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))])
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(target), data, fmt='%.9f')
    print('{} -> {} ({} poses)'.format(source, target, len(t)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path, help='prism_position.tar, or a folder of <SEQ>/**/prism_position.tar')
    p.add_argument('output', type=Path, help='output .txt, or output folder for folder input')
    args = p.parse_args()
    if not args.input.is_dir():
        convert(args.input, args.output)
        return
    folders = sorted(d for d in args.input.iterdir() if d.is_dir())
    found = 0
    for folder in folders:
        tars = list(folder.rglob('prism_position.tar'))
        if len(tars) > 1:
            p.error('several prism_position.tar under ' + str(folder))
        for tar in tars:
            convert(tar, args.output / (folder.name + '_prism.txt'))
            found += 1
    if not found:
        p.error('no <SEQ>/**/prism_position.tar under ' + str(args.input))


if __name__ == '__main__':
    main()
