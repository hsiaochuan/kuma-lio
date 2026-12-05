#!/usr/bin/env python3
"""Convert NTU VIRAL ground_truth.csv (as downloaded) to TUM: t x y z qx qy qz qw.

Coordinates are copied unchanged: prism position in the Leica frame (orientation is the
identity stored in the CSV). Time is field.header.stamp (integer ns), not %time.

  gt_to_tum.py eee_01/ground_truth.csv eee_01.txt    # one file
  gt_to_tum.py ground_truth/ groundtruth/            # every <seq>/ground_truth.csv
"""
import argparse
import csv
import math
from pathlib import Path

FIELDS = ['field.pose.position.' + a for a in 'xyz'] + ['field.pose.orientation.' + a for a in 'xyzw']


def convert(source, target):
    lines = []
    previous = -1
    with source.open(newline='') as f:
        for row in csv.DictReader(f):
            stamp = int(row['field.header.stamp'])
            if stamp <= previous:
                raise ValueError('{}: timestamps not increasing at {}'.format(source, stamp))
            previous = stamp
            if not all(math.isfinite(float(row[k])) for k in FIELDS):
                raise ValueError('{}: non-finite value at {}'.format(source, stamp))
            # Integer split keeps nanoseconds exact; values keep their original text.
            lines.append('{}.{:09d} {}'.format(stamp // 10 ** 9, stamp % 10 ** 9,
                                               ' '.join(row[k] for k in FIELDS)))
    if not lines:
        raise ValueError('{}: no data'.format(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(lines) + '\n')
    print('{} -> {} ({} poses)'.format(source, target, len(lines)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path, help='ground_truth.csv, or a folder of <seq>/ground_truth.csv')
    p.add_argument('output', type=Path, help='output .txt, or output folder for folder input')
    args = p.parse_args()
    if not args.input.is_dir():
        convert(args.input, args.output)
        return
    sources = sorted(args.input.glob('*/ground_truth.csv'))
    if not sources:
        p.error('no <seq>/ground_truth.csv under ' + str(args.input))
    for source in sources:
        convert(source, args.output / (source.parent.name + '.txt'))


if __name__ == '__main__':
    main()
