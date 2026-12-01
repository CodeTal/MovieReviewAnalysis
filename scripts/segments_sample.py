"""Scan the entire MovieLens JSONL and keep complete histories of a hash sample of users."""
import argparse
import csv
import gzip
import json
import re
from pathlib import Path

SEED = 202112
MASK = (1 << 64) - 1
USER = re.compile(rb'"user_id"\s*:\s*(\d+)')


def sampled(user_id, denominator):
    # SplitMix64 finalizer. Sampling is unrelated to row order and user activity.
    value = (user_id + SEED + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return (value ^ (value >> 31)) % denominator == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('movie_dataset_public_final'))
    p.add_argument('--out', type=Path, default=Path('outputs/segments'))
    p.add_argument('--denominator', type=int, default=6)
    args = p.parse_args()
    if args.denominator < 1:
        p.error('--denominator must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / 'sampled_ratings.csv.gz'
    tmp = dest.with_suffix('.tmp.gz')
    membership = {}
    n = kept = 0
    with (args.data / 'raw/ratings.json').open('rb') as source, gzip.open(tmp, 'wt', compresslevel=1, newline='') as target:
        writer = csv.writer(target)
        writer.writerow(['user_id', 'item_id', 'rating'])
        for n, line in enumerate(source, 1):
            match = USER.search(line)
            key = match[1] if match else str(json.loads(line)['user_id']).encode()
            if key not in membership:
                membership[key] = sampled(int(key), args.denominator)
            if membership[key]:
                row = json.loads(line)
                writer.writerow([row['user_id'], row['item_id'], row['rating']])
                kept += 1
    tmp.replace(dest)
    stats = dict(raw_rows=n, raw_users=len(membership), sampled_rows=kept, sampled_users=sum(membership.values()),
                 denominator=args.denominator, seed=SEED)
    (args.out / 'sampling.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(stats, flush=True)


if __name__ == '__main__':
    main()
