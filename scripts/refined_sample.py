"""Uniform movie sample, uniform bounded review reservoirs; retain original row IDs."""
import argparse
import csv
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 202112
DATA = Path("movie_dataset_public_final")
OUT = Path("outputs/refined")


def sample(data, out, n_movies=1500, cap=48):
    out.mkdir(parents=True, exist_ok=True)
    # Stop once all distinct item IDs documented in the supplied README are present.
    pool = set()
    with (data / "scores/tagdl.csv").open() as handle:
        for row in csv.DictReader(handle):
            pool.add(int(row["item_id"]))
            if len(pool) == 9734:
                break
    assert len(pool) == 9734
    ids = sorted(random.Random(SEED).sample(sorted(pool), n_movies))
    keep = set(ids)
    reservoirs = defaultdict(list)
    counts = Counter()
    rng = random.Random(SEED + 1)
    # Read the leading ID first. Full JSON decoding is only needed for reservoir entries.
    rx = re.compile(rb'^\s*\{\s*"item_id"\s*:\s*(\d+)\s*,')
    with (data / "raw/reviews.json").open("rb") as handle:
        for idx, line in enumerate(handle, 1):
            m = rx.match(line)
            movie = int(m[1]) if m else int(json.loads(line)["item_id"])
            if movie not in keep:
                continue
            counts[movie] += 1
            k = counts[movie]
            slot = k - 1 if k <= cap else rng.randrange(k)
            if slot >= cap:
                continue
            obj = json.loads(line)
            record = {"item_id": movie, "review_id": idx, "text": obj["txt"] or ""}
            if k <= cap:
                reservoirs[movie].append(record)
            else:
                reservoirs[movie][slot] = record
    with gzip.open(out / "candidate_reviews.jsonl.gz", "wt", encoding="utf8", compresslevel=3) as handle:
        for movie in ids:
            for rec in sorted(reservoirs[movie], key=lambda r: r["review_id"]):
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    mult = [(i, counts[i], len(reservoirs[i])) for i in ids]
    with (out / "sample_frame.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "raw_reviews", "candidate_reviews"])
        writer.writerows(mult)
    print(f"{idx:,} raw rows; {sum(n for _, _, n in mult):,} candidates in {sum(n>0 for _, _,n in mult)} movies", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    sample(args.data, args.out)
