"""Fingerprint source inputs so subsequent runs can verify the exact local release."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "movie_dataset_public_final"
FILES = [
    "readme.txt", "raw/metadata.json", "raw/metadata_updated.json", "raw/ratings.json",
    "raw/reviews.json", "raw/tag_count.json", "raw/tags.json", "scores/tagdl.csv",
]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
out = ROOT / "config" / "source_manifest.json"
files = {}
for name in FILES:
    path = SOURCE / name
    with path.open("rb") as stream:
        files[name] = {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
if args.check:
    if files != json.loads(out.read_text()):
        raise SystemExit("Source files differ from the original recorded run.")
    print("Source manifest verified.")
else:
    out.write_text(json.dumps(files, indent=2) + "\n")
