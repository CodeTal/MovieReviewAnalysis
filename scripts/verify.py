"""Verify data alignment, count totals, sign balance, and the entropy partitions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ref = OUT/"refined"
seg = OUT/"segments"

b = json.loads((OUT/"baseline/summary.json").read_text())
base = np.load(OUT/"baseline/review_topics.npy",mmap_mode="r")
assert len(base)==b["n_reviews"]==2_624_608 and b["n_movies"]==52_081
descriptor = pd.read_csv(OUT/"baseline/topics.csv").set_index("topic").sort_index()
np.testing.assert_array_equal(np.bincount(base), descriptor.reviews)
r = pd.read_csv(ref/"reviews.csv.gz")
pd.testing.assert_series_equal(r.groupby(["item_id","review_sign"]).size().unstack().negative,
                              r.groupby(["item_id","review_sign"]).size().unstack().positive, check_names=False)
assert r.review_id.is_unique and r.review_id.between(1,len(base)).all()
s = pd.read_csv(ref/"aspects_final.csv.gz",low_memory=False)
assert len(s)==r.n_retained.sum() and not s.duplicated(["review_id","sentence_id"]).any()
book = pd.read_csv(ref/"codebook_final.csv")
assert set(s.aspect.dropna())==set(book.aspect)
assert s.aspect.notna().sum()==book.confirmed_sentences.sum()
assert (s.loc[s.aspect.notna(),"aspect"]==s.loc[s.aspect.notna(),"topic_aspect"]).all()
assert len(r)==len(pd.read_csv(OUT/"baseline/matched_semantic_topics.csv"))
fit=json.loads((seg/"fit.json").read_text())
a=pd.read_csv(seg/"assignments.csv.gz")
assert a.user_id.is_unique and len(a)==fit["segmented_users"]
e=pd.read_csv(seg/"aspect_entropy.csv")
np.testing.assert_allclose(e.within_movie_fraction+e.between_movies_within_segment_fraction+e.between_segments_fraction,1)
assert e.between_segments_fraction.between(0,1).all() and e.linked_fraction.between(0,1).all()
# Reconstruct independently coded sign/film profiles in the two statistical stages.
keys=["item_id","review_sign"]
l=pd.read_csv(OUT/"main/aspect_shares_by_movie.csv.gz").query("variant=='concordant_sentence_sign'").set_index(keys).sort_index()
m=pd.read_csv(seg/"movie_aspect_profiles.csv.gz").query("mode=='concordant'").set_index(keys).sort_index()
assert l.index.equals(m.index)
np.testing.assert_allclose(l[book.aspect],m[book.aspect], atol=1e-12)
print("Verified source-row alignment, model counts, sampling balance, linked film profiles, and entropy decomposition.")
