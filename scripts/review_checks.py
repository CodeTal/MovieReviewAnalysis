"""Audit predicted polarity against blind readings and self-reported numeric text."""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "outputs/refined"
AUDIT = ROOT / "outputs/audit"
# Single explicit ten-point score near either boundary, with no other distinct
# /10 score in the review. Multiple numerators can indicate aspect ratings.
TEN = re.compile(r"(?<![\d./])(10(?:\.0)?|[0-9](?:\.5|\.0)?)\s*(?:/\s*|out\s+of\s+)(?:10|ten)\b(?!\s+(?:people|times|years|viewers|critics|movies|films))", re.I)


def stated_score(text):
    found = list(TEN.finditer(text))
    if len(set(float(m[1]) for m in found)) != 1:
        return np.nan
    return float(found[0][1]) if any(m.start()<160 or len(text)-m.end()<250 for m in found) else np.nan


def main():
    rows = []
    with gzip.open(REF / "candidate_reviews.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            rows.append((row["review_id"], stated_score(row["text"])))
    explicit = pd.DataFrame(rows, columns=["review_id", "stated_ten_point_score"]).dropna()
    explicit["stated_sign"] = np.select([explicit.stated_ten_point_score>=7,explicit.stated_ten_point_score<=4],
                                       ["positive","negative"], default="intermediate")
    rated = explicit.merge(pd.read_csv(REF / "candidate_scores.csv.gz"), on="review_id",validate="one_to_one")
    rated["predicted_sign"] = np.select([rated.review_score>=.8, rated.review_score<=.2],
                                         ["positive","negative"], default="uncertain")
    sel = pd.read_json(REF / "selected_reviews.jsonl.gz",lines=True)
    rated['selected'] = rated.review_id.isin(sel.review_id)
    rated.to_csv(AUDIT / "stated_scores.csv.gz", index=False)
    tab = rated.groupby(["selected","stated_sign","predicted_sign"]).size().rename("reviews")
    tab.to_csv(AUDIT / "stated_score_validation.csv")
    statements = []
    for label in ["a","b"]:
        judgments = pd.read_csv(ROOT / f"config/review_rater_{label}.csv")
        joined = judgments.merge(pd.read_csv(REF / "audit_reviews_key.csv"),validate="one_to_one")
        assert len(joined)==40
        statements.append(joined.assign(rater=label))
    joined = pd.concat(statements,ignore_index=True)
    joined.groupby(["rater","review_sign","judgment"]).size().rename("n").to_csv(AUDIT / "review_audit_counts.csv")
    s = joined.pivot(index="review_id",columns="rater",values="judgment")
    print("Blinded rater agreement", (s.a==s.b).sum(), "/", len(s))
    print(tab)


if __name__ == "__main__":
    main()
