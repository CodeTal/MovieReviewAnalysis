"""Silver check against closing ratings explicitly written by candidate reviewers."""
import gzip
import json
import re

import numpy as np
import pandas as pd

from refined_sample import OUT
from refined_sentiment import Sentiment, clean

NUMBER = re.compile(r"(?<![\w.])(10(?:\.0)?|[0-9](?:\.[05])?)\s*(?:/\s*10|out\s+of\s+10)(?![\d.])", re.I)


def validate():
    scores = pd.read_csv(OUT / "candidate_scores.csv.gz").set_index("review_id").review_score
    records, texts = [], []
    with gzip.open(OUT / "candidate_reviews.jsonl.gz", "rt") as f:
        for l in f:
            d = json.loads(l)
            t = clean(d["text"])
            hits = list(NUMBER.finditer(t))
            if not hits or len(t) - hits[-1].end() > 100:
                continue
            val = float(hits[-1][1])
            if 4 < val < 7 or len({m[1] for m in hits})>1:
                continue
            records.append(dict(review_id=d["review_id"], item_id=d["item_id"], closing_rating=val,
                                positive_rating=val>=7, original_probability=scores[d["review_id"]]))
            texts.append(NUMBER.sub(" ", t))
    model = Sentiment()
    redacted = np.concatenate([model.scores(texts[s:s+3072], review=True) for s in range(0,len(texts),3072)])
    frame = pd.DataFrame(records).assign(redacted_probability=redacted)
    result = dict(closer="One unambiguous numeric value, /10 or out of 10, ending within the last 100 characters. >=7 is positive; <=4 is negative.")
    for col in ["original_probability", "redacted_probability"]:
        clean_frame = frame[np.isfinite(frame[col])]
        conf = clean_frame[(clean_frame[col]>=.8) | (clean_frame[col]<=.2)]
        result[col] = dict(total=len(clean_frame), classified=len(conf), classified_fraction=len(conf)/len(clean_frame),
                           agreement=float(((conf[col]>=.8)==conf.positive_rating).mean()),
                           per_class={str(int(v)):{"n":len(g),"agreement":float(((g[col]>=.8)==v).mean())}
                                      for v,g in conf.groupby("positive_rating")})
    frame.to_csv(OUT / "closing_ratings_validation.csv.gz", index=False)
    (OUT / "closing_ratings_validation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    validate()
