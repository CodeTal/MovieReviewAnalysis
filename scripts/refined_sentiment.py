"""Predict review and sentence polarity with pinned SST-2 model, keeping confidence."""
import gzip
import html
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from refined_models import SST
from refined_sample import OUT, SEED


def clean(text):
    return " ".join(re.sub(r"<[^>]{1,90}>", " ", html.unescape(text)).split())


class Sentiment:
    def __init__(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(str(SST), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(SST), local_files_only=True)
        self.model.to(self.device).eval()
        if self.device != "cpu":
            self.model.half()

    def scores(self, texts, review=False):
        """Positive-class probabilities. Join head/tail subwords for long reviews."""
        length = 162 if review else 112
        encoded = self.tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        ids = []
        for row in encoded:
            if review and len(row) > length - 2:
                row = row[:79] + [sep] + row[-80:]
            ids.append([cls] + row[:length-2] + [sep])
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        result = np.empty(len(ids), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(order), 96):
                ix = order[start:start + 96]
                tensors = self.tokenizer.pad({"input_ids": [ids[i] for i in ix]}, return_tensors="pt")
                output = self.model(**{k: v.to(self.device) for k, v in tensors.items()})
                result[ix] = output.logits.float().softmax(dim=-1)[:, 1].cpu().numpy()
        return result


def label_candidates():
    records = [json.loads(line) for line in gzip.open(OUT / "candidate_reviews.jsonl.gz", "rt")]
    texts = [clean(rec["text"]) for rec in records]
    language = re.compile(r"\b(the|and|is|was|this|with|it|not|film|of|as|but|movie)\b", re.I)
    valid = [i for i, t in enumerate(texts) if len(t.split()) >= 8 and len(language.findall(t)) >= 3]
    model = Sentiment()
    print(f"Scoring {len(valid):,} candidate reviews on {model.device}", flush=True)
    probs = np.full(len(records), np.nan, dtype=np.float32)
    for start in range(0, len(valid), 3072):
        ix = valid[start:start+3072]
        probs[ix] = model.scores([texts[i] for i in ix], review=True)
        print(f"Scored {start+len(ix):,}", flush=True)
    frame = pd.DataFrame({"review_id": [r["review_id"] for r in records], "item_id":[r["item_id"] for r in records], "review_score": probs})
    frame.to_csv(OUT / "candidate_scores.csv.gz", index=False)
    rng = random.Random(SEED + 2)
    groups = defaultdict(lambda: {"positive": [], "negative": []})
    for i in valid:
        if probs[i] >= .8:
            groups[records[i]["item_id"]]["positive"].append(i)
        if probs[i] <= .2:
            groups[records[i]["item_id"]]["negative"].append(i)
    selected = []
    for movie in sorted(groups):
        signs = groups[movie]
        n = min(8, len(signs["positive"]), len(signs["negative"]))
        if n < 3:
            continue
        for sign, choices in signs.items():
            for i in rng.sample(choices, n):
                selected.append(dict(review_id=records[i]["review_id"], item_id=movie, review_sign=sign,
                                     review_score=float(probs[i]), text=texts[i]))
    selected = pd.DataFrame(selected).sort_values("review_id")
    selected.to_json(OUT / "selected_reviews.jsonl.gz", lines=True, orient="records")
    blind, keys = [], []
    for sign in ["positive", "negative"]:
        subset = selected[selected.review_sign == sign].sample(20, random_state=SEED+4)
        for row in subset.itertuples():
            blind.append({"review_id": row.review_id, "text": row.text})
            keys.append({"review_id": row.review_id, "review_sign": row.review_sign})
    random.Random(SEED+4).shuffle(blind)
    pd.DataFrame(blind).to_json(OUT / "audit_reviews_blind.jsonl", lines=True, orient="records")
    pd.DataFrame(keys).to_csv(OUT / "audit_reviews_key.csv", index=False)
    print(f"Balanced sample: {len(selected):,} reviews, {selected.item_id.nunique():,} movies", flush=True)


if __name__ == "__main__":
    label_candidates()
