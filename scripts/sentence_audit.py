"""Prepare blinded sentence audit draws and compare saved Codex judgments to outputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "outputs/refined"
AUDIT = ROOT / "outputs/audit"
CONFIG = ROOT / "config"
KEYS = ["review_id", "sentence_id"]


def draw(final=False):
    prefix = "verified_" if final else ""
    s = pd.read_csv(REF / ("aspects_final.csv.gz" if final else "sentences.csv.gz"), low_memory=False)
    if final:
        original = pd.read_csv(AUDIT / "aspect_key.csv")
        s = s.loc[~pd.MultiIndex.from_frame(s[KEYS]).isin(pd.MultiIndex.from_frame(original[KEYS]))]
    selected = s[s.aspect.notna() & s.aspect.ne("")].groupby("aspect").sample(n=6 if final else 5, random_state=47687 if final else 87452)
    selected = selected.sample(frac=1, random_state=202121).reset_index(drop=True)
    # Audit unmasked original sentence, with all predicted labels hidden.
    source = pd.read_json(REF / "screening.jsonl.gz", lines=True)[KEYS + ["text"]]
    selected[KEYS].merge(source,on=KEYS,validate="one_to_one")[KEYS+["text"]].to_json(AUDIT/f"{prefix}aspect_blind.jsonl",orient="records",lines=True)
    selected[KEYS+["aspect","sentence_sign"]].to_csv(AUDIT/f"{prefix}aspect_key.csv",index=False)


def score(final=False):
    prefix = "verified_" if final else ""
    filter_key = pd.read_csv(REF / "audit_filter_key.csv")
    aspect_key = pd.read_csv(AUDIT / f"{prefix}aspect_key.csv")
    aspect_sizes = pd.read_csv(REF/("aspects_final.csv.gz" if final else "sentences.csv.gz"),usecols=["aspect"]).aspect.value_counts()
    filter_parts, aspects = [], []
    for rater in ["a","b"]:
        filt = pd.read_csv(CONFIG / f"filter_rater_{rater}.csv").merge(filter_key,on=KEYS,validate="one_to_one")
        assert len(filt)==len(filter_key)
        filt["evaluative"] = filt.judgment.isin(["aspect","overall"])
        filter_parts.append(filt.assign(rater=rater))
        labels = pd.read_csv(CONFIG/f"{prefix}aspect_rater_{rater}.csv",keep_default_na=False).merge(aspect_key,on=KEYS,validate="one_to_one")
        assert len(labels)==len(aspect_key)
        labels["aspect_match"] = [pred in gold.split("|") for pred,gold in zip(labels.aspect,labels.acceptable)]
        labels["direction_match"] = labels.local_sign==labels.sentence_sign
        labels["sentence_weight"] = labels.aspect.map(aspect_sizes)/labels.groupby("aspect").aspect.transform("size")
        aspects.append(labels.assign(rater=rater))
    f = pd.concat(filter_parts)
    f.groupby(["rater","keep","judgment"]).size().rename("n").to_csv(AUDIT/"filter_audit_counts.csv")
    pd.concat(aspects).to_csv(AUDIT/f"{prefix}aspect_audit_scored.csv",index=False)
    result = []
    for rater,group in pd.concat(aspects).groupby("rater"):
        for subset, part in [("all",group),*group.groupby("aspect")]:
            result.append(dict(rater=rater,aspect=subset,cases=len(part),
                               matches=int(part.aspect_match.sum()),match_rate=part.aspect_match.mean(),
                               case_mix_weighted_match=np.average(part.aspect_match,weights=part.sentence_weight),
                               case_mix_weighted_local_sign_match=np.average(part.direction_match,weights=part.sentence_weight)))
    pd.DataFrame(result).to_csv(AUDIT/f"{prefix}aspect_audit_summary.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["draw","score"])
    parser.add_argument("--final", action="store_true")
    args=parser.parse_args()
    if args.action=="draw":
        draw(args.final)
    else:
        score(args.final)
