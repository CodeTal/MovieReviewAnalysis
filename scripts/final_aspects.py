"""Apply the separate sentence-level evidence check to the initial pooled-topic suggestions."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "outputs/refined"
KEYS = ["review_id","sentence_id"]


def main():
    proposed = pd.read_csv(REF/"sentences.csv.gz", low_memory=False).rename(columns={"aspect":"topic_aspect"})
    evidence = pd.read_csv(REF/"aspect_evidence.csv.gz").rename(columns={"aspect":"proposed_aspect"})
    joint = proposed.merge(evidence[KEYS+["proposed_aspect","entailment_score","confirmed"]],on=KEYS,how="left",validate="one_to_one")
    assigned = joint.topic_aspect.notna()
    assert assigned.equals(joint.proposed_aspect.notna())
    assert (joint.loc[assigned,"topic_aspect"]==joint.loc[assigned,"proposed_aspect"]).all()
    assert joint.loc[assigned,"entailment_score"].between(0,1).all()
    verified = joint.confirmed.eq(True)
    joint["aspect"] = joint.topic_aspect.where(verified)
    joint = joint.drop(columns=["proposed_aspect","confirmed"])
    joint.to_csv(REF/"aspects_final.csv.gz",index=False)
    codebook = pd.read_csv(REF/"codebook.csv")
    for name, values in joint[verified].groupby("aspect"):
        ix = codebook.aspect == name
        codebook.loc[ix,"confirmed_sentences"] = len(values)
        codebook.loc[ix,"confirmed_reviews"] = values.review_id.nunique()
        by_film = values.item_id.value_counts(normalize=True)
        codebook.loc[ix,"confirmed_movies"] = len(by_film)
        codebook.loc[ix,"confirmed_effective_movies"] = 1/(by_film**2).sum()
        # Short, high-evidence examples with concordant overall and local polarity.
        # The row/sentence IDs allow inspection of the surrounding review.
        lengths = values.masked_text.str.split().str.len()
        for sign in ["positive", "negative"]:
            exemplar = values[(values.review_sign == sign) & (values.sentence_sign == sign) & lengths.between(6,24)]
            if len(exemplar):
                best = exemplar.sort_values(["entailment_score","review_id","sentence_id"], ascending=[False,True,True]).iloc[0]
                codebook.loc[ix,f"{sign}_example"] = best.masked_text
                codebook.loc[ix,f"{sign}_source_review_sentence"] = f"{best.review_id}/{best.sentence_id}"
    for field in ["confirmed_sentences","confirmed_reviews","confirmed_movies"]:
        codebook[field] = codebook[field].astype(int)
    codebook = codebook.rename(columns={"sentences":"proposed_sentences","reviews":"proposed_reviews","movies":"proposed_movies"})
    assert codebook.confirmed_sentences.min()>=5
    codebook.to_csv(REF/"codebook_final.csv",index=False)
    print("Confirmed",int(verified.sum()),"of",int(assigned.sum()),"proposed sentences.")


if __name__=="__main__":
    main()
