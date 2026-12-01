"""Apply the inspected topic crosswalk to the fitted model, matching centroids across reruns."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from refined_sample import OUT, SEED

CONFIG = Path("config")


def apply_codebook():
    reference = np.load(CONFIG / "refined_topic_reference.npy")
    current = np.load(OUT / "topic_centroids.npy")
    cosine = current @ reference.T
    i,j = linear_sum_assignment(-cosine)
    if cosine[i,j].min() < .90:
        raise ValueError("Refit differs from the manually reviewed clusters. For the exact reference sample run "
                         "scripts/refined_topics.py --replay before coding. For new data, inspect the new clusters and revise the crosswalk.")
    align = pd.DataFrame({"topic_id":i,"reference_topic_id":j,"reference_similarity":cosine[i,j]})
    crosswalk = pd.read_csv(CONFIG / "refined_crosswalk.csv", keep_default_na=False)
    crosswalk = align.merge(crosswalk, on="reference_topic_id", validate="one_to_one")
    diagnostics = pd.read_csv(OUT / "topic_diagnostics.csv")
    diagnostics = diagnostics.merge(crosswalk, on="topic_id", validate="one_to_one")
    diagnostics.to_csv(OUT / "topic_crosswalk.csv",index=False)
    s = pd.read_json(OUT / "retained.jsonl.gz", lines=True)
    keys = ["review_id", "sentence_id"]
    topics = pd.read_csv(OUT / "sentence_topics.csv.gz")
    s = s.merge(topics, on=keys, validate="one_to_one").merge(crosswalk[["topic_id","aspect"]], on="topic_id", validate="many_to_one")
    s.drop(columns=["text","keep"]).to_csv(OUT / "sentences.csv.gz",index=False)
    coded = s[s.aspect!=""]
    specs = pd.read_csv(CONFIG / "refined_codebook.csv")
    assert set(specs.aspect) == set(coded.aspect)
    evidence = []
    for a,g in coded.groupby("aspect"):
        diagnostic = diagnostics[diagnostics.aspect==a]
        shares = g.item_id.value_counts(normalize=True)
        prop = g.groupby("topic_id").sentence_sign.agg(lambda s:(s=="positive").mean())
        low, high = prop.idxmin(), prop.idxmax()
        evidence.append(dict(aspect=a, raw_topic_ids=",".join(map(str,sorted(diagnostic.topic_id))),
                             n_topics=len(diagnostic), sentences=len(g), reviews=g.review_id.nunique(),
                             movies=g.item_id.nunique(), effective_movies=1/(shares**2).sum(), max_movie_share=shares.max(),
                             least_positive_topic=low, least_positive_share=prop[low],
                             most_positive_topic=high, most_positive_share=prop[high]))
    specs.merge(pd.DataFrame(evidence),on="aspect").to_csv(OUT / "codebook.csv", index=False)
    # 5 stochastically chosen examples/aspect for an independent blind read.
    audit = coded.groupby("aspect",group_keys=False).sample(5, random_state=SEED+8).sample(frac=1,random_state=SEED+8)
    audit[keys+["masked_text"]].to_json(OUT / "audit_aspects_blind.jsonl", orient="records",lines=True)
    audit[keys+["aspect","sentence_sign","topic_id"]].to_csv(OUT / "audit_aspects_key.csv",index=False)
    diagnostics = dict(sentences=len(s), assigned=len(coded), unassigned=len(s)-len(coded), 
             aspects=coded.aspect.nunique(), n_topics=topics.topic_id.nunique(), min_centroid_match=round(float(cosine[i,j].min()),5))
    (OUT / "coding_summary.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
    print(diagnostics)


if __name__ == "__main__":
    apply_codebook()
