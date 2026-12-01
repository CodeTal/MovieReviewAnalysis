"""Fit a single pooled sentence BERTopic, then export topics for codebook review."""
import os
import argparse
import hashlib
import shutil
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import json
import joblib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from refined_models import MINILM
from refined_sample import OUT, SEED

GENERIC = {"movie","movies","film","films","just","really","think","like","ve","did","does","wasn","didn",
           "don","isn","wouldn","got","thing","things","person","title","name","someone","quite"}


def fingerprint(frame):
    h = hashlib.sha256()
    for row in frame[["review_id","sentence_id","masked_text"]].itertuples(index=False):
        h.update(json.dumps(list(row),ensure_ascii=False,separators=(",",":")).encode("utf8")+b"\n")
    return h.hexdigest()


def replay():
    """Recover immutable publication memberships after checking keys and masked input."""
    s = pd.read_json(OUT / "retained.jsonl.gz", lines=True)
    config = Path("config")
    if fingerprint(s) != (config/"refined_input.sha256").read_text().strip():
        raise ValueError("Current sentence keys or texts differ from the frozen reference.")
    for src, dst in [("refined_topic_reference.npy","topic_centroids.npy"),
                     ("refined_sentence_reference.csv.gz","sentence_topics.csv.gz"),
                     ("refined_diagnostics_reference.csv","topic_diagnostics.csv")]:
        shutil.copyfile(config/src,OUT/dst)
    print("Restored reference-run sentence memberships and topic diagnostics.")


def fit():
    s = pd.read_json(OUT / "retained.jsonl.gz", lines=True)
    (OUT/"fit_input.sha256").write_text(fingerprint(s)+"\n")
    texts = s.masked_text.str.replace("[TITLE]", "the film", regex=False).str.replace("[NAME]", "someone", regex=False).tolist()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(str(MINILM), device=device, local_files_only=True)
    if device != "cpu":
        encoder.half()
    embeddings = encoder.encode(texts, normalize_embeddings=True, batch_size=128, show_progress_bar=False).astype("float32")
    print(f"Encoded {len(texts):,} masked sentences", flush=True)
    with threadpool_limits(limits=4):
        model = BERTopic(
            embedding_model=None,
            umap_model=PCA(n_components=80, svd_solver="randomized", random_state=SEED),
            hdbscan_model=MiniBatchKMeans(n_clusters=96, random_state=SEED, n_init=8, batch_size=2048),
            vectorizer_model=CountVectorizer(stop_words=sorted(set(ENGLISH_STOP_WORDS)|GENERIC),
                ngram_range=(1,2), min_df=1, max_features=40000),
            calculate_probabilities=False, top_n_words=12, verbose=False,
        )
        topics, _ = model.fit_transform(texts, embeddings)
    # Preserve the transform path and the exact fitted-label permutation for replay.
    native = np.asarray(model.hdbscan_model.labels_)
    topic_ids = np.asarray(topics)
    mapping = {}
    for cluster in np.unique(native):
        unique = np.unique(topic_ids[native==cluster])
        assert len(unique)==1
        mapping[int(cluster)] = int(unique[0])
    joblib.dump({"pca":model.umap_model,"clusterer":model.hdbscan_model,"cluster_to_topic":mapping},
                OUT/"fitted_clusterer.joblib", compress=3)
    s["topic_id"] = topics
    s[["review_id","sentence_id","topic_id"]].to_csv(OUT / "sentence_topics.csv.gz", index=False)
    center_vectors = []
    reports, topics_rows = [], []
    for topic, part in s.groupby("topic_id", sort=True):
        idx = part.index.to_numpy()
        c = normalize(embeddings[idx].mean(axis=0, keepdims=True))[0]
        center_vectors.append(c)
        terms = [word for word,_ in model.get_topic(topic)]
        cos = embeddings[idx] @ c
        closest = part.iloc[np.argsort(-cos)[:5]].masked_text.tolist()
        examples = part.sample(min(len(part),6), random_state=SEED+topic).masked_text.tolist()
        movies = part.item_id.value_counts(normalize=True)
        reviews = part.review_id.nunique()
        metrics = dict(topic_id=int(topic), sentences=len(part), reviews=int(reviews), movies=len(movies),
                       effective_movies=1/(movies**2).sum(), max_movie_share=movies.max(),
                       top_item_id=int(movies.index[0]),
                       scope=("movie-concentrated" if movies.max()>=.10 else
                              "cross-movie" if 1/(movies**2).sum()>=50 and movies.max()<=.05 else "intermediate"), 
                       positive_review_share=(part.review_sign=="positive").mean(),
                       positive_sentence_share=(part.sentence_sign=="positive").mean(),
                       top_words=" | ".join(terms))
        topics_rows.append(metrics)
        reports.append(dict(**metrics,closest=closest,random=examples))
    np.save(OUT / "topic_centroids.npy", np.stack(center_vectors))
    pd.DataFrame(topics_rows).to_csv(OUT / "topic_diagnostics.csv",index=False)
    with (OUT / "topic_examples.jsonl").open("w") as f:
        for d in reports:
            f.write(json.dumps(d,ensure_ascii=False)+"\n")
    print(f"Pooled BERTopic fit complete: {len(reports)} topics", flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true", help="Restore reference memberships on the identical screened sentences.")
    if p.parse_args().replay:
        replay()
    else:
        fit()
