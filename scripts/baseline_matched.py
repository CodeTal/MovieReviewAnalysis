"""Whole-review BERTopic control on the exact balanced sample used for refinement."""
import csv
import gzip
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import orjson
import pandas as pd
import torch
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

from refined_models import MINILM, MINILM_REV
from refined_sample import DATA, OUT, SEED

DEST = Path("outputs/baseline")
# 254 content wordpieces plus CLS and SEP = all-MiniLM-L6-v2's 256-token limit.
CHUNK_SIZE = 254


def selected_originals():
    with gzip.open(OUT / "selected_reviews.jsonl.gz", "rt") as f:
        wanted = {json.loads(line)["review_id"] for line in f}
    rows = []
    with (DATA / "raw/reviews.json").open("rb") as f:
        for idx, line in enumerate(f, 1):
            if idx in wanted:
                row = orjson.loads(line)
                rows.append((idx, row["item_id"], row["txt"]))
    assert len(rows) == len(wanted)
    return pd.DataFrame(rows, columns=["review_id", "item_id", "text"])


def encode(texts):
    """Mean-pool every token chunk, then average unit vectors by content length."""
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MINILM, local_files_only=True).to(device).eval()
    if device != "cpu":
        model.half()
    tokenizer = AutoTokenizer.from_pretrained(MINILM, local_files_only=True)
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    multichunk = total_chunks = total_tokens = 0
    for start in range(0, len(texts), 1024):
        batch = texts[start:start+1024]
        ids = tokenizer(batch, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        chunks = []
        for index, words in enumerate(ids, start):
            multichunk += len(words) > CHUNK_SIZE
            total_tokens += len(words)
            for j in range(0, max(len(words), 1), CHUNK_SIZE):
                content = words[j:j+CHUNK_SIZE]
                tokens = [tokenizer.cls_token_id] + content + [tokenizer.sep_token_id]
                chunks.append((index, tokens, max(1, len(content))))
        total_chunks += len(chunks)
        chunks.sort(key=lambda value: len(value[1]))
        for j in range(0, len(chunks), 64):
            group = chunks[j:j+64]
            tensors = tokenizer.pad({"input_ids":[x[1] for x in group]}, return_tensors="pt")
            tensors = {k:v.to(device) for k,v in tensors.items()}
            with torch.inference_mode():
                states = model(**tensors).last_hidden_state.float()
                mask = tensors["attention_mask"].unsqueeze(-1)
                pooled = torch.nn.functional.normalize((states * mask).sum(1)/mask.sum(1), dim=1)
            for (index, _, weight), vector in zip(group, pooled.cpu().numpy()):
                vectors[index] += weight*vector
        print(f"Encoded {min(start+1024,len(texts)):,}/{len(texts):,} original reviews", flush=True)
    return normalize(vectors, copy=False), dict(n_chunks=total_chunks, n_multichunk=multichunk,
                                                n_content_tokens=total_tokens, device=device)


def main():
    frame = selected_originals()
    texts = frame.text.tolist()
    vectors, summary = encode(texts)
    reducer = PCA(n_components=80, random_state=SEED)
    clusterer = MiniBatchKMeans(n_clusters=96, n_init=8, batch_size=2048, random_state=SEED)
    model = BERTopic(embedding_model=None, umap_model=reducer, hdbscan_model=clusterer,
                     vectorizer_model=CountVectorizer(stop_words="english", min_df=2,
                                                      ngram_range=(1,2)),
                     ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
                     top_n_words=12, verbose=True)
    with threadpool_limits(limits=4):
        topics, _ = model.fit_transform(texts, embeddings=vectors)
    frame["topic_id"] = topics
    frame[["review_id", "topic_id"]].to_csv(DEST / "matched_semantic_topics.csv", index=False)
    with (DEST / "matched_semantic_descriptors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["topic_id","reviews","movies","effective_movies_entropy","max_movie_share","keywords"])
        for topic, group in frame.groupby("topic_id"):
            counts = group.item_id.value_counts()
            p = counts.to_numpy() / len(group)
            writer.writerow([topic, len(group), len(counts), np.exp(-np.dot(p,np.log(p))), p.max(),
                             ", ".join(w for w, _ in model.get_topic(topic))])
    summary.update(n_reviews=len(frame), n_movies=frame.item_id.nunique(), topics=frame.topic_id.nunique(),
                   seed=SEED, encoder_revision=MINILM_REV, max_wordpieces_per_chunk=CHUNK_SIZE)
    (DEST / "matched_semantic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
