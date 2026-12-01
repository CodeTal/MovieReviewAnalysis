"""Full, whole-review BERTopic baseline for the supplied Tag Genome JSONL.

Run from the project root with .venv/bin/python scripts/baseline.py.
Outputs use one topic per raw review line in unchanged file order.
"""
import argparse
import csv
import gzip
import json
import math
import os
import random
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Prevent one thread pool per projection worker from saturating the host.
for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import numpy as np
import orjson
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


class ShuffledKMeans(MiniBatchKMeans):
    """One update per review per epoch. Standard fit samples with replacement."""

    def fit(self, X, y=None):
        generator = np.random.default_rng(self.random_state)
        for _ in range(self.max_iter):
            order = generator.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch = X[order[start:start + self.batch_size]]
                self.partial_fit(batch)
        self.labels_ = self.predict(X)
        return self


# Unlike findall, this analyzer does not materialize millions of tokens in a
# single list when BERTopic joins the full reviews assigned to each topic.
WORD = re.compile(r"(?u)\b\w\w+\b")


def iter_words(text):
    for match in WORD.finditer(text.lower()):
        yield match.group()


def scan(path, block_size, sample_size, seed, limit):
    """Uniform reservoir of reviews and aligned byte offsets for later reads."""
    rng = random.Random(seed)
    reservoir, blocks = [], []
    offset = 0
    n = 0
    with path.open("rb") as stream:
        for line in stream:
            if limit and n >= limit:
                break
            if n % block_size == 0:
                blocks.append((n, offset))
            if n < sample_size:
                reservoir.append(line)
            else:
                index = rng.randrange(n + 1)
                if index < sample_size:
                    reservoir[index] = line
            offset += len(line)
            n += 1
    if not n:
        raise ValueError("Empty review file")
    return n, blocks, [orjson.loads(line)["txt"] for line in reservoir]


def initialize_projection(projector, source, cache, n, dimensions):
    global vectorizer, svd, reviews_file, embeddings_file, movies_file
    vectorizer, svd = joblib.load(projector, mmap_mode="r")
    reviews_file = open(source, "rb")
    embeddings_file = np.lib.format.open_memmap(
        cache / "embeddings.npy", mode="r+", dtype=np.float32, shape=(n, dimensions))
    movies_file = np.lib.format.open_memmap(
        cache / "movies.npy", mode="r+", dtype=np.int32, shape=(n,))


def project_block(block):
    start, offset, size = block
    reviews_file.seek(offset)
    rows = [orjson.loads(reviews_file.readline()) for _ in range(size)]
    texts = [row["txt"] for row in rows]
    counts = vectorizer.transform(texts)
    vectors = normalize(svd.transform(counts), copy=False)
    embeddings_file[start:start + size] = vectors
    movies_file[start:start + size] = [row["item_id"] for row in rows]
    return size, int(np.sum(np.diff(counts.indptr) == 0))


def embed(args, cache, output):
    n, blocks, training = scan(args.reviews, args.block, args.sample, args.seed, args.limit)
    print(f"Fitting TF-IDF/SVD on {len(training):,} sampled whole reviews of {n:,}", flush=True)
    vectorizer = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.95,
                                 max_features=50_000, sublinear_tf=True, dtype=np.float32)
    counts = vectorizer.fit_transform(training)
    svd = TruncatedSVD(n_components=args.dimensions, n_iter=7, random_state=args.seed)
    with threadpool_limits(limits=4):
        svd.fit(counts)
    joblib.dump((vectorizer, svd), output / "projector.joblib")
    del training, counts
    for filename, shape, dtype in [("embeddings.npy", (n, args.dimensions), np.float32),
                                   ("movies.npy", (n,), np.int32)]:
        matrix = np.lib.format.open_memmap(cache / filename, mode="w+", dtype=dtype, shape=shape)
        del matrix
    tasks = [(start, offset, min(args.block, n-start)) for start, offset in blocks]
    init_args = (output / "projector.joblib", args.reviews, cache, n, args.dimensions)
    total = empty = 0
    with ProcessPoolExecutor(args.workers, initializer=initialize_projection, initargs=init_args) as pool:
        for size, zeros in pool.map(project_block, tasks):
            total += size
            empty += zeros
            if total % (args.block*100) == 0:
                print(f"Projected {total:,}/{n:,} whole reviews", flush=True)
    assert total == n
    return vectorizer.vocabulary_, {
        "n_reviews": n, "projector_training_reviews": min(args.sample, n),
        "vocabulary": len(vectorizer.vocabulary_), "dimensions": args.dimensions,
        "svd_explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "reviews_with_no_in_vocabulary_terms": empty,
    }


def movie_diagnostics(movies, labels, keywords, output, metadata_path):
    ids, movie_indices = np.unique(movies, return_inverse=True)
    k = int(labels.max()) + 1
    counts = np.bincount(movie_indices.astype(np.int64)*k + labels,
                         minlength=len(ids)*k).reshape(len(ids), k)
    assert int(counts.sum()) == len(labels)
    with gzip.open(output / "movie_topic_counts.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "topic", "reviews"])
        for row, topic in zip(*np.nonzero(counts)):
            writer.writerow((ids[row], topic, counts[row, topic]))
    with metadata_path.open("rb") as source:
        metadata = {int(r["item_id"]): r["title"] for r in map(orjson.loads, source)}
    with (output / "topics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["topic", "reviews", "films", "effective_films_entropy", "max_film_share",
                         "top_film_id", "top_film", "keywords"])
        for topic in range(k):
            population = counts[:, topic]
            probabilities = population[population > 0] / population.sum()
            top_film = ids[population.argmax()]
            writer.writerow([topic, population.sum(), len(probabilities),
                             math.exp(-np.dot(probabilities, np.log(probabilities))),
                             probabilities.max(), top_film, metadata.get(int(top_film), ""),
                             ", ".join(keywords[topic])])
    return len(ids)


def model_full(args, cache, output, vocabulary, stats):
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from bertopic.vectorizers import ClassTfidfTransformer
    embeddings = np.load(cache / "embeddings.npy", mmap_mode="r")
    movies = np.load(cache / "movies.npy", mmap_mode="r")
    print(f"Loading the {len(movies):,} original texts for BERTopic.fit_transform", flush=True)
    with args.reviews.open("rb") as stream:
        # No language, sentiment, length, title, name or content filter.
        texts = [orjson.loads(stream.readline())["txt"] for _ in range(len(movies))]
    clustering = ShuffledKMeans(n_clusters=args.topics, batch_size=4096, max_iter=2,
                                n_init=1, random_state=args.seed, reassignment_ratio=0)
    model = BERTopic(embedding_model=None, language=None, umap_model=BaseDimensionalityReduction(),
                     hdbscan_model=clustering, verbose=True, top_n_words=12,
                     vectorizer_model=CountVectorizer(vocabulary=vocabulary, analyzer=iter_words),
                     ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True))
    with threadpool_limits(limits=4):
        topics, _ = model.fit_transform(texts, embeddings=embeddings)
    labels = np.array(topics, dtype=np.int16)
    del texts, topics
    n = len(movies)
    assert len(labels) == n and np.min(labels) == 0 and np.max(labels) < args.topics
    np.save(output / "review_topics.npy", labels)
    mappings = model.topic_mapper_.get_mappings(original_topics=True)
    topic_lookup = [mappings[i] for i in range(len(clustering.cluster_centers_))]
    # Save the centroid table in original K-means order plus its BERTopic IDs
    # so nearest-centroid inference has exactly the same tie-breaking order.
    np.savez_compressed(output / "cluster_model.npz", centers=clustering.cluster_centers_,
                        topic_ids=np.array(topic_lookup, dtype=np.int16))
    sample = np.random.default_rng(args.seed).choice(n, size=min(2048, n), replace=False)
    predicted = np.asarray(topic_lookup)[clustering.predict(embeddings[sample])]
    np.testing.assert_equal(labels[sample], predicted)
    sparse.save_npz(output / "ctfidf.npz", model.c_tf_idf_)
    finalize(args, movies, labels, stats)


def finalize(args, movies, labels, stats):
    import importlib.metadata
    output = args.output
    matrix = sparse.load_npz(output / "ctfidf.npz").tocsr()
    vectorizer, _ = joblib.load(output / "projector.joblib", mmap_mode="r")
    terms = vectorizer.get_feature_names_out()
    keywords = []
    for row in range(matrix.shape[0]):
        weights = matrix.getrow(row)
        order = np.argsort(-weights.data, kind="stable")[:12]
        keywords.append(terms[weights.indices[order]].tolist())
    films = movie_diagnostics(movies, labels, keywords, output, args.metadata)
    stats.update({"n_movies": films, "topics": int(len(set(labels))), "seed": args.seed,
                  "python_packages": {name: importlib.metadata.version(name) for name in
                                      ["numpy","scikit-learn","bertopic","orjson"]},
                  "cluster_epochs": 2, "input_size_bytes": args.reviews.stat().st_size,
                  "line_index": "zero-based numpy index = 1-based raw review line number minus one"})
    (output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


def summarize_existing(args):
    """Recompute diagnostics from persisted fit, including zero-vocabulary rows."""
    labels = np.load(args.output / "review_topics.npy", mmap_mode="r")
    vectorizer, svd = joblib.load(args.output / "projector.joblib", mmap_mode="r")
    movies = np.empty(len(labels), dtype=np.int32)
    empty = 0
    vocab = vectorizer.vocabulary_
    with args.reviews.open("rb") as source:
        for i in range(len(labels)):
            row = orjson.loads(source.readline())
            movies[i] = row["item_id"]
            empty += not any(word in vocab for word in iter_words(row["txt"]))
        if not args.limit and source.readline():
            raise ValueError("Input has more reviews than recorded assignments")
    stats = {"n_reviews":len(labels), "projector_training_reviews":min(args.sample,len(labels)),
             "vocabulary":len(vocab), "dimensions":svd.n_components,
             "svd_explained_variance_ratio":float(svd.explained_variance_ratio_.sum()),
             "reviews_with_no_in_vocabulary_terms":empty}
    finalize(args, movies, labels, stats)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=Path("movie_dataset_public_final/raw/reviews.json"))
    parser.add_argument("--metadata", type=Path, default=Path("movie_dataset_public_final/raw/metadata.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--sample", type=int, default=40_000)
    parser.add_argument("--topics", type=int, default=64)
    parser.add_argument("--dimensions", type=int, default=96)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only. Zero uses all reviews.")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Regenerate diagnostics for a completed fit using its original parameters.")
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = arguments()
    ARGS.output.mkdir(parents=True, exist_ok=True)
    if ARGS.summarize_only:
        summarize_existing(ARGS)
    else:
        with tempfile.TemporaryDirectory(prefix="baseline-project-") as directory:
            cache = Path(directory)
            vocabulary, stats = embed(ARGS, cache, ARGS.output)
            model_full(ARGS, cache, ARGS.output, vocabulary, stats)
