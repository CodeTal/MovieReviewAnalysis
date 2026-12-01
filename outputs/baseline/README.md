# Whole-review BERTopic models

The primary baseline uses each source line as one document. It retains movie and person names, descriptions of events, review headings, short texts, and all languages. Python's original input order is preserved in `review_topics.npy`. Index it by the one-based source line number minus one.

The project fits a word TF-IDF vectorizer and a 96-dimensional truncated SVD on a uniform 40,000-review reservoir, normalizes the resulting latent vectors, and projects every review. BERTopic fits 64 minibatch k-means clusters across all review embeddings in two complete, seeded, shuffled passes. It then uses every document to compute class-based TF-IDF for topic interpretation. This configuration makes whole reviews of arbitrary length tractable. The embeddings depend on shared vocabulary and do not encode word order. The fitted vocabulary excludes English stopwords. Even a review with zero in-vocabulary terms receives a cluster, corresponding to the nearest center to the origin.

## Files

- `topics.csv` gives the number of reviews and distinct films, the largest film's share, the top film, and 12 c-TF-IDF words for each topic. Effective films is the exponential of the Shannon entropy of film shares in that topic.
- `movie_topic_counts.csv.gz` gives the number of reviews in each nonempty movie–topic cell.
- `projector.joblib` contains the fitted scikit-learn vectorizer and SVD. `cluster_model.npz` contains centers in the underlying k-means order and their published topic IDs. The sparse matrix in `ctfidf.npz` uses rows in BERTopic ID order and columns in the fitted vectorizer's vocabulary order.
- `summary.json` records realized counts and parameters. The baseline verifies that movie–topic counts sum to the number of assignments and that stored topic IDs reproduce assignments for 2,048 seeded random reviews.
- `matched_semantic_topics.csv` gives a separate whole-review control restricted to the exact review IDs chosen for refinement. It uses the same MiniLM encoder, PCA dimensionality and 96-cluster specification as the refined sentence fit. Each document is the original review, with no title or person masking and with plot summaries retained. To include long reviews within the transformer's context window, the control independently embeds successive spans of up to 254 content wordpieces plus the two special tokens. Mean pooling with attention masks, per-chunk normalization, length-weighted averaging and final normalization yield one vector per review. Topic descriptors and sample counts accompany the assignments. IDs are local to each fitted model.

To reproduce from the project root, run `.venv/bin/python scripts/baseline.py`. After preparing the pinned encoder weights and balanced review sample, run `.venv/bin/python scripts/baseline_matched.py`. All writes occur outside the dataset directory.
