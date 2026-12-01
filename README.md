# Movie review analysis with Tag Genome 2021

This project compares the aspects discussed in negative and positive IMDb reviews of the same movie. It also clusters MovieLens users by their rating histories and compares the IMDb praise and criticism associated with the films each group rated.

IMDb review records contain a movie ID and text. The pipeline infers review sentiment from that text. Ratings contain MovieLens user IDs, and Tag Genome scores describe movies. The only cross-platform join key is the movie ID, `item_id`. A `review_id` identifies a source line and a `sentence_id` identifies a sentence within that review.

## Run the project

Place the Tag Genome 2021 release in `movie_dataset_public_final/` at the repository root. Keep its directory structure intact. Both run modes check the local source files against [the input manifest](config/source_manifest.json) and open the dataset read-only.

From the repository root, install the locked Python 3.11 environment with uv. The reference environment uses Python 3.11.18.

```sh
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements.lock
```

| Command | What it runs |
| --- | --- |
| `./reproduce.sh analysis` | Uses the saved topic assignments, aspect evidence, rating groups and holdout tables under `outputs/`. Rebuilds the final aspect codes, audits, comparison tables, figures and local report. |
| `./reproduce.sh full` | Also fits the baseline, samples and scores reviews, fits the sentence model and rating segments, and then runs the analysis. Downloads pinned language models into `.models/` if needed. The whole-review baseline can use tens of GiB of memory. |

Both modes write machine-readable results under `outputs/` and generate a local PDF at `output/pdf/movie-review-findings.pdf`. Keep the versioned files in `config/` available to reproduce the topic mappings, input checks and blinded audits. The [entry-point script](reproduce.sh) lists the stages in execution order.

## Code layout

| Path | Responsibility |
| --- | --- |
| [`reproduce.sh`](reproduce.sh) | Entry point for both run modes. Resolves paths from the repository root and runs the stages in dependency order. |
| [`config/`](config/) | Source checksums, reference topic assignments, aspect definitions, topic mapping decisions and blinded audit labels. |
| [`scripts/`](scripts/) | `baseline.py` fits whole-review topics. The `refined_*.py` scripts prepare and model sentences. `confirm_aspects.py` scores proposed aspects and `final_aspects.py` writes the final codes. |
| [`scripts/main_analysis.py`](scripts/main_analysis.py) | Computes the within-movie review comparisons. `segments_sample.py`, `segments_fit.py` and `segments_aspects.py` handle rating histories, user groups and the movie-level link, respectively. |
| [`outputs/`](outputs/) | Saved model assignments and analysis tables under `baseline/`, `refined/`, `main/`, `segments/` and `audit/`. The separate `output/` directory holds local documents and is ignored by Git. |

## Pipeline

1. **Fit whole-review topics.** Fit a word TF-IDF and truncated SVD representation on a seeded reservoir sample, project all reviews, then fit BERTopic using mini-batch k-means. A second whole-review model uses the balanced sample and the same MiniLM encoder as the sentence model for comparison.
2. **Build sentence topics.** Sample movies with TagDL scores, sample reviews within movie, predict review sentiment, and balance positive and negative reviews separately for each movie. Split reviews into sentences, screen for evaluative language and mask movie titles and person names. Fit one pooled BERTopic model on the retained sentences.
3. **Code evaluative aspects.** Use keywords and example sentences to map related topics to the same aspect. Evaluate each proposed sentence label with a separate entailment model. Preserve the original topic ID, proposed aspect and final code for inspection.
4. **Compare reviews within movies.** Convert each coded review to a distribution over aspects. Compute pairwise Jensen–Shannon divergence separately for negative and positive reviews of each movie. Average pairs within movie, then average the within-movie differences with equal movie weights. Bootstrap movies while preserving the pairing.
5. **Fit rating segments and link them to reviews.** Sample complete MovieLens user histories, split user–movie pairs into training and holdout sets, and cluster users on low-dimensional residual rating patterns after adjusting for user and movie biases. Use movie-level TagDL correlations to describe the groups. Link held-out high and low ratings to the corresponding movie’s praise or criticism profile, then partition aspect diversity within movies, across movies within a group, and between groups.

## How to read the outputs

### Topic models and aspect coding

| What to inspect | File and fields |
| --- | --- |
| Topics from whole reviews | [Topic table](outputs/baseline/topics.csv). Each row has a `topic`, its `keywords`, and review and film counts. [Per-review assignments](outputs/baseline/review_topics.npy) use array index `review_id - 1`. |
| Topics from sentences | [Topic diagnostics](outputs/refined/topic_diagnostics.csv). Inspect `top_words`, `sentences`, `movies` and `max_movie_share` for a given `topic_id`. [Topic examples](outputs/refined/topic_examples.jsonl) provide sentences nearest each cluster center and randomly drawn examples. |
| Individual sentence assignments | [Sentence topics](outputs/refined/sentence_topics.csv.gz) contains `review_id`, `sentence_id` and `topic_id`. Topic IDs are local to their fitted model. |
| Topic-to-aspect decisions | [Topic crosswalk](outputs/refined/topic_crosswalk.csv) gives the proposed aspect and decision for each topic. The [final codebook](outputs/refined/codebook_final.csv) gives inclusion and exclusion rules. In the [sentence coding table](outputs/refined/aspects_final.csv.gz), `topic_aspect` is the proposal and `aspect` is the confirmed code. A blank final code means the sentence received no confirmed aspect. |
| Comparison to the whole-review baseline | [Matched comparison](outputs/main/matched_comparison.csv) reports `same_movie_match`, `different_movie_match` and `adjusted_excess` for each model on the same eligible reviews. |

### Review divergence

Open [the divergence table](outputs/main/divergence.csv). Select `variant = all_coded` and `metric = js_bits` for the primary comparison. The `negative` and `positive` columns are same-movie, same-sentiment mean divergences in bits. The `difference` column subtracts positive from negative. The columns `ci_low` and `ci_high` give the movie-bootstrap interval conditional on the fitted models and coding. The `draw_mismatch` metric gives the probability of drawing different aspects when sampling one coded mention from each review in a pair. Check [coding coverage](outputs/main/coverage.csv) for which reviews contributed.

### MovieLens segments and movie-level linkage

| Question | File and fields |
| --- | --- |
| How was the cluster count chosen, and who belongs to each group? | [Cluster selection](outputs/segments/cluster_selection.csv) lists candidate `k`, silhouette, refit stability and `selected`. [User assignments](outputs/segments/assignments.csv.gz) map `user_id` to `segment`. [Fit diagnostics](outputs/segments/fit.json) report validation on held-out ratings. |
| Which movie tags describe relative preferences? | [Tag profiles](outputs/segments/segment_tag_profiles.csv) give each segment’s `correlation` between a movie’s TagDL score and the segment’s relative held-out rating residual, calculated across the eligible movies. |
| What is praised or criticized in the movies a group rated? | In [aspect shares](outputs/segments/segment_aspect_shares.csv), select `mode = concordant` and choose `sign = positive` for praise or `negative` for criticism. Compare `share` by `segment` and `aspect`. In [aspect contrasts](outputs/segments/segment_aspect_contrasts.csv), `segment1_minus_2` is the share difference. Multiply by 100 for percentage points. |
| How much aspect diversity lies within or between groups? | In [aspect entropy](outputs/segments/aspect_entropy.csv), select `mode = concordant` and one `sign`. Read `within_movie_fraction`, `between_movies_within_segment_fraction` and `between_segments_fraction`. They sum to one. Multiply each by 100 for percentages. |

In the concordant analysis, a review and its coded sentence must agree in sentiment. Both rating groups receive the same IMDb aspect profile for a given movie and sentiment. The group comparison therefore measures differences in the movies each group rated and their relative weights. The ratings data also support a separate analysis of star-rating disagreement, available in `rating_disagreement` in the fit diagnostics.

## Dataset credit

The Tag Genome 2021 release uses the Creative Commons Attribution–NonCommercial 3.0 license. Its README requests both citations.

- Kotkov, D., Maslov, A., and Neovius, M. (2021). Revisiting the tag relevance prediction problem. *SIGIR 2021*. [DOI](https://doi.org/10.1145/3404835.3463019)
- Vig, J., Sen, S., and Riedl, J. (2012). The tag genome: Encoding community knowledge to support novel interaction. *ACM Transactions on Interactive Intelligent Systems*, 2(3), 13. [DOI](https://doi.org/10.1145/2362394.2362395)
