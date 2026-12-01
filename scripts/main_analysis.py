"""Compare review-aspect distributions within the same movie and polarity."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import entr

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "main"
REFINED = ROOT / "outputs" / "refined"
SIGNS = ["negative", "positive"]
SEED = 210734
N_BOOT = 5000


def read_inputs():
    reviews = pd.read_csv(REFINED / "reviews.csv.gz")
    sentences = pd.read_csv(REFINED / "aspects_final.csv.gz", low_memory=False)
    assert not reviews.review_id.duplicated().any()
    assert not sentences.duplicated(["review_id", "sentence_id"]).any()
    assert set(sentences.review_id) <= set(reviews.review_id)
    keys = sentences[["review_id", "item_id", "review_sign"]].drop_duplicates()
    assert len(keys.merge(reviews[["review_id", "item_id", "review_sign"]])) == len(keys)
    assert set(reviews.review_sign) == set(SIGNS)
    return reviews, sentences


def bootstrap_estimates(differences):
    n = len(differences)
    rng = np.random.default_rng(SEED)
    means = np.concatenate([
        differences[rng.integers(n, size=(100, n))].mean(axis=1)
        for _ in range(N_BOOT // 100)
    ])
    return np.quantile(means, [0.025, 0.975])


def review_vectors(sentences, reviews, field):
    counts = pd.crosstab(sentences.review_id, sentences[field])
    labels = counts.columns.tolist()
    x = counts.to_numpy(dtype=float)
    total = x.sum(axis=1)
    metadata = reviews.set_index("review_id").loc[counts.index, ["item_id", "review_sign", "review_score"]]
    metadata = metadata.assign(mentions=total).reset_index()
    return metadata, labels, x / total[:, None]


def pair_means(x):
    a, b = np.triu_indices(len(x), 1)
    left, right = x[a], x[b]
    midpoint = (left + right) * 0.5
    js = (entr(midpoint) - 0.5 * (entr(left) + entr(right))).sum(axis=1) / np.log(2)
    # Expected distance if a single mention is sampled independently from each review.
    mismatch = 1 - np.sum(left * right, axis=1)
    return float(js.mean()), float(mismatch.mean())


def fixed_two_js(x, totals):
    """Exact expected JSD after sampling two coded sentences per review without replacement."""
    c = np.rint(x * totals[:, None])
    n = totals[:, None]
    p_two = c * (c - 1) / (n * (n - 1))
    p_one = 2 * c * (n - c) / (n * (n - 1))
    prob = [1 - p_one - p_two, p_one, p_two]
    a, b = np.triu_indices(len(n), 1)
    expected = np.zeros(len(a))
    for j, left in enumerate((0., .5, 1.)):
        for k, right in enumerate((0., .5, 1.)):
            loss = (entr((left+right)/2) - (entr(left)+entr(right))/2) / np.log(2)
            expected += loss * (prob[j][a] * prob[k][b]).sum(axis=1)
    return float(expected.mean())


def estimate_variant(name, metadata, labels, matrix, min_reviews):
    by_sign, shares = [], []
    for (movie, sign), part in metadata.groupby(["item_id", "review_sign"], sort=True):
        if len(part) < min_reviews:
            continue
        x = matrix[part.index]
        js, mismatch = pair_means(x)
        fixed = fixed_two_js(x, part.mentions.to_numpy()) if name == "at_least_2_coded_sentences" else np.nan
        by_sign.append([movie, sign, len(part), int(part.mentions.sum()), js, mismatch, fixed])
        shares.append([movie, sign, *x.mean(axis=0)])
    if not by_sign:
        raise ValueError(f"No paired data available for {name}")
    movies = pd.DataFrame(by_sign, columns=["item_id", "review_sign", "n_reviews", "n_mentions", "js_bits", "draw_mismatch", "fixed_two_js_bits"])
    supported = movies.item_id.value_counts().loc[lambda a: a == 2].index
    movies = movies[movies.item_id.isin(supported)]
    aspect_shares = pd.DataFrame(shares, columns=["item_id", "review_sign", *labels])
    aspect_shares = aspect_shares[aspect_shares.item_id.isin(supported)]
    records = []
    metrics = ["js_bits", "draw_mismatch"]
    if name == "at_least_2_coded_sentences":
        metrics.append("fixed_two_js_bits")
    for metric in metrics:
        paired = movies.pivot(index="item_id", columns="review_sign", values=metric)
        differences = (paired.negative - paired.positive).to_numpy()
        low, high = bootstrap_estimates(differences)
        records.append(dict(variant=name, metric=metric, movies=len(paired),
                            negative_reviews=int(movies.query("review_sign == 'negative'").n_reviews.sum()),
                            positive_reviews=int(movies.query("review_sign == 'positive'").n_reviews.sum()),
                            negative=paired.negative.mean(), positive=paired.positive.mean(),
                            difference=differences.mean(), ci_low=low, ci_high=high,
                            fraction_negative_higher=(differences > 1e-12).mean(),
                            fraction_tied=np.isclose(differences, 0, atol=1e-12).mean()))
    return movies.assign(variant=name), aspect_shares.assign(variant=name), records


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reviews, sentences = read_inputs()
    coded = sentences.loc[sentences.aspect.notna() & sentences.aspect.ne("")].copy()
    aspect_rows = []
    eligible_rows = []
    movie_rows = []
    estimates = []
    all_meta, labels, all_matrix = review_vectors(coded, reviews, "aspect")
    direction = coded[coded.sentence_sign == coded.review_sign]
    dir_meta, dir_labels, dir_matrix = review_vectors(direction, reviews, "aspect")
    high_conf = (all_meta.review_score >= .90) | (all_meta.review_score <= .10)
    designs = [
        ("all_coded", all_meta, labels, all_matrix, 2),
        ("concordant_sentence_sign", dir_meta, dir_labels, dir_matrix, 2),
        ("at_least_4_reviews_per_sign", all_meta, labels, all_matrix, 4),
        ("at_least_2_coded_sentences", all_meta[all_meta.mentions >= 2], labels, all_matrix, 2),
        ("review_confidence_90pct", all_meta[high_conf], labels, all_matrix, 2),
    ]
    proposed = sentences[sentences.topic_aspect.notna()].copy()
    proposed["aspect"] = proposed.topic_aspect
    meta, aspects, x = review_vectors(proposed, reviews, "aspect")
    designs.append(("topic_only_before_confirmation", meta, aspects, x, 2))
    for name, excluded in [
        ("excluding_genre_audience_fit", ["Horror and scare appeal", "Family audience fit"]),
        ("excluding_acting_and_casting", ["Acting and casting"]),
        ("excluding_direction_relationships", ["Direction", "Relationships and chemistry"]),
    ]:
        meta, aspects, x = review_vectors(coded[~coded.aspect.isin(excluded)], reviews, "aspect")
        designs.append((name, meta, aspects, x, 2))
    explicit_aspects = pd.read_csv(REFINED / "explicit_aspect_codes.csv.gz")
    explicit_aspects = explicit_aspects[explicit_aspects.aspect.notna() & explicit_aspects.aspect.ne("")]
    meta, aspects, x = review_vectors(explicit_aspects, reviews, "aspect")
    designs.append(("explicit_aspect_terms", meta, aspects, x, 2))
    # Limited sensitivity to reviews where authors explicitly gave a ten-point score.
    stated = pd.read_csv(OUTPUT.parent / "audit" / "stated_scores.csv.gz").set_index("review_id")
    declared = all_meta.review_id.map(stated.stated_sign)
    known = declared.isin(SIGNS)
    corrected = all_meta.copy()
    corrected.loc[known, "review_sign"] = declared[known]
    designs.append(("override_with_stated_sign", corrected, labels, all_matrix, 2))
    explicit = corrected[known]
    enough = explicit.groupby(["item_id", "review_sign"]).size().unstack(fill_value=0).reindex(columns=SIGNS, fill_value=0)
    if (enough.min(axis=1) >= 2).any():
        designs.append(("stated_sign_only", explicit, labels, all_matrix, 2))
    for name, meta, aspects, matrix, min_n in designs:
        movie_stats, shares, rows = estimate_variant(name, meta, aspects, matrix, min_n)
        estimates.extend(rows)
        movie_rows.append(movie_stats)
        aspect_rows.append(shares)
        eligible_rows.extend((name, rid) for rid in meta.loc[meta.item_id.isin(movie_stats.item_id), "review_id"])
    pd.concat(movie_rows).to_csv(OUTPUT / "per_movie.csv.gz", index=False)
    pd.concat(aspect_rows).to_csv(OUTPUT / "aspect_shares_by_movie.csv.gz", index=False)
    pd.DataFrame(eligible_rows, columns=["variant", "review_id"]).to_csv(OUTPUT / "eligible_reviews.csv.gz", index=False)
    pd.DataFrame(estimates).to_csv(OUTPUT / "divergence.csv", index=False)
    summary = pd.concat(aspect_rows).groupby(["variant", "review_sign"]).mean(numeric_only=True).drop(columns="item_id")
    summary.T.to_csv(OUTPUT / "aspect_shares.csv")
    coverage = reviews.groupby("review_sign").size().rename("selected_reviews").to_frame()
    for name, meta in [("coded", all_meta), ("concordant", dir_meta)]:
        coverage[name + "_reviews"] = meta.groupby("review_sign").size()
        coverage[name + "_sentences"] = meta.groupby("review_sign").mentions.sum().astype(int)
        coverage[name + "_median_mentions_per_nonempty_review"] = meta.groupby("review_sign").mentions.median()
    coverage.to_csv(OUTPUT / "coverage.csv")
    print(pd.DataFrame(estimates).round(4).to_string(index=False))


def concentration(x, meta):
    """Compare same-film and distinct-film topic match rates with equal movie weights."""
    film = meta.groupby("item_id", sort=True).indices
    means = []
    within = []
    for idx in film.values():
        rows = x[idx]
        n = len(idx)
        total = rows.sum(axis=0)
        within.append((np.dot(total, total) - (rows * rows).sum()) / (n * (n - 1)))
        means.append(total / n)
    m = np.array(means)
    k = len(m)
    total = m.sum(axis=0)
    cross = (np.dot(total, total) - (m * m).sum()) / (k * (k - 1))
    w = np.mean(within)
    return dict(n_movies=k, n_reviews=len(meta), topics=x.shape[1], same_movie_match=w,
                different_movie_match=cross, excess_match=w-cross, adjusted_excess=(w-cross)/(1-cross))


def comparison():
    reviews, sentences = read_inputs()
    eligible = pd.read_csv(OUTPUT / "eligible_reviews.csv.gz")
    selected = eligible.loc[eligible.variant == "all_coded", "review_id"]
    coded = sentences[sentences.review_id.isin(selected) & sentences.aspect.notna() & sentences.aspect.ne("")]
    meta, _, final = review_vectors(coded, reviews, "aspect")
    meta2, _, raw = review_vectors(coded, reviews, "topic_id")
    all_kept = sentences[sentences.review_id.isin(selected)]
    meta_all, _, raw_all = review_vectors(all_kept, reviews, "topic_id")
    assert meta.review_id.equals(meta2.review_id) and meta.review_id.equals(meta_all.review_id)
    mapping = np.load(ROOT / "outputs/baseline/review_topics.npy", mmap_mode="r")
    baseline_labels = mapping[meta.review_id.to_numpy() - 1]
    base = pd.get_dummies(baseline_labels, dtype=float).to_numpy()
    matched = pd.read_csv(ROOT / "outputs/baseline/matched_semantic_topics.csv").set_index("review_id")
    semantic = pd.get_dummies(matched.loc[meta.review_id,"topic_id"],dtype=float).to_numpy()
    result = []
    for label, x in [("whole_review_baseline", base), ("matched_whole_review_semantic", semantic), ("refined_all_raw_topics", raw_all), ("refined_mapped_raw_topics", raw), ("refined_aspects", final)]:
        result.append({"model":label, **concentration(x, meta)})
    pd.DataFrame(result).to_csv(OUTPUT / "matched_comparison.csv", index=False)
    print(pd.DataFrame(result).round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-baseline", action="store_true")
    args = parser.parse_args()
    if args.compare_baseline:
        comparison()
    else:
        main()
