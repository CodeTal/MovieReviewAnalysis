# Rating segments and movie-level linkage

Run these commands from the project root using the project environment.

```bash
.venv/bin/python scripts/segments_sample.py
.venv/bin/python scripts/segments_fit.py
# Run after the sentence-level evidence check has written aspects_final.csv.gz.
.venv/bin/python scripts/segments_aspects.py
```

## MovieLens segmentation

The sampler reads every ratings line. A fixed SplitMix64 hash of the user ID selects about one user in six and retains their entire history. Repeated ratings of one movie by the same sampled user are averaged before splitting. The sampled data contain 39,895 repeated user–movie pairs. Ratings conflict within 31,399 of these pairs. The records carry no timestamps. A separate fixed hash of user and movie assigns 25% of distinct pairs to a held-out set.

A regularized additive user and movie intercept model is fitted to training ratings by alternating least squares (12 iterations, user penalty 8, movie penalty 12). We retain the 4,000 most-rated training movies with at least 60 ratings. Segmentation requires 40 training ratings per user including at least 30 on these movies. Each observed training matrix entry is the rating minus the fitted intercepts and global mean. Missing entries are set to zero after centering. Each user's residual vector is L2-normalized. A randomized truncated SVD reduces the matrix to ten dimensions. The projected rows are normalized again to capture direction of preference.

Euclidean K-means fits two through six clusters. We maximize silhouette on a fixed random sample of 2,200 users among solutions with at least 5% of users per cluster and mean user-subsample adjusted Rand index (ARI) of at least .65. Three refits of K-means on 80% user subsamples hold the representation fixed and predict clusters on the same evaluation sample. A separate check projects each user's held-out ratings into the already fitted space and compares assignments for those with at least 15 supported held-out ratings. Segment numbers follow descending training size.

The predictive check adds a training segment-by-movie residual mean to the additive baseline. Offsets shrink toward zero with 20 pseudoratings and are centered by the movie's training segment counts. The held-out RMSE gain uses all held-out observations for segmented users. Its 95% interval resamples users with the fitted models fixed. Tag descriptions correlate 41 prespecified movie-level TagDL descriptors with the segment-minus-other difference in mean held-out residual rating across movies. Each compared group needs six held-out ratings per movie. These are descriptive correlations across films. TagDL scores themselves incorporate review- and rating-derived features.

For direct star-rating disagreement we retain common movies with eight held-out observations in every segment. Within each movie, the between term is the empirical share-weighted variance of segment means, corrected for the estimated sampling variance of the group means. The correction is the sum over segments of w(1−w)s²/n for movie-specific segment share w, sample variance s² and count n. The within term averages those sample variances weighted by w. Movies then receive equal weight when pooling each term. The reported fraction is pooled between divided by pooled between plus pooled within. Movies are bootstrapped for intervals. Both raw ratings and ratings after subtracting the training-estimated user bias are reported.

## Ecological aspect analysis

Use held-out ratings of at least four stars for positive outcomes and at most two stars for negative outcomes. The input is the evidence-checked subset in `outputs/refined/aspects_final.csv.gz`. A title's positive profile uses coded positive sentences in predicted-positive IMDb reviews. Its negative profile uses coded negative sentences in predicted-negative reviews. First normalize each coded review's aspect counts to one, then average its distribution with those of other eligible reviews of that title and sign. Keep titles with at least two such reviews of each sign. Sensitivity analyses include all coded sentences within each sign or require four coded concordant reviews per sign. Uncategorized sentences and reviews with no eligible coded sentences make no contribution.

Each linked MovieLens user contributes a total weight of one per sign, divided equally among their qualifying held-out rating pairs on supported titles. This produces a weight for each segment and movie. Within title and sign, every segment receives the same IMDb profile. If M is a randomly drawn movie, S the linked rater's segment and A an aspect drawn from the movie's profile, the identity in bits is

```
H(A) = H(A | M,S) + I(A; M | S) + I(A; S).
```

The first term averages within-title aspect diversity. The second captures differences among film profiles within segments. The third captures differences between segment portfolios. This partitions uncertainty of an aspect drawn from the linked corpus. Individual IMDb authors’ motivations and segment memberships are unobserved. Matching any pair of segments to exactly the same sign-specific film weights forces identical aspect profiles. The signs of all comparisons come from independent MovieLens stars and predicted IMDb sentiment.

Movie bootstraps resample the linked titles with replacement, carrying their aspect distributions and original user-normalized weights. Percentile intervals condition on the fitted topic model, rating segments and per-film profiles. Sparse review counts can inflate apparent differences between movie profiles. For the primary concordant profiles, a second, nested bootstrap also resamples the eligible IMDb reviews within each drawn copy of a title. The nested intervals capture review composition uncertainty conditional on the assigned codes. A 499-replicate reference shuffles segment membership among users within coarse strata of training activity, training rating bias and number of linked ratings. A small permutation probability tests association for this constructed portfolio statistic under within-stratum exchangeability. Selected aspect differences and their intervals are descriptive and have no multiplicity adjustment.

A common-exposure sensitivity gives each segment an equal prior chance of rating each common title, using titles with at least eight held-out ratings in each segment. Each segment and title then receives weight proportional to the segment's held-out probability of the sign on that title, estimated with Jeffreys smoothing, (count of sign + 0.5)/(count of all ratings + 1). This comparison removes differing exposure frequencies and preserves differing high/low rating propensities. It uses equal segment prior weights and a more frequently rated title subset.

## Outputs

- `sampling.json`, `fit.json` and `cluster_selection.csv` record the analytic population, validation measures and cluster selection.
- `segment_summary.csv`, `segment_tag_profiles.csv` and `segment_movie_examples.csv` describe the groups. Examples are extreme mean differences from films with 20 or more held-out ratings per group.
- `assignments.csv.gz`, `heldout_ratings.csv.gz` and `direct_rating_variance.csv` preserve user-level segment membership, held-out inputs and film-level decomposition terms.
- `movie_aspect_profiles.csv.gz`, `segment_aspect_shares.csv`, `segment_aspect_contrasts.csv` and `aspect_entropy.csv` record matched profiles, segment mixtures, exploratory contrasts and decompositions. Shares and fractions lie on a 0–1 scale. Multiply by 100 for percentages or percentage-point differences.
- `common_exposure_entropy.csv` and `common_exposure_contrasts.csv` contain the exposure sensitivity.

The delivered profile and entropy tables use the sentence-level confirmed aspects in `outputs/refined/aspects_final.csv.gz`. Their concordant film profiles match the independently reconstructed main-analysis profiles for all 1,228 paired movies.
