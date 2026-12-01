"""Join held-out rating portfolios to IMDb review-aspect profiles using only item_id."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import xlogy
from threadpoolctl import threadpool_limits

SEED = 202112
SIGNS = ('positive','negative')


def entropy(x):
    return -xlogy(x,x).sum(axis=-1) / np.log(2)


def movie_profiles(sentences, concordant, minimum):
    valid = sentences['aspect'].notna() & sentences.aspect.str.strip().ne('')
    if concordant:
        valid &= sentences.review_sign == sentences.sentence_sign
    frame = sentences[valid]
    # Every coded review contributes one unit of mass, however many sentences it contains.
    counts = frame.groupby(['item_id','review_sign','review_id','aspect']).size().unstack(fill_value=0)
    counts = counts.div(counts.sum(axis=1),axis=0)
    groups = counts.groupby(level=['item_id','review_sign'])
    supported = groups.size().unstack().reindex(columns=SIGNS).fillna(0).min(axis=1) >= minimum
    movies = supported.index[supported]
    profiles = groups.mean().loc[lambda d: d.index.get_level_values('item_id').isin(movies)].sort_index()
    supports = groups.size().reindex(profiles.index)
    return profiles, supports, counts


def components(weights, profiles, h_movie):
    mass = weights.sum(axis=1)
    total = mass.sum()
    ps = mass/total
    qs = (weights @ profiles)/mass[:, None]
    overall = ps @ qs
    h_overall = entropy(overall)
    h_s = ps @ entropy(qs)
    within_film = (weights.sum(axis=0) @ h_movie)/total
    measures = np.array([h_overall, within_film, h_s-within_film, h_overall-h_s])
    return measures, qs


def stratified_permutation(user_profiles, labels, user_stats, linked, k, observed, reps):
    # Retain each active rater's portfolio; shuffle segment membership only across similar users.
    axes = [user_stats.training_ratings.to_numpy(),user_stats.training_bias.to_numpy(),linked]
    strata = []
    for x in axes:
        cut = np.unique(np.quantile(x,[.25,.5,.75]))
        strata.append(np.digitize(x, cut))
    code = strata[0]*16 + strata[1]*4 + strata[2]
    blocks = [np.flatnonzero(code==v) for v in np.unique(code)]
    rng = np.random.default_rng(SEED+11)
    sizes = np.bincount(labels,minlength=k)
    ps = sizes/sizes.sum()
    overall = entropy(user_profiles.mean(axis=0))
    def statistic(permuted):
        sums = np.array([user_profiles[permuted==i].sum(axis=0) for i in range(k)])
        return overall - ps @ entropy(sums/sizes[:,None])
    draws = []
    for _ in range(reps):
        permuted = labels.copy()
        for block in blocks:
            permuted[block] = rng.permutation(labels[block])
        draws.append(statistic(permuted))
    return dict(permutations=reps, permutation_null_median_bits=float(np.median(draws)),
                permutation_null_p95_bits=float(np.quantile(draws,.95)),
                permutation_p=float((1+np.sum(np.asarray(draws) >= observed))/(1+len(draws))))


def analyze(ratings, assigned, profile, review_rows, sign, mode, out_scores, out_summary, out_contrasts, bootstrap, permutations):
    test = ratings[(ratings.raw_rating>=4) if sign=='positive' else (ratings.raw_rating<=2)]
    tab = test[test.item_id.isin(profile.index)]
    if tab.empty:
        raise ValueError(f'No linked held-out ratings for {sign} / {mode}')
    u, ui = np.unique(tab.user_id.to_numpy(),return_inverse=True)
    films, fi = np.unique(tab.item_id.to_numpy(),return_inverse=True)
    sizes = np.bincount(ui)
    meta = assigned.reindex(u)
    labels = meta.segment.to_numpy()-1
    k = int(assigned.segment.max())
    user_film = csr_matrix((1/sizes[ui],(ui,fi)),shape=(len(u),len(films)))
    weights = np.array([np.asarray(user_film[labels==s].sum(axis=0)).ravel() for s in range(k)])
    assert np.all(weights.sum(axis=1)>0), 'Every segment must be represented'
    profile = profile.reindex(films)
    p = profile.to_numpy()
    np.testing.assert_allclose(p.sum(axis=1),1)
    movie_h = entropy(p)
    est, qs = components(weights,p,movie_h)
    rng = np.random.default_rng(SEED)
    boot, contrasts = [], []
    for _ in range(bootstrap):
        count = rng.multinomial(len(films),np.ones(len(films))/len(films))
        meas, q = components(weights*count,p,movie_h)
        boot.append(meas)
        if k == 2:
            contrasts.append(q[0]-q[1])
    boot = np.array(boot)
    fractions = boot[:,1:] / boot[:,0,None]
    row = dict(mode=mode,sign=sign,eligible_sign_ratings=len(test),linked_ratings=len(tab),
               linked_fraction=len(tab)/len(test),eligible_sign_users=test.user_id.nunique(),linked_users=len(u),
               linked_movies=len(films),effective_movies=(weights.sum()**2/(weights.sum(axis=0)**2).sum()),
               total_bits=float(est[0]),bootstrap_movies=bootstrap)
    halves = ('within_movie','between_movies_within_segment','between_segments')
    for j,name in enumerate(halves,1):
        row[f'{name}_bits'] = float(est[j])
        row[f'{name}_fraction'] = float(est[j]/est[0])
        row[f'{name}_fraction_ci_low'],row[f'{name}_fraction_ci_high'] = np.quantile(fractions[:,j-1],[.025,.975])
    nested_ci = None
    if mode == 'concordant':
        # Resample both titles and independent review records within each selected title copy.
        by_movie = review_rows.xs(sign, level='review_sign').groupby(level='item_id',sort=False)
        grouped = [by_movie.get_group(film).reindex(columns=profile.columns).to_numpy() for film in films]
        volumes = np.array([len(x) for x in grouped])
        width = volumes.max()
        padded = np.zeros((len(films),width,p.shape[1]))
        for i, x in enumerate(grouped):
            padded[i,:len(x)] = x
        positions = np.arange(width)
        nested_shares, nested_diff = [], []
        for _ in range(bootstrap):
            movie = rng.integers(len(films), size=len(films))
            n = volumes[movie,None]
            idx = (rng.random((len(films),width))*n).astype(int)
            sample = padded[movie[:,None],idx]
            bp = (sample*(positions < n)[:,:,None]).sum(axis=1)/n
            comp, q = components(weights[:,movie],bp,entropy(bp))
            nested_shares.append(comp[-1]/comp[0])
            if k == 2:
                nested_diff.append(q[0]-q[1])
        row['nested_between_segments_ci_low'],row['nested_between_segments_ci_high'] = np.quantile(nested_shares,[.025,.975])
        if k == 2:
            nested_ci = np.quantile(nested_diff,[.025,.975],axis=0)
    if mode == 'concordant':
        row.update(stratified_permutation(user_film @ p,labels,meta,sizes,k,est[-1],permutations))
    for i, q in enumerate(qs):
        linked = tab[tab.segment == i+1]
        for a, value in zip(profile.columns,q):
            out_scores.append(dict(mode=mode,sign=sign,segment=i+1,aspect=a,share=value,
                                   ratings=len(linked),users=linked.user_id.nunique(),movies=linked.item_id.nunique()))
    if k == 2:
        ci = np.quantile(contrasts,[.025,.975],axis=0)
        for i, aspect in enumerate(profile.columns):
            contrast = dict(mode=mode,sign=sign,aspect=aspect,segment1_minus_2=qs[0,i]-qs[1,i],ci_low=ci[0,i],ci_high=ci[1,i])
            if nested_ci is not None:
                contrast.update(nested_ci_low=nested_ci[0,i],nested_ci_high=nested_ci[1,i])
            out_contrasts.append(contrast)
    out_summary.append(row)


def standardize_exposure(ratings, profiles, bootstrap):
    """Give both segments the same uniform title exposure; retain sign-rate differences on those titles."""
    counts = ratings.groupby(['item_id','segment']).size().unstack(fill_value=0)
    available = profiles.index.get_level_values('item_id').unique()
    titles = counts.index[counts.min(axis=1).ge(8) & counts.index.isin(available)]
    if not len(titles):
        raise ValueError('No common titles with >=8 held-out ratings in each segment')
    counts = counts.reindex(titles)
    summary, contrasts = [], []
    for sign in SIGNS:
        signed = ratings[(ratings.raw_rating>=4) if sign=='positive' else (ratings.raw_rating<=2)]
        events = signed.groupby(['item_id','segment']).size().unstack(fill_value=0).reindex(titles,fill_value=0)
        # Jeffreys smoothing for a binary sign event on a segment-film pair.
        weights = ((events+.5)/(counts+1)).to_numpy().T
        profile = profiles.xs(sign,level='review_sign').reindex(titles)
        p = profile.to_numpy()
        h = entropy(p)
        est, q = components(weights,p,h)
        rng = np.random.default_rng(SEED)
        diffs, shares = [], []
        for _ in range(bootstrap):
            m = rng.multinomial(len(titles),np.ones(len(titles))/len(titles))
            b, qb = components(weights*m,p,h)
            shares.append(b[3]/b[0])
            if len(q) == 2:
                diffs.append(qb[0]-qb[1])
        low,high = np.quantile(shares,[.025,.975])
        summary.append(dict(sign=sign,common_movies=len(titles),heldout_ratings=int(counts.to_numpy().sum()),
                            sign_ratings=int(events.to_numpy().sum()),between_segments_fraction=est[3]/est[0],
                            fraction_ci_low=low,fraction_ci_high=high))
        if len(q) == 2:
            low, high = np.quantile(diffs,[.025,.975],axis=0)
            for a, delta, lo, hi in zip(profile.columns,q[0]-q[1],low,high):
                contrasts.append(dict(sign=sign,aspect=a,segment1_minus_2=delta,ci_low=lo,ci_high=hi))
    return pd.DataFrame(summary),pd.DataFrame(contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refined',type=Path,default=Path('outputs/refined'))
    p.add_argument('--out',type=Path,default=Path('outputs/segments'))
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--permutations',type=int,default=499)
    args = p.parse_args()
    sentences = pd.read_csv(args.refined/'aspects_final.csv.gz',usecols=['item_id','review_id','review_sign','sentence_sign','aspect'])
    assigned = pd.read_csv(args.out/'assignments.csv.gz').set_index('user_id')
    ratings = pd.read_csv(args.out/'heldout_ratings.csv.gz',usecols=['user_id','item_id','segment','raw_rating'])
    summary, scores, contrasts, supports = [], [], [], []
    for mode, concordant, minimum in [('concordant',True,2),('all_coded',False,2),('concordant_min4',True,4)]:
        profile, support, review_rows = movie_profiles(sentences,concordant,minimum)
        tab = profile.copy()
        tab['n_coded_reviews'] = support
        tab['mode'] = mode
        supports.append(tab.reset_index())
        if mode == 'concordant':
            common, standardized = standardize_exposure(ratings,profile,args.bootstrap)
            common.to_csv(args.out/'common_exposure_entropy.csv',index=False)
            standardized.to_csv(args.out/'common_exposure_contrasts.csv',index=False)
        for sign in SIGNS:
            analyze(ratings,assigned,profile.xs(sign,level='review_sign'),review_rows,sign,mode,scores,summary,contrasts,args.bootstrap,args.permutations)
    pd.concat(supports).to_csv(args.out/'movie_aspect_profiles.csv.gz',index=False)
    pd.DataFrame(scores).to_csv(args.out/'segment_aspect_shares.csv',index=False)
    pd.DataFrame(contrasts).to_csv(args.out/'segment_aspect_contrasts.csv',index=False)
    pd.DataFrame(summary).to_csv(args.out/'aspect_entropy.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
