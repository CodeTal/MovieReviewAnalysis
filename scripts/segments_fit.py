"""Fit rating-only MovieLens segments, then evaluate held-out ratings and describe them with movie tags."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

SEED = 202112
TAGS = """action|adventure|animated|art house|black and white|campy|cerebral|character study|comedy|coming of age|crime|dark comedy|documentary|drama|emotional|family|fantasy|fast paced|film noir|foreign|historical|horror|independent film|low budget|musical|mystery|period piece|psychological|romance|romantic comedy|satire|sci-fi|slow paced|special effects|sports|superhero|surreal|suspense|thriller|war|western""".split('|')


def split_values(users, movies):
    x = (users.astype('uint64') << 32) ^ movies.astype('uint64')
    x += np.uint64(0x9E3779B97F4A7C15 + SEED)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return (x ^ (x >> 31)) % 4 == 0


def bias_fit(u, m, r, nuser, nfilm):
    """Alternating regularized user and film intercepts; only training ratings enter."""
    nu = np.bincount(u, minlength=nuser)
    nm = np.bincount(m, minlength=nfilm)
    overall = r.mean(dtype='float64')
    bm = np.zeros(nfilm)
    for _ in range(12):
        bu = np.bincount(u, r - overall - bm[m], minlength=nuser) / (nu + 8)
        bm = np.bincount(m, r - overall - bu[u], minlength=nfilm) / (nm + 12)
    return overall, bu, bm, nu, nm


def fit_clusters(coords):
    rng = np.random.default_rng(SEED)
    anchor = rng.choice(len(coords), min(2200, len(coords)), replace=False)
    subsamples = [rng.choice(len(coords), int(0.8 * len(coords)), replace=False) for _ in range(3)]
    candidates = {}
    metrics = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=15, random_state=SEED)
        lab = model.fit_predict(coords)
        sil = silhouette_score(coords[anchor], lab[anchor])
        stability = []
        for j, ii in enumerate(subsamples):
            refit = KMeans(n_clusters=k, n_init=8, random_state=SEED + j).fit(coords[ii])
            stability.append(adjusted_rand_score(lab[anchor], refit.predict(coords[anchor])))
        metrics.append(dict(k=k, silhouette=sil, min_share=np.bincount(lab).min()/len(lab),
                            mean_refit_ari=np.mean(stability)))
        candidates[k] = (model, lab)
    metrics = pd.DataFrame(metrics)
    eligible = (metrics.min_share >= .05) & (metrics.mean_refit_ari >= .65)
    # Prespecified fallback if no solution clears both thresholds.
    options = metrics[eligible] if eligible.any() else metrics
    chosen = int(options.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0].k)
    best_model, best_labels = candidates[chosen]
    return best_model, best_labels, metrics


def cluster_movie_effects(m, labels, residual, nfilm, k):
    pair = m * k + labels
    shape = (nfilm, k)
    ct = np.bincount(pair, minlength=nfilm*k).reshape(shape)
    sm = np.bincount(pair, residual, minlength=nfilm*k).reshape(shape)
    means = sm / (ct + 20)
    # Center shrunken offsets at the film's cluster-pooled training fit.
    avg = (means * ct).sum(axis=1) / np.maximum(ct.sum(axis=1), 1)
    return means - avg[:, None]


def rating_disagreement(hold, k):
    """Noise-corrected conditional variance fraction over commonly rated held-out movies."""
    cols = ['raw_rating', 'user_bias_adjusted_rating']
    rows = []
    for c in cols:
        g = hold.groupby(['item_id', 'segment'])[c].agg(['count','mean','var'])
        n = g['count'].unstack().dropna()
        n = n.loc[n.min(axis=1) >= 8]
        if len(n) == 0:
            continue
        w = n.div(n.sum(axis=1), axis=0)
        mean = g['mean'].unstack().loc[n.index]
        var = g['var'].unstack().loc[n.index]
        naive = ((mean.sub((w*mean).sum(axis=1), axis=0)**2)*w).sum(axis=1)
        sampling = (w*(1-w)*var/n).sum(axis=1)
        between = naive - sampling
        within = (w*var).sum(axis=1)
        for item in n.index:
            rows.append((item,c,n.loc[item].sum(),between.loc[item],within.loc[item]))
    out = pd.DataFrame(rows, columns=['item_id','measure','n','between_variance_corrected','within_variance'])
    stats = {}
    rng = np.random.default_rng(SEED)
    for field,g in out.groupby('measure'):
        b = g.between_variance_corrected.to_numpy()
        v = g.within_variance.to_numpy()
        pick = rng.integers(len(g),size=(1200,len(g)))
        ratios = b[pick].mean(1)/(b+v)[pick].mean(1)
        stats[field] = dict(movies=len(g),ratings=int(g.n.sum()),between_fraction=b.mean()/(b+v).mean(),
                            ci=np.quantile(ratios,[.025,.975]).tolist())
    return out, stats


def describe_tags(data, hold, out):
    selected = []
    for block in pd.read_csv(data/'scores/tagdl.csv', chunksize=300000):
        selected.append(block[block.tag.isin(TAGS)])
    tags = pd.concat(selected, ignore_index=True).pivot(index='item_id', columns='tag', values='score')
    n = hold.groupby(['item_id','segment']).size().unstack(fill_value=0)
    sums = hold.groupby(['item_id','segment']).residual.sum().unstack(fill_value=0)
    rows, examples = [], []
    for segment in n:
        ng = n[segment]
        nn = n.sum(axis=1) - ng
        ok = (ng >= 6) & (nn >= 6)
        delta = sums[segment]/ng - (sums.sum(axis=1)-sums[segment])/nn
        tab = tags.join(delta[ok].rename('delta'), how='inner')
        cor = tab.corr()['delta'].drop('delta').sort_values(ascending=False)
        rows.extend(dict(segment=int(segment),tag=tag,correlation=float(x),movies=len(tab)) for tag,x in cor.items())
        ok = (ng >= 20) & (nn >= 20)
        for direction, group in [('higher', delta[ok].nlargest(5)),('lower', delta[ok].nsmallest(5))]:
            for movie, value in group.items():
                examples.append(dict(segment=int(segment),item_id=int(movie),direction=direction,
                                     residual_delta=float(value),group_ratings=int(ng[movie]),other_ratings=int(nn[movie])))
    profiles = pd.DataFrame(rows)
    profiles.to_csv(out/'segment_tag_profiles.csv',index=False)
    examples = pd.DataFrame(examples)
    if len(examples):
        ids = set(examples.item_id)
        titles = {}
        with (data/'raw/metadata.json').open() as f:
            for line in f:
                r = json.loads(line)
                if r['item_id'] in ids:
                    titles[r['item_id']] = r['title']
        examples['title'] = examples.item_id.map(titles)
    examples.to_csv(out/'segment_movie_examples.csv',index=False)
    return sorted(set(TAGS) - set(tags.columns))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('movie_dataset_public_final'))
    p.add_argument('--out', type=Path, default=Path('outputs/segments'))
    args = p.parse_args()
    out = args.out
    ratings = pd.read_csv(out/'sampled_ratings.csv.gz', dtype={'user_id':'int32','item_id':'int32','rating':'float32'})
    duplicates = int(ratings.duplicated(['user_id','item_id']).sum())
    if duplicates:
        ratings = ratings.groupby(['user_id','item_id'], sort=True, as_index=False).rating.mean()
    ids, u = np.unique(ratings.user_id.to_numpy(),return_inverse=True)
    films, m = np.unique(ratings.item_id.to_numpy(),return_inverse=True)
    hold = split_values(ratings.user_id.to_numpy(),ratings.item_id.to_numpy())
    train = ~hold
    r = ratings.rating.to_numpy()
    nu, nm = len(ids), len(films)
    grand, bu, bm, train_counts, item_counts = bias_fit(u[train],m[train],r[train],nu,nm)
    residual = r - grand - bu[u] - bm[m]
    popular = np.flatnonzero(item_counts >= 60)
    popular = popular[np.argsort(-item_counts[popular], kind='stable')[:4000]]
    popidx = np.full(nm,-1)
    popidx[popular] = np.arange(len(popular))
    supported = train & (popidx[m] >= 0)
    uc = np.bincount(u[supported],minlength=nu)
    active = (uc >= 30) & (train_counts >= 40)
    au = np.flatnonzero(active)
    auidx = np.full(nu,-1)
    auidx[au] = np.arange(len(au))
    def matrix(mask):
        a = mask & active[u] & (popidx[m] >= 0)
        X = csr_matrix((residual[a].astype('float32'), (auidx[u[a]], popidx[m[a]])),shape=(len(au),len(popular)))
        return normalize(X)
    train_matrix = matrix(train)
    svd = TruncatedSVD(n_components=10, n_iter=7, random_state=SEED)
    coords = normalize(svd.fit_transform(train_matrix))
    model, lab, validation = fit_clusters(coords)
    # Stable numbers, largest cluster first.
    level = np.empty(model.n_clusters, dtype='int32')
    level[np.argsort(-np.bincount(lab))] = np.arange(1, model.n_clusters+1)
    labels = level[lab]
    validation['selected'] = validation.k == model.n_clusters
    validation.to_csv(out/'cluster_selection.csv', index=False)
    a = hold & active[u] & (popidx[m] >= 0)
    eligible = np.bincount(auidx[u[a]], minlength=len(au)) >= 15
    hold_labs = model.predict(normalize(svd.transform(matrix(hold))))
    assignment = pd.DataFrame(dict(user_id=ids[au],segment=labels,training_ratings=train_counts[au],
                                   supported_training_ratings=uc[au],training_bias=bu[au]))
    assignment.to_csv(out/'assignments.csv.gz',index=False)
    grp = np.full(nu,-1)
    grp[au] = labels
    train_active = train & active[u]
    test_active = hold & active[u]
    offsets = cluster_movie_effects(m[train_active], grp[u[train_active]]-1, residual[train_active],nm,model.n_clusters)
    base = residual[test_active]
    pred = offsets[m[test_active],grp[u[test_active]]-1]
    hold_frame = ratings.loc[test_active,['user_id','item_id','rating']].copy()
    hold_frame.columns = ['user_id','item_id','raw_rating']
    hold_frame['segment'] = grp[u[test_active]]
    hold_frame['residual'] = base
    hold_frame['user_bias_adjusted_rating'] = hold_frame.raw_rating - bu[u[test_active]]
    hold_frame.to_csv(out/'heldout_ratings.csv.gz',index=False,float_format='%.7g')
    # User bootstrap of the pooled squared-error difference with fixed fitted models.
    nobs = np.bincount(auidx[u[test_active]], minlength=len(au))
    se1 = np.bincount(auidx[u[test_active]],weights=base**2,minlength=len(au))
    se2 = np.bincount(auidx[u[test_active]],weights=(base-pred)**2,minlength=len(au))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(1000):
        ix = rng.integers(len(au), size=len(au))
        boot.append(np.sqrt(se1[ix].sum()/nobs[ix].sum())-np.sqrt(se2[ix].sum()/nobs[ix].sum()))
    dis, direct = rating_disagreement(hold_frame,model.n_clusters)
    dis.to_csv(out/'direct_rating_variance.csv',index=False)
    missing_tags = describe_tags(args.data, hold_frame, out)
    summary = assignment.groupby('segment').agg(users=('user_id','size'),median_training_ratings=('training_ratings','median'),
                                                 mean_training_bias=('training_bias','mean'))
    summary['heldout_ratings'] = hold_frame.groupby('segment').size()
    summary['mean_heldout_rating'] = hold_frame.groupby('segment').raw_rating.mean()
    summary.to_csv(out/'segment_summary.csv')
    report = dict(seed=SEED,duplicate_user_movie_rows=duplicates,sampled_users=nu,sampled_distinct_movies=nm,
                  unique_sampled_ratings=len(ratings),sampled_training_ratings=int(train.sum()),
                  sampled_heldout_ratings=int(hold.sum()), supported_movies=len(popular),segmented_users=len(au),
                  segmented_training_ratings=int(train_active.sum()),segmented_heldout_ratings=int(test_active.sum()),
                  k=model.n_clusters,svd_components=10,svd_explained_variance=float(svd.explained_variance_ratio_.sum()),
                  split_history_eligible_users=int(eligible.sum()),
                  split_history_agreement=float((hold_labs[eligible] == lab[eligible]).mean()),
                  split_history_ari=float(adjusted_rand_score(lab[eligible],hold_labs[eligible])),
                  baseline_rmse=float(np.sqrt(np.mean(base**2))),segment_rmse=float(np.sqrt(np.mean((base-pred)**2))),
                  rmse_improvement_user_bootstrap_ci=np.quantile(boot,[.025,.975]).tolist(),
                  rating_disagreement=direct,missing_prespecified_tagdl_tags=missing_tags)
    (out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
