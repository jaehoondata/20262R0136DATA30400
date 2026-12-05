"""Review-metadata model: how well do the rating, helpful_vote and verified_purchase values of a query's five reviews
fit each candidate product?

Each field is categorical (rating 1-5; helpful votes in 6 bins 0 | 1 | 2-3 | 4-10 | 11-30 | 31+; verified yes/no).
A product has its own category distribution theta with a Dirichlet prior:
    category counts of the reviews ~ Multinomial(theta),   theta ~ Dirichlet(s * p)
p is the share of each category over all train reviews and s is fitted by maximum likelihood on the train instances
(one value per field). theta is integrated out (Dirichlet-multinomial), so:
  - a product with no known reviews is scored by the same prior for every product (a constant within a query);
  - a product that is a train answer is scored given the counts of its train instance's reviews
    (posterior predictive, Dirichlet(s * p + known counts)).
The candidate's score is the sum over fields of log p(query counts), minus the query's best candidate.
A catalog-text prediction of p (as in src/dates.py) was tried and over-fitted, so the prior is shared.

Only provided data is used: the three fields of the train and query reviews and the train answers. Review text is not
read.
"""
import numpy as np
from scipy.special import gammaln

HELPFUL_BINS = np.array([1, 2, 4, 11, 31])
S_GRID = np.exp(np.linspace(np.log(0.05), np.log(200), 80))


def field_codes(instances):
    """Per field: (category of every review shaped (instances, reviews), number of categories)."""
    rating = np.array([[r["rating"] for r in x["reviews"]] for x in instances], dtype=float)
    helpful = np.array([[r["helpful_vote"] for r in x["reviews"]] for x in instances], dtype=float)
    verified = np.array([[bool(r["verified_purchase"]) for r in x["reviews"]] for x in instances], dtype=int)
    return {"rating": (np.clip(np.rint(rating), 1, 5).astype(int) - 1, 5),
            "helpful": (np.searchsorted(HELPFUL_BINS, helpful, side="right"), len(HELPFUL_BINS) + 1),
            "verified": (verified, 2)}


def counts(codes, n_cat):
    return np.stack([(codes == k).sum(-1) for k in range(n_cat)], -1).astype(float)


def dm_loglik(c, alpha):
    """Dirichlet-multinomial log p(counts c | alpha), without the multinomial coefficient (constant within a query)."""
    a = alpha.sum(-1)
    return gammaln(a) - gammaln(a + c.sum(-1)) + (gammaln(alpha + c) - gammaln(alpha)).sum(-1)


def fit(train, item_index, n_items):
    """Shared prior p and concentration s per field, and the known counts of the train answers."""
    item = np.array([item_index[x["item_id"]] for x in train])
    model = {}
    for name, (codes, n_cat) in field_codes(train).items():
        c = counts(codes, n_cat)
        p = c.sum(0) / c.sum()
        s = S_GRID[int(np.argmax([dm_loglik(c, s * p).mean() for s in S_GRID]))]
        known = np.zeros((n_items, n_cat))
        np.add.at(known, item, c)
        model[name] = {"p": p, "s": float(s), "known": known}
    return model


def score(model, codes, cand_idx, use_known=True, known=None, hide=None):
    """Log-likelihood of each query's field counts under each candidate, minus the query's best candidate.

    codes: field_codes() of the queries. use_known: score train answers given their known counts. known: optional
    {field: counts per product} replacing the fitted ones. hide: boolean mask over (query, candidate) of pairs that
    must not use known counts.
    """
    out = np.zeros(cand_idx.shape)
    for name, m in model.items():
        c, n_cat = codes[name]
        alpha = np.broadcast_to(m["s"] * m["p"], cand_idx.shape + (n_cat,))
        if use_known:
            kn = (known or {}).get(name, m["known"])[cand_idx]
            if hide is not None:
                kn = np.where(hide[..., None], 0.0, kn)
            alpha = alpha + kn
        out += dm_loglik(counts(c, n_cat)[:, None, :], alpha)
    return out - out.max(1, keepdims=True)
