"""Review-date model: how well do the dates of a query's five reviews fit each candidate product?

A product's reviews cluster in calendar time. Each product has its own centre mu and spread sigma of review dates:
    review date ~ Normal(mu, sigma^2),   mu ~ Normal(m, tau^2),   log sigma ~ Normal(l, omega^2)
m and l are predicted from the catalog text by a ridge regression fitted on the train instances; mu is integrated out
in closed form and sigma on a grid. The same formula scores two kinds of candidate:
  - a product with no known reviews:  log p(query dates | catalog text)
  - a product that is a train answer: log p(query dates | catalog text, the dates of its train instance's reviews)
                                      = log p(query and train dates together) - log p(train dates)
Both are densities of the same query dates, so they are directly comparable.

The regression is cross-fitted over N_FOLDS groups of products: a product's prediction comes from a model fitted
without the train instances of its own group, so train answers are predicted as blindly as any other product.
tau, omega and the spread line are fitted by maximum likelihood on those out-of-fold predictions (train only).

Only provided data is used: catalog text, the timestamps and answers of the train instances, and the timestamps of
the query reviews. Review text is not read.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

YEAR_MS = 31557600000  # milliseconds in a Julian year
N_FOLDS = 5
FOLD_SEED = 42
ALPHA = 2.0
# (field, longest prefix used, n-gram range) of the catalog-text features
FIELDS = (("store", None, (1, 2)), ("title", None, (1, 2)), ("features", 2000, (1, 2)), ("description", 1600, (1, 1)))
GRID = np.linspace(np.log(0.003), np.log(15.0), 96)  # log sigma, sigma in years (about one day to 15 years)
SIG2 = np.exp(2 * GRID)
LOG_2PI = np.log(2 * np.pi)


def review_dates(instances):
    """Review dates of each instance in calendar years, shaped (instances, reviews)."""
    return np.array([[r["timestamp"] for r in x["reviews"]] for x in instances], dtype=np.float64) / YEAR_MS + 1970


def catalog_features(catalog):
    parts = []
    for field, cut, ngrams in FIELDS:
        texts = [(c.get(field) or "")[:cut] for c in catalog]
        vec = TfidfVectorizer(ngram_range=ngrams, sublinear_tf=True, min_df=2, max_features=65000, dtype=np.float32)
        parts.append(vec.fit_transform(texts))
    return hstack(parts).tocsr()


def stats(dates):
    """n, mean and sum of squares around the mean of date arrays shaped (..., n)."""
    dates = np.asarray(dates, dtype=np.float64)
    mean = dates.mean(-1)
    return dates.shape[-1], mean, ((dates - mean[..., None]) ** 2).sum(-1)


def pool(n1, mean1, ss1, n2, mean2, ss2):
    """Statistics of the union of two date sets."""
    n = n1 + n2
    mean = (n1 * mean1 + n2 * mean2) / n
    return n, mean, ss1 + ss2 + n1 * n2 / n * (mean1 - mean2) ** 2


def marginal(n, mean, ss, m, l, tau, omega, chunk=20000):
    """log p(dates | m, l) for n dates with the given mean and sum of squares; m and l are the product's predicted
    centre and log spread. All array arguments broadcast against each other."""
    n, mean, ss, m, l = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (n, mean, ss, m, l)))
    shape = mean.shape
    n, mean, ss, m, l = (a.reshape(-1) for a in (n, mean, ss, m, l))
    out = np.empty(len(mean))
    tau2 = tau ** 2
    for a in range(0, len(mean), chunk):
        b = slice(a, a + chunk)
        nn, d2 = n[b, None], (mean[b, None] - m[b, None]) ** 2
        like = (-0.5 * nn * LOG_2PI - nn * GRID - ss[b, None] / (2 * SIG2) - 0.5 * np.log1p(nn * tau2 / SIG2)
                - 0.5 * d2 / (tau2 + SIG2 / nn))
        prior = -0.5 * ((GRID - l[b, None]) / omega) ** 2
        prior -= logsumexp(prior, axis=1, keepdims=True)
        out[b] = logsumexp(like + prior, axis=1)
    return out.reshape(shape)


def fit_hyper(dates, m, lhat):
    """tau, omega and the line l = a + b * lhat that maximise the likelihood of train instances whose m and lhat were
    predicted out of fold."""
    n, mean, ss = stats(dates)

    def nll(theta):
        tau, omega, a, b = np.exp(theta[0]), np.exp(theta[1]), theta[2], theta[3]
        return -marginal(n, mean, ss, m, a + b * lhat, tau, omega).mean()

    start = np.array([np.log(2.0), np.log(0.8), np.log(0.7), 1.0])
    res = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 600})
    tau, omega, a, b = np.exp(res.x[0]), np.exp(res.x[1]), res.x[2], res.x[3]
    return {"tau": float(tau), "omega": float(omega), "a": float(a), "b": float(b), "nll": float(res.fun)}


def fit(catalog, train, item_index):
    """Cross-fitted catalog-text predictions for every product, the hyper-parameters, and the known dates of the
    train answers."""
    X = catalog_features(catalog)
    n_items = len(catalog)
    item = np.array([item_index[x["item_id"]] for x in train])
    T = review_dates(train)
    y = np.c_[T.mean(1), np.log(T.std(1, ddof=1) + 0.05)]
    mean, std = y.mean(0), y.std(0)
    fold = np.random.default_rng(FOLD_SEED).permutation(n_items) % N_FOLDS
    pred = np.zeros((n_items, 2))
    for f in range(N_FOLDS):
        keep = fold[item] != f
        model = Ridge(alpha=ALPHA, solver="lsqr", tol=1e-6)
        model.fit(X[item[keep]], (y[keep] - mean) / std)
        pred[fold == f] = model.predict(X[fold == f])
    pred = pred * std + mean
    hyper = fit_hyper(T, pred[item, 0], pred[item, 1])
    known_n, known_mean, known_ss = np.zeros(n_items), np.zeros(n_items), np.zeros(n_items)
    n, m, ss = stats(T)
    known_n[item], known_mean[item], known_ss[item] = n, m, ss
    return {"centre": pred[:, 0], "log_spread": hyper["a"] + hyper["b"] * pred[:, 1], "tau": hyper["tau"],
            "omega": hyper["omega"], "hyper": hyper, "known": (known_n, known_mean, known_ss)}


def score(model, query_dates, cand_idx, known=None, hide=None):
    """Log-likelihood of each query's dates under each candidate, minus the query's best candidate.

    known: (n, mean, sum of squares) per product; a product with n > 0 is scored given its known dates (None: no
    product uses known dates). hide: boolean mask over (query, candidate) of pairs that must not use known dates.
    The per-query shift keeps the order inside a query and removes a constant (how tightly the query's own dates
    cluster) that says nothing about the candidates.
    """
    m, l, tau, omega = model["centre"], model["log_spread"], model["tau"], model["omega"]
    nq, qm, qss = stats(query_dates)
    ll = marginal(nq, qm[:, None], qss[:, None], m[cand_idx], l[cand_idx], tau, omega)
    if known is not None:
        kn, kmean, kss = known
        use = kn[cand_idx] > 0
        if hide is not None:
            use &= ~hide
        r, c = np.nonzero(use)
        it = cand_idx[r, c]
        un, um, uss = pool(nq, qm[r], qss[r], kn[it], kmean[it], kss[it])
        ll[r, c] = (marginal(un, um, uss, m[it], l[it], tau, omega)
                    - marginal(kn[it], kmean[it], kss[it], m[it], l[it], tau, omega))
    return ll - ll.max(1, keepdims=True)
