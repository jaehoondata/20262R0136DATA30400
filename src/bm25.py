from collections import Counter

import numpy as np
import scipy.sparse as sp


def _count_matrix(token_lists, vocab, grow):
    """CSR term-count matrix; adds unseen terms to vocab only when grow is True."""
    indptr, indices, data = [0], [], []
    for tokens in token_lists:
        counts = Counter()
        for t in tokens:
            j = vocab.get(t)
            if j is None and grow:
                j = vocab[t] = len(vocab)
            if j is not None:
                counts[j] += 1
        indices.extend(counts.keys())
        data.extend(counts.values())
        indptr.append(len(indices))
    return indptr, indices, data


class FieldBM25:
    """One BM25 index per catalog field, sharing a vocabulary so one query vector scores every field."""

    def __init__(self, field_tokens, k1=1.2, b=0.75):
        self.fields = list(field_tokens)
        self.vocab = {}
        raw = {f: _count_matrix(field_tokens[f], self.vocab, grow=True) for f in self.fields}
        n_docs = len(next(iter(field_tokens.values())))
        self.tf = {f: sp.csr_matrix((np.asarray(d, np.float32), ind, ptr), shape=(n_docs, len(self.vocab)))
                   for f, (ptr, ind, d) in raw.items()}
        self.set_params(k1, b)

    def set_params(self, k1, b):
        """Precompute the BM25 document weight matrix (docs x vocab) of every field."""
        k1 = k1 if isinstance(k1, dict) else {f: k1 for f in self.fields}
        b = b if isinstance(b, dict) else {f: b for f in self.fields}
        self.weights = {}
        for f, tf in self.tf.items():
            n_docs = tf.shape[0]
            df = np.bincount(tf.indices, minlength=tf.shape[1])
            idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
            dl = np.asarray(tf.sum(axis=1)).ravel()
            norm = k1[f] * (1 - b[f] + b[f] * dl / max(dl.mean(), 1e-9))
            w = tf.copy()
            rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
            w.data = (idf[w.indices] * tf.data * (k1[f] + 1) / (tf.data + norm[rows])).astype(np.float32)
            self.weights[f] = w.T.tocsr()

    def query_matrix(self, token_lists, tf_mode="raw", term_weights=None):
        ptr, ind, data = _count_matrix(token_lists, self.vocab, grow=False)
        q = sp.csr_matrix((np.asarray(data, np.float32), ind, ptr), shape=(len(token_lists), len(self.vocab)))
        if tf_mode == "log":
            q.data = np.log1p(q.data)
        elif tf_mode == "binary":
            q.data[:] = 1.0
        if term_weights is not None:
            q.data *= term_weights[q.indices]
        return q

    def review_idf(self, token_lists, alpha):
        """Query-side weight idf_reviews(t)**alpha, damping words that every review uses (e.g. 'great')."""
        ptr, ind, _ = _count_matrix(token_lists, self.vocab, grow=False)
        df = np.bincount(np.asarray(ind, dtype=np.int64), minlength=len(self.vocab))
        n = len(token_lists)
        return (np.log1p((n - df + 0.5) / (df + 0.5)) ** alpha).astype(np.float32)

    def field_scores(self, q):
        """Dense (queries x docs) score matrix for every field."""
        return {f: (q @ w).toarray() for f, w in self.weights.items()}

    def scores(self, q, field_weights):
        total = None
        for f, wt in field_weights.items():
            if wt == 0:
                continue
            s = (q @ self.weights[f]).toarray()
            total = s * wt if total is None else total + s * wt
        return total


def top_k(scores, k):
    """Indices of the k highest scores per row, best first."""
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


class BM25Retriever:
    """Field-weighted BM25 over the catalog for instances of five reviews.

    agg="concat" treats the five reviews as one query; agg="norm_sum" scores each review
    separately, divides by its best score, and sums the five vectors.
    """

    def __init__(self, catalog, tokenizer, k1, b, field_weights, tf_mode="raw", agg="concat"):
        self.tok = tokenizer
        self.field_weights = field_weights
        self.tf_mode = tf_mode
        self.agg = agg
        self.term_weights = None
        self.index = FieldBM25({f: [tokenizer(c[f]) for c in catalog] for f in field_weights}, k1, b)

    def _concat_tokens(self, instance):
        return [t for r in instance["reviews"] for t in self.tok(r["text"])]

    def fit_review_idf(self, instances, alpha):
        """Weight query terms by their IDF over the given review instances (alpha=0 disables it)."""
        self.term_weights = self.index.review_idf([self._concat_tokens(x) for x in instances], alpha) if alpha else None

    def _scores(self, instances):
        if self.agg == "concat":
            tokens = [self._concat_tokens(x) for x in instances]
            return self.index.scores(self.index.query_matrix(tokens, self.tf_mode, self.term_weights),
                                     self.field_weights)
        tokens = [self.tok(r["text"]) for x in instances for r in x["reviews"]]
        s = self.index.scores(self.index.query_matrix(tokens, self.tf_mode, self.term_weights), self.field_weights)
        s = s / np.maximum(s.max(axis=1, keepdims=True), 1e-9)
        return s.reshape(len(instances), len(instances[0]["reviews"]), -1).sum(axis=1)

    def search(self, instances, k=200, chunk=200):
        """Top-k catalog indices and their scores for each instance."""
        idx, val = [], []
        for start in range(0, len(instances), chunk):
            s = self._scores(instances[start:start + chunk])
            top = top_k(s, k)
            idx.append(top.astype(np.int32))
            val.append(np.take_along_axis(s, top, axis=1).astype(np.float32))
        return np.concatenate(idx), np.concatenate(val)
