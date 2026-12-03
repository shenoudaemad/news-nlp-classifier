"""TF-IDF vectorizer written from scratch (scipy sparse backend)."""
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp

from src.stopwords import STOPWORDS

TOKEN = re.compile(r"[a-zA-Z]{2,}")


class TfidfVectorizer:
    def __init__(self, max_features=30000, min_df=3, sublinear=True, stop_words=True):
        self.max_features, self.min_df, self.sublinear = max_features, min_df, sublinear
        self.stop_words = STOPWORDS if stop_words else set()

    def fit(self, docs):
        df = Counter()
        tf_all = Counter()
        for d in docs:
            toks = [t for t in TOKEN.findall(d.lower()) if t not in self.stop_words]
            tf_all.update(toks)
            df.update(set(toks))
        candidates = [(t, c) for t, c in tf_all.items() if df[t] >= self.min_df]
        candidates.sort(key=lambda x: -x[1])
        self.vocab_ = {t: i for i, (t, _) in enumerate(candidates[:self.max_features])}
        self.idf_ = np.zeros(len(self.vocab_))
        n = len(docs)
        for t, i in self.vocab_.items():
            self.idf_[i] = np.log((1 + n) / (1 + df[t])) + 1
        return self

    def transform(self, docs):
        rows, cols, vals = [], [], []
        for r, d in enumerate(docs):
            counts = Counter(t for t in TOKEN.findall(d.lower())
                           if t in self.vocab_ and t not in self.stop_words)
            if not counts:
                continue
            for t, c in counts.items():
                rows.append(r)
                cols.append(self.vocab_[t])
                vals.append(1 + np.log(c) if self.sublinear else c)
        X = sp.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab_)))
        X = X.multiply(sp.csr_matrix(self.idf_))
        norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1
        return X.multiply(1 / norms[:, None]).tocsr()

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)
