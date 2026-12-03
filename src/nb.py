"""Multinomial Naive Bayes written from scratch (sparse log-space)."""
import numpy as np
import scipy.sparse as sp


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        counts = []
        self.class_log_prior_ = np.zeros(n_classes)
        for ci, c in enumerate(self.classes_):
            Xc = X[y == c]
            counts.append(np.asarray(Xc.sum(axis=0)).ravel())
            self.class_log_prior_[ci] = np.log(Xc.shape[0] / X.shape[0])
        counts = np.array(counts)
        smoothed = counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict(self, X):
        scores = X @ self.feature_log_prob_.T + self.class_log_prior_
        return self.classes_[np.asarray(scores).argmax(axis=1)]
