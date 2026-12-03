"""20 newsgroups: scratch TF-IDF + scratch NB vs sklearn, confusion matrix, top words."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer as SKTfidf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import MultinomialNB as SKNB

from src.nb import MultinomialNB
from src.tfidf import TfidfVectorizer

os.makedirs("results", exist_ok=True)
train = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
test = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
print(f"train {len(train.data)}, test {len(test.data)}, {len(train.target_names)} classes")

vec = TfidfVectorizer(max_features=30000)
Xtr = vec.fit_transform(train.data)
Xte = vec.transform(test.data)
nb = MultinomialNB(alpha=0.5).fit(Xtr, train.target)
pred_scratch = nb.predict(Xte)
acc_scratch = float((pred_scratch == test.target).mean())
print(f"scratch TF-IDF + scratch NB: {acc_scratch:.4f}")

# sklearn NB on the same features
sk_nb = SKNB(alpha=0.5).fit(Xtr, train.target)
acc_sknb = float(sk_nb.score(Xte, test.target))
# sklearn TF-IDF + logistic regression (strong reference)
sk_vec = SKTfidf(max_features=30000)
Xtr2, Xte2 = sk_vec.fit_transform(train.data), sk_vec.transform(test.data)
lr = LogisticRegression(max_iter=500, n_jobs=-1).fit(Xtr2, train.target)
acc_lr = float(lr.score(Xte2, test.target))
print(f"sklearn NB (same features): {acc_sknb:.4f}; sklearn TF-IDF + logreg: {acc_lr:.4f}")

cm = confusion_matrix(test.target, pred_scratch)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(20)); ax.set_yticks(range(20))
ax.set_xticklabels(train.target_names, rotation=90, fontsize=6)
ax.set_yticklabels(train.target_names, fontsize=6)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title(f"Scratch TF-IDF + NB confusion matrix (acc={acc_scratch:.3f})")
fig.colorbar(im); fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=110)

# top words per class from the NB log-probabilities
inv_vocab = {i: t for t, i in vec.vocab_.items()}
top = {}
for ci, c in enumerate(nb.classes_):
    idx = nb.feature_log_prob_[ci].argsort()[::-1][:12]
    top[train.target_names[c]] = [inv_vocab[i] for i in idx]
with open("results/top_words.json", "w") as f:
    json.dump(top, f, indent=2)

with open("results/metrics.json", "w") as f:
    json.dump({"scratch_tfidf_scratch_nb": round(acc_scratch, 4),
               "sklearn_nb_same_features": round(acc_sknb, 4),
               "sklearn_tfidf_logreg": round(acc_lr, 4),
               "n_train": len(train.data), "n_test": len(test.data),
               "vocab": len(vec.vocab_)}, f, indent=2)
print("done")
