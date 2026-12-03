# 20 Newsgroups NLP Classifier (TF-IDF + Naive Bayes from scratch)

Text classification with the whole pipeline hand-written: a TF-IDF vectorizer
(regex tokenizer, document-frequency filtering, sublinear TF, IDF, L2
normalization on scipy sparse matrices) and multinomial Naive Bayes in sparse
log-space. Evaluated on 20 Newsgroups with headers/footers/quotes removed —
the hard, no-metadata setting.

## Results (11,314 train / 7,532 test, 20 classes)

| Model | Test accuracy |
|---|---|
| **Scratch TF-IDF + scratch NB** | **68.0%** |
| sklearn MultinomialNB on the same scratch features | 68.0% (exact match — validates the implementation) |
| sklearn TF-IDF + LogisticRegression | 67.2% |

The scratch NB reproduces sklearn's predictions exactly on identical features,
and edges out a regularized logistic regression reference (67.2%).

![confusion matrix](results/confusion_matrix.png)

Most discriminative words per class (from the NB log-probabilities) are in
[results/top_words.json](results/top_words.json) — e.g. `sci.space` ->
space, nasa, orbit, launch, moon; `rec.sport.hockey` -> game, team, hockey,
nhl, season.

## Usage

```bash
pip install -r requirements.txt
python demo.py   # downloads 20 Newsgroups via scikit-learn, runs all benchmarks
```

## Layout

- `src/tfidf.py` — TfidfVectorizer from scratch (sparse)
- `src/nb.py` — MultinomialNB from scratch (sparse log-space)
- `demo.py` — benchmark vs sklearn, confusion matrix, top words

## License

MIT — see [LICENSE](LICENSE).
