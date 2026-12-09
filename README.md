# 20 Newsgroups · تصنيف نصوص من الصفر

<div dir="rtl">

**TF-IDF و Naive Bayes مكتوبين من الصفر على مصفوفات scipy المتفرقة، ومقارنة بـ scikit-learn على 20 فئة إخبارية.**

![20 Newsgroups · تصنيف نصوص من الصفر](results/confusion_matrix.png)

- دقة **68.0%** على 7,532 مستند اختبار، ونفس التنبؤات بالظبط اللي بيديها scikit-learn على نفس الخصائص.
- بتغلّب على Logistic Regression منظم (67.2%) في نفس الإعداد الصعب، بعد شيل الهيدرز والاقتباسات.
- أهم الكلمات لكل فئة مستخرجة من احتمالات اللوغاريتم ومحفوظة في `results/top_words.json`.

## جرّبه في 30 ثانية

```bash
git clone https://github.com/shenoudaemad/news-nlp-classifier
cd news-nlp-classifier
./run_app.sh
```

على ويندوز: `run_app.bat`. الأمر بيعمل بيئة بايثون، ويسطّب المطلوب، ويشغّل التطبيق، وتفتح الرابط اللي بيطبعه. من غير أي مفتاح ولا حساب.

## الحدود

البيانات قديمة (20 Newsgroups) والفئات متوازنة تقريباً. مفيش تعامل مع نصوص عربية ولا مع فئات نادرة.

الصور الباقية (results/confusion_matrix.png) والنتايج الكاملة في `results/`.

</div>

---

# 20 Newsgroups NLP Classifier (TF-IDF + Naive Bayes from scratch) (English)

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

## Run the app (ready to use)

Paste any text and get the predicted newsgroup topic with probabilities. First launch downloads 20 Newsgroups and trains (about a minute), then it is cached.

```bash
git clone https://github.com/shenoudaemad/news-nlp-classifier
cd news-nlp-classifier
./run_app.sh          # Windows: double-click run_app.bat
```

That creates a virtualenv, installs the requirements and starts the app. Open the printed
address (usually http://127.0.0.1:7860) in your browser. Or do it by hand:

```bash
pip install -r requirements.txt
python app.py
```

Needs Python 3.9+. The app is a [Gradio](https://gradio.app) UI in [`app.py`](app.py).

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
