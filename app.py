"""Gradio app: classify text into the 20 Newsgroups topics (scratch TF-IDF + Naive Bayes)."""
import os
import pickle

import numpy as np
import gradio as gr
from sklearn.datasets import fetch_20newsgroups

from src.nb import MultinomialNB
from src.tfidf import TfidfVectorizer

CACHE = "results/app_model.pkl"
if os.path.exists(CACHE):
    vec, nb, names, acc = pickle.load(open(CACHE, "rb"))
else:
    print("First launch: downloading 20 Newsgroups and training (about a minute) ...")
    rm = ("headers", "footers", "quotes")
    tr, te = fetch_20newsgroups(subset="train", remove=rm), fetch_20newsgroups(subset="test", remove=rm)
    vec = TfidfVectorizer(max_features=30000)
    nb = MultinomialNB(alpha=0.5).fit(vec.fit_transform(tr.data), tr.target)
    names = list(tr.target_names)
    acc = float((nb.predict(vec.transform(te.data)) == te.target).mean())
    pickle.dump((vec, nb, names, acc), open(CACHE, "wb"))


def classify(text):
    if not text or not text.strip():
        return {}
    s = np.asarray(vec.transform([text]) @ nb.feature_log_prob_.T).ravel() + nb.class_log_prior_
    p = np.exp(s - s.max()); p /= p.sum()
    return {names[int(c)]: float(p[i]) for i, c in enumerate(nb.classes_)}


EX = ["The new graphics card renders 4K games at 120 fps with the latest drivers.",
      "The pitcher threw a no-hitter and the team clinched the playoff spot.",
      "The Senate passed the gun control bill after a long debate.",
      "NASA announced the next shuttle launch will carry a new orbital telescope.",
      "Does anyone know a good treatment for chronic back pain?"]
with gr.Blocks(title="20 Newsgroups classifier") as demo:
    gr.Markdown(f"# News topic classifier (TF-IDF + Naive Bayes, from scratch)\nPaste any text. Test accuracy on 20 Newsgroups: **{acc:.1%}**.")
    t = gr.Textbox(lines=6, label="Text"); btn = gr.Button("Classify", variant="primary")
    out = gr.Label(num_top_classes=5)
    gr.Examples(EX, inputs=t)
    btn.click(classify, t, out)

if __name__ == "__main__":
    demo.launch()
