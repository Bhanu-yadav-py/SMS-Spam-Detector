"""SMS Spam Detection with classical ML.

Runs the experiments (TF-IDF settings x classifiers), analyses spam patterns and
errors, then exports the deployed models + results to frontend/model.js so the
web page can classify messages in the browser.

Usage:  python src/train.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "SMSSpamCollection"
OUT_JS = ROOT / "frontend" / "model.js"
OUT_JSON = ROOT / "results" / "results.json"
SEED = 42

# ---------------------------------------------------------------- cleaning
# The browser (frontend/app.js) repeats these exact steps, so keep them in sync.
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(com|net|org|co\.uk|biz)\b\S*)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
CURR_RE = re.compile(r"[£$€]|\bgbp\b|\bpounds?\b|\busd\b")
PHONE_RE = re.compile(r"\b\d[\d ]{8,}\d\b")   # 10+ digit runs (phone numbers)
NUM_RE = re.compile(r"\d+")
TOKEN_RE = re.compile(r"[a-z]{2,}")


def clean(text: str) -> str:
    t = text.lower()
    t = EMAIL_RE.sub(" emailtoken ", t)
    t = URL_RE.sub(" urltoken ", t)
    t = CURR_RE.sub(" currtoken ", t)
    t = PHONE_RE.sub(" phonetoken ", t)
    t = NUM_RE.sub(" numtoken ", t)
    return t


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


# ---------------------------------------------------- engineered features
ENG_NAMES = ["length", "digits", "upper_ratio", "has_url", "has_currency", "exclaims"]


def engineered(raw: str) -> list[float]:
    letters = [c for c in raw if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    low = raw.lower()
    return [
        float(len(raw)),
        float(sum(c.isdigit() for c in raw)),
        upper / len(letters) if letters else 0.0,
        float(bool(URL_RE.search(low) or EMAIL_RE.search(low))),
        float(bool(CURR_RE.search(low))),
        float(raw.count("!")),
    ]


class EngFeatures:
    """Engineered features scaled to [0, 1] by the training max (MaxAbs)."""

    def fit(self, raw):
        m = np.array([engineered(r) for r in raw])
        self.scale_ = np.where(m.max(0) > 0, m.max(0), 1.0)
        return self

    def transform(self, raw):
        m = np.array([engineered(r) for r in raw]) / self.scale_
        return csr_matrix(np.clip(m, 0, 1))


class TextFeatures(BaseEstimator, TransformerMixin):
    """TF-IDF on cleaned text, optionally joined with engineered features."""

    def __init__(self, use_eng=False, **tfidf):
        self.use_eng = use_eng
        self.tfidf = tfidf

    def get_params(self, deep=True):
        return {"use_eng": self.use_eng, **self.tfidf}

    def set_params(self, **p):
        self.use_eng = p.pop("use_eng", self.use_eng)
        self.tfidf.update(p)
        return self

    def fit(self, raw, y=None):
        self.vec_ = TfidfVectorizer(preprocessor=clean, **self.tfidf)
        self.vec_.fit(raw)
        if self.use_eng:
            self.eng_ = EngFeatures().fit(raw)
        return self

    def transform(self, raw):
        x = self.vec_.transform(raw)
        return hstack([x, self.eng_.transform(raw)]).tocsr() if self.use_eng else x

    def fit_transform(self, raw, y=None):
        return self.fit(raw).transform(raw)


WORD = dict(tokenizer=tokenize, token_pattern=None, lowercase=False)
SETTINGS = {
    "Unigram, raw TF":            dict(WORD, ngram_range=(1, 1)),
    "Unigram, sublinear TF":      dict(WORD, ngram_range=(1, 1), sublinear_tf=True),
    "Uni+bigram, sublinear":      dict(WORD, ngram_range=(1, 2), sublinear_tf=True, min_df=2),
    "Uni+bigram + engineered":    dict(WORD, ngram_range=(1, 2), sublinear_tf=True, min_df=2, use_eng=True),
    "Char 2-5 grams (char_wb)":   dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
}
DEPLOY_SETTING = "Uni+bigram + engineered"


def classifiers():
    return {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(C=20, max_iter=5000),
        "Linear SVM": LinearSVC(C=1.0),
    }


def scores(model, x):
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x)


def metrics(y, pred, score):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, score),
    }


def main():
    df = pd.read_csv(DATA, sep="\t", header=None, names=["label", "text"],
                     quoting=3, encoding="utf-8")
    n_raw = len(df)
    df = df.drop_duplicates("text").reset_index(drop=True)
    df["y"] = (df.label == "spam").astype(int)
    print(f"{len(df)} unique messages, {df.y.sum()} spam ({df.y.mean():.1%})")

    X_tr, X_te, y_tr, y_te = train_test_split(df.text.values, df.y.values, test_size=0.2,
                                              stratify=df.y.values, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ------------------------------------------------ experiment grid
    grid = []
    for sname, params in SETTINGS.items():
        params = dict(params)
        use_eng = params.pop("use_eng", False)
        for cname, clf in classifiers().items():
            feats = TextFeatures(use_eng=use_eng, **params)
            pipe = make_pipeline(feats, clf)
            cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1")
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            m = metrics(y_te, pred, scores(pipe, X_te))
            m.update(setting=sname, classifier=cname, cv_f1=cv_f1.mean(), cv_f1_sd=cv_f1.std(),
                     n_features=pipe[0].transform(X_tr[:1]).shape[1])
            grid.append(m)
            print(f"{sname:28s} {cname:20s} F1={m['f1']:.3f} AUC={m['roc_auc']:.3f} cvF1={m['cv_f1']:.3f}")

    # ------------------------------------------------ deployed models
    params = dict(SETTINGS[DEPLOY_SETTING]); params.pop("use_eng")
    feats = TextFeatures(use_eng=True, **params).fit(X_tr)
    Xtr, Xte = feats.transform(X_tr), feats.transform(X_te)
    vocab = feats.vec_.get_feature_names_out()
    n_words = len(vocab)
    models, deployed, errors = classifiers(), {}, {}
    for cname, clf in models.items():
        clf.fit(Xtr, y_tr)
        s = scores(clf, Xte)
        pred = clf.predict(Xte)
        fpr, tpr, _ = roc_curve(y_te, s)
        cm = confusion_matrix(y_te, pred)
        if cname == "Naive Bayes":
            params_out = {"type": "nb",
                          "prior": clf.class_log_prior_.round(5).tolist(),
                          "logp": [clf.feature_log_prob_[0].round(4).tolist(),
                                   clf.feature_log_prob_[1].round(4).tolist()]}
        else:
            params_out = {"type": "lr" if cname == "Logistic Regression" else "svm",
                          "w": clf.coef_[0].round(4).tolist(),
                          "b": round(float(clf.intercept_[0]), 5)}
        deployed[cname] = {**params_out, **metrics(y_te, pred, s),
                           "confusion": cm.tolist(),
                           "roc": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}}
        fp = np.where((pred == 1) & (y_te == 0))[0]
        fn = np.where((pred == 0) & (y_te == 1))[0]
        errors[cname] = {
            "false_positives": [{"text": X_te[i], "score": round(float(s[i]), 3)} for i in fp],
            "false_negatives": [{"text": X_te[i], "score": round(float(s[i]), 3)} for i in fn],
        }

    # ------------------------------------------------ spam patterns
    lr = models["Logistic Regression"]
    w = lr.coef_[0][:n_words]
    order = np.argsort(w)
    top_spam = [{"term": vocab[i], "weight": round(float(w[i]), 3)} for i in order[::-1][:20]]
    top_ham = [{"term": vocab[i], "weight": round(float(w[i]), 3)} for i in order[:20]]
    eng_w = {n: round(float(v), 3) for n, v in zip(ENG_NAMES, lr.coef_[0][n_words:])}

    eng = pd.DataFrame([engineered(t) for t in df.text], columns=ENG_NAMES)
    eng["label"] = df.label
    profile = eng.groupby("label").mean().round(3).to_dict(orient="index")

    cleaned = df.text.map(clean)
    placeholders = {}
    for tok in ["urltoken", "phonetoken", "currtoken", "numtoken", "emailtoken"]:
        has = cleaned.str.contains(tok)
        placeholders[tok] = {"spam": round(has[df.y == 1].mean(), 3), "ham": round(has[df.y == 0].mean(), 3)}

    results = {
        "dataset": {"messages": int(len(df)), "spam": int(df.y.sum()), "ham": int((df.y == 0).sum()),
                    "duplicates_removed": n_raw - int(len(df)), "test_size": int(len(y_te)),
                    "test_spam": int(y_te.sum())},
        "grid": grid,
        "deploy_setting": DEPLOY_SETTING,
        "top_spam_terms": top_spam,
        "top_ham_terms": top_ham,
        "engineered_weights": eng_w,
        "profile": profile,
        "placeholders": placeholders,
        "errors": errors,
        "metrics": {k: {m: v[m] for m in ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion"]}
                    for k, v in deployed.items()},
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    model = {
        "vocab": vocab.tolist(),
        "idf": feats.vec_.idf_.round(5).tolist(),
        "eng_names": ENG_NAMES,
        "eng_scale": feats.eng_.scale_.tolist(),
        "models": deployed,
    }
    OUT_JS.parent.mkdir(exist_ok=True)
    OUT_JS.write_text("window.SMS_MODEL = " + json.dumps(model, separators=(",", ":")) + ";\n"
                      "window.SMS_RESULTS = " + json.dumps(results, separators=(",", ":")) + ";\n",
                      encoding="utf-8")
    print(f"Wrote {OUT_JS} ({OUT_JS.stat().st_size / 1e6:.2f} MB) and {OUT_JSON}")

    # self-test examples for the browser parity check
    samples = ["WINNER!! You have won a £1000 prize. Call 09061701461 now to claim",
               "Hey, are we still meeting for lunch tomorrow?"]
    xs = feats.transform(samples)
    for cname, clf in models.items():
        print("parity", cname, [round(float(v), 4) for v in scores(clf, xs)])


if __name__ == "__main__":
    main()
