"""Model building, training and inference helpers."""
import json
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import load_dataset

LABEL_NAMES = {0: "ham", 1: "spam"}


def candidate_models():
    """Classifiers to compare. All of them expose predict_proba."""
    return {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "linear_svm_calibrated": CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3),
    }


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", classifier),
    ])


def train(data_path, output_dir="model", test_size=0.2, seed=42):
    """Compare models with cross-validation, report test metrics, save the best one."""
    texts, labels = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for name, clf in candidate_models().items():
        pipe = make_pipeline(clf)
        cv_f1 = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="f1").mean()
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        results[name] = {
            "cv_f1": round(float(cv_f1), 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_precision": round(precision_score(y_test, pred), 4),
            "test_recall": round(recall_score(y_test, pred), 4),
            "test_f1": round(f1_score(y_test, pred), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
        }

    best_name = max(results, key=lambda n: results[n]["cv_f1"])
    # Refit the winning model on ALL data for the final deployed version.
    final_model = make_pipeline(candidate_models()[best_name]).fit(texts, labels)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out / "spam_model.joblib")
    summary = {"best_model": best_name, "n_samples": len(texts), "results": results}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_model(path):
    return joblib.load(path)


def predict_message(model, text):
    prob_spam = float(model.predict_proba([text])[0][1])
    label = LABEL_NAMES[int(prob_spam >= 0.5)]
    return {"label": label, "spam_probability": round(prob_spam, 4)}
