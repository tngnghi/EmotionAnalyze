#AI was used to help me draft plan and also helped me with organization. I also used it to help troubleshoot errors and explain implementation choices.
#It also helped me heavily with navagating google collab since im still a little unfamiliar with it.
#it also Helped me understand and implement the reduced feature pipeline. specifically helping me understand tf-idf to truncated svd to StandardScaler to logistic regression.


import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, multilabel_confusion_matrix
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

DATASET = "google-research-datasets/go_emotions"
LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
]
C_VALUES = [0.1, 1, 10]
THRESHOLDS = [0.5, 0.2, 0.3, 0.4, 0.6]


def prepare_split(split):
    
    texts = [" ".join(text.lower().split()) for text in split["text"]]
    labels = list(split["labels"])
    if any(not text for text in texts) or any(not row for row in labels):
        raise ValueError("Empty text or labels found. Agree on exclusions with the team first.")
    if any(label < 0 or label >= 28 for row in labels for label in row):
        raise ValueError("Unexpected label index.")
    encoder = MultiLabelBinarizer(classes=range(28))
    y = encoder.fit_transform(labels).astype(np.int8)
    return texts, y


def summarize(y, prediction):
    return {
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, prediction, average="micro", zero_division=0)),
    }


def choose_threshold(y, probabilities):
    scores = [summarize(y, probabilities >= t)["macro_f1"] for t in THRESHOLDS]
    return THRESHOLDS[int(np.argmax(scores))]


def inspect_data(data):
    audit = {"dataset": DATASET, "configuration": "simplified", "splits": {}, "overlap": {}}
    text_sets, id_sets = {}, {}
    for name in ["train", "validation", "test"]:
        split = data[name]
        texts = [" ".join(t.lower().split()) for t in split["text"]]
        ids = list(split["id"])
        text_sets[name], id_sets[name] = set(texts), set(ids)
        audit["splits"][name] = {
            "rows": len(split), "duplicate_ids": len(ids) - len(set(ids)),
            "duplicate_cleaned_texts": len(texts) - len(set(texts)),
            "empty_texts": sum(not t for t in texts),
            "fingerprint": getattr(split, "_fingerprint", None),
        }
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        audit["overlap"][f"{a}_{b}"] = {
            "ids": len(id_sets[a] & id_sets[b]),
            "cleaned_texts": len(text_sets[a] & text_sets[b]),
        }
    audit["exclusions"] = "None: predefined splits retained; overlaps reported for team review."
    return audit


def fit_models(train_texts, y_train, val_texts, y_val, output):
    output.mkdir(parents=True, exist_ok=True)
    records, best = [], {}
    label = int(y_train.sum(axis=0).argmax())
    baseline = np.zeros_like(y_val)
    baseline[:, label] = 1
    records.append({"model": "constant", "features": "none", "C": "", "threshold": "",
                    "fit_seconds": 0.0, "predict_seconds": 0.0, **summarize(y_val, baseline)})
    bundle = {"label_names": LABEL_NAMES, "constant_label": label}

    def try_model(kind, feature_name, c, x_train, x_val, preprocessing):
        if kind == "svm":
            base = LinearSVC(C=c, max_iter=10000, random_state=0)
        else:
            base = LogisticRegression(C=c, solver="liblinear", max_iter=2000, random_state=0)
        classifier = OneVsRestClassifier(base, n_jobs=1)
        start = perf_counter()
        classifier.fit(x_train, y_train)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        scores = (classifier.decision_function(x_val) if kind == "svm"
                  else classifier.predict_proba(x_val))
        predict_seconds = perf_counter() - start
        threshold = 0.0 if kind == "svm" else choose_threshold(y_val, scores)
        thresholds = [0.0] if kind == "svm" else sorted(set([0.5, threshold]))
        for t in thresholds:
            prediction = scores > t if kind == "svm" else scores >= t
            records.append({"model": kind, "features": feature_name, "C": c,
                            "threshold": t, "fit_seconds": fit_seconds,
                            "predict_seconds": predict_seconds, **summarize(y_val, prediction)})
        prediction = scores > threshold if kind == "svm" else scores >= threshold
        quality = summarize(y_val, prediction)["macro_f1"]
        print(f"{kind}, {feature_name}, C={c}, threshold={threshold}: macro-F1={quality:.4f}", flush=True)
        if quality > best.get(kind, -1):
            best[kind] = quality
            bundle[kind] = {
                "pipeline": Pipeline(preprocessing + [("classifier", classifier)]),
                "threshold": threshold, "C": c, "features": feature_name,
            }

    for ngram in [(1, 1), (1, 2)]:
        name = "unigrams" if ngram == (1, 1) else "unigrams_bigrams"
        vectorizer = TfidfVectorizer(max_features=20000, ngram_range=ngram, stop_words=None)
        start = perf_counter()
        x_train = vectorizer.fit_transform(train_texts)
        x_val = vectorizer.transform(val_texts)
        print(f"{name}: {x_train.shape[1]} features, preprocessing {perf_counter()-start:.2f}s", flush=True)
        for c in C_VALUES:
            for kind in ["logistic", "svm"]:
                try_model(kind, name, c, x_train, x_val, [("tfidf", vectorizer)])

    
    vectorizer = bundle["logistic"]["pipeline"].named_steps["tfidf"]
    x_train, x_val = vectorizer.transform(train_texts), vectorizer.transform(val_texts)
    svd = TruncatedSVD(n_components=100, random_state=0)
    scaler = StandardScaler()
    reduced_train = scaler.fit_transform(svd.fit_transform(x_train))
    reduced_val = scaler.transform(svd.transform(x_val))
    if reduced_train.shape[1] != 100:
        raise ValueError("Not enough examples/features to produce the proposal's 100 SVD inputs.")
    preprocessing = [("tfidf", vectorizer), ("svd", svd), ("scaler", scaler)]
    bundle["neural_preprocessor"] = Pipeline(preprocessing)
    for c in C_VALUES:
        try_model("logistic_reduced", "SVD100_standardized", c, reduced_train, reduced_val, preprocessing)

    with (output / "validation_comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    joblib.dump(bundle, output / "linear_models.joblib")
    return bundle


def evaluate_models(bundle, texts, y, output, split_name):
    details = {}
    for kind in ["constant", "logistic", "svm", "logistic_reduced"]:
        start = perf_counter()
        if kind == "constant":
            scores = np.zeros(y.shape, dtype=float)
            scores[:, bundle["constant_label"]] = 1
            prediction = scores.astype(np.int8)
        else:
            chosen = bundle[kind]
            pipeline = chosen["pipeline"]
            scores = pipeline.decision_function(texts) if kind == "svm" else pipeline.predict_proba(texts)
            prediction = ((scores > 0) if kind == "svm" else
                          (scores >= chosen["threshold"])).astype(np.int8)
        duration = perf_counter() - start
        
        details[kind] = {**summarize(y, prediction), "predict_seconds_including_features": duration,
                         "per_emotion": classification_report(y, prediction, target_names=LABEL_NAMES,
                                                               output_dict=True, zero_division=0),
                         "confusion_matrices": multilabel_confusion_matrix(y, prediction).tolist()}
        np.savez_compressed(output / f"{split_name}_{kind}.npz", scores=scores,
                            predictions=prediction, targets=y)
        print(f"{split_name} {kind}: {summarize(y, prediction)}", flush=True)
    (output / f"{split_name}_metrics.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Evaluate frozen saved settings on test, without tuning")
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install dependencies: python -m pip install datasets scikit-learn numpy joblib")
    data = load_dataset(DATASET, "simplified")
    if data["train"].features["labels"].feature.names != LABEL_NAMES:
        raise ValueError("Dataset label order differs from the expected simplified GoEmotions order.")
    output = Path(__file__).resolve().parent / "linear_outputs"
    output.mkdir(exist_ok=True)
    if args.test:
        bundle = joblib.load(output / "linear_models.joblib")
        texts, y = prepare_split(data["test"])
        evaluate_models(bundle, texts, y, output, "test")
        return
    (output / "data_audit.json").write_text(json.dumps(inspect_data(data), indent=2), encoding="utf-8")
    (output / "label_names.json").write_text(json.dumps(LABEL_NAMES, indent=2), encoding="utf-8")
    train_texts, y_train = prepare_split(data["train"])
    val_texts, y_val = prepare_split(data["validation"])
    bundle = fit_models(train_texts, y_train, val_texts, y_val, output)
    evaluate_models(bundle, val_texts, y_val, output, "validation")
    print("Saved results in", output)
    print("Test labels were not used for model selection. Confirm shared preprocessing with your team.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
