import json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"

EXCLUDED_ASPECTS = {"Safety & Security"}


def load_spans(filename):
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        reviews = json.load(f)
    rows = []
    for r in reviews:
        for a in r.get("aspects", []):
            label = a.get("label")
            span = (a.get("text_span") or "").strip()
            sent = a.get("sentiment")
            if not label or not span or not sent:
                continue
            if label in EXCLUDED_ASPECTS:
                continue
            rows.append({"span": span, "label": label, "sentiment": sent})
    return pd.DataFrame(rows)


def main():
    train_df = load_spans("train_marked.json")
    val_df = load_spans("validation_marked.json")

    print(f"Спанов в train: {len(train_df)}, в val: {len(val_df)}")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train = vectorizer.fit_transform(train_df["span"])
    X_val = vectorizer.transform(val_df["span"])

    results = []

    # 1. Общая оценка по всем спанам (одна модель на все аспекты)
    clf_all = LogisticRegression(max_iter=1000)
    clf_all.fit(X_train, train_df["sentiment"])
    y_pred_all = clf_all.predict(X_val)

    results.append({
        "group": "ALL",
        "n_train": len(train_df),
        "n_val": len(val_df),
        "accuracy": accuracy_score(val_df["sentiment"], y_pred_all),
        "macro_f1": f1_score(val_df["sentiment"], y_pred_all, average="macro", zero_division=0),
        "weighted_f1": f1_score(val_df["sentiment"], y_pred_all, average="weighted", zero_division=0),
    })

    # 2. Оценка по аспектам (отдельная модель на спаны каждого аспекта)
    for aspect in sorted(train_df["label"].unique()):
        tr_mask = train_df["label"] == aspect
        va_mask = val_df["label"] == aspect

        if va_mask.sum() == 0:
            continue

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train[tr_mask.values], train_df.loc[tr_mask, "sentiment"])
        y_pred = clf.predict(X_val[va_mask.values])

        results.append({
            "group": aspect,
            "n_train": int(tr_mask.sum()),
            "n_val": int(va_mask.sum()),
            "accuracy": accuracy_score(val_df.loc[va_mask, "sentiment"], y_pred),
            "macro_f1": f1_score(val_df.loc[va_mask, "sentiment"], y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(val_df.loc[va_mask, "sentiment"], y_pred, average="weighted", zero_division=0),
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    DOCS_DIR.mkdir(exist_ok=True)
    out_path = DOCS_DIR / "results_exp2_baseline_spans.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    main()