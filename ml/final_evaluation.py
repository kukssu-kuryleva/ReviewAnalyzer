import json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"

ASPECTS = [
    "Atmosphere", "Cleanliness", "Food", "Menu & Variety", "Other",
    "Portion Size", "Price & Value", "Service", "Waiting Time"
]


def load_split(name):
    return pd.read_csv(DATA_DIR / f"aggregated_{name}.csv").fillna("")


def load_overall(filename):
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        d = json.load(f)
    rows = []
    for r in d:
        text = (r.get("text") or "").strip()
        overall = r.get("overall_impression")
        if not text or not overall:
            continue
        rows.append({"text": text, "overall": overall})
    return pd.DataFrame(rows)


def main():
    train_df = load_split("train")
    test_df = load_split("test")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    results = []

    # 1. Аспекты
    for aspect in ASPECTS:
        mask_train = train_df[aspect] != ""
        mask_test = test_df[aspect] != ""

        X_tr = X_train[mask_train.values]
        y_tr = train_df.loc[mask_train, aspect].values
        X_te = X_test[mask_test.values]
        y_te = test_df.loc[mask_test, aspect].values

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)

        results.append({
            "aspect": aspect,
            "n_train": int(mask_train.sum()),
            "n_test": int(mask_test.sum()),
            "accuracy": accuracy_score(y_te, y_pred),
            "macro_f1": f1_score(y_te, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_te, y_pred, average="weighted", zero_division=0),
        })

    # 2. Overall impression (не входит в MEAN)
    train_ov = load_overall("train_marked.json")
    test_ov = load_overall("test_marked.json")

    vec_ov = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_tr_ov = vec_ov.fit_transform(train_ov["text"])
    X_te_ov = vec_ov.transform(test_ov["text"])

    clf_ov = LogisticRegression(max_iter=1000)
    clf_ov.fit(X_tr_ov, train_ov["overall"])
    y_pred_ov = clf_ov.predict(X_te_ov)

    results.append({
        "aspect": "Overall",
        "n_train": len(train_ov),
        "n_test": len(test_ov),
        "accuracy": accuracy_score(test_ov["overall"], y_pred_ov),
        "macro_f1": f1_score(test_ov["overall"], y_pred_ov, average="macro", zero_division=0),
        "weighted_f1": f1_score(test_ov["overall"], y_pred_ov, average="weighted", zero_division=0),
    })

    res_df = pd.DataFrame(results)

    # 3. MEAN только по аспектам (без Overall)
    aspects_df = res_df[res_df["aspect"] != "Overall"]
    mean_row = {
        "aspect": "MEAN",
        "n_train": "",
        "n_test": "",
        "accuracy": aspects_df["accuracy"].mean(),
        "macro_f1": aspects_df["macro_f1"].mean(),
        "weighted_f1": aspects_df["weighted_f1"].mean(),
    }
    res_df = pd.concat([res_df, pd.DataFrame([mean_row])], ignore_index=True)

    print(res_df.to_string(index=False))

    DOCS_DIR.mkdir(exist_ok=True)
    out_path = DOCS_DIR / "results_final_test.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    main()