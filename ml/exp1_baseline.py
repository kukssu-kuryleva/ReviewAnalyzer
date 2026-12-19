from pathlib import Path
import pandas as pd
import numpy as np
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


def main():
    train_df = load_split("train")
    val_df = load_split("val")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])

    results = []
    for aspect in ASPECTS:
        mask_train = train_df[aspect] != ""
        mask_val = val_df[aspect] != ""

        X_tr = X_train[mask_train.values]
        y_tr = train_df.loc[mask_train, aspect].values
        X_va = X_val[mask_val.values]
        y_va = val_df.loc[mask_val, aspect].values

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_va)

        results.append({
            "aspect": aspect,
            "n_train": int(mask_train.sum()),
            "n_val": int(mask_val.sum()),
            "accuracy": accuracy_score(y_va, y_pred),
            "macro_f1": f1_score(y_va, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_va, y_pred, average="weighted", zero_division=0),
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    mean_row = {
        "aspect": "MEAN",
        "n_train": "",
        "n_val": "",
        "accuracy": res_df["accuracy"].mean(),
        "macro_f1": res_df["macro_f1"].mean(),
        "weighted_f1": res_df["weighted_f1"].mean(),
    }
    res_df = pd.concat([res_df, pd.DataFrame([mean_row])], ignore_index=True)

    DOCS_DIR.mkdir(exist_ok=True)
    out_path = DOCS_DIR / "results_exp1_baseline.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    main()