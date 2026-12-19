import json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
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


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def build_models():
    return {
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=20),
            n_estimators=30,
            n_jobs=-1,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=30,
            n_jobs=-1,
            random_state=42,
        ),
    }


def main():
    train_df = load_split("train")
    val_df = load_split("val")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])

    results = []

    # 1. Аспекты
    for aspect in ASPECTS:
        mask_train = train_df[aspect] != ""
        mask_val = val_df[aspect] != ""

        X_tr = X_train[mask_train.values]
        y_tr = train_df.loc[mask_train, aspect].values
        X_va = X_val[mask_val.values]
        y_va = val_df.loc[mask_val, aspect].values

        for name, clf in build_models().items():
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_va)

            row = {
                "aspect": aspect,
                "model": name,
                "n_train": int(mask_train.sum()),
                "n_val": int(mask_val.sum()),
            }
            row.update(metrics(y_va, y_pred))
            results.append(row)

    # 2. Overall impression (отдельно, не входит в MEAN)
    train_ov = load_overall("train_marked.json")
    val_ov = load_overall("validation_marked.json")

    vec_ov = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_tr_ov = vec_ov.fit_transform(train_ov["text"])
    X_va_ov = vec_ov.transform(val_ov["text"])

    for name, clf in build_models().items():
        clf.fit(X_tr_ov, train_ov["overall"])
        y_pred_ov = clf.predict(X_va_ov)

        row = {
            "aspect": "Overall",
            "model": name,
            "n_train": len(train_ov),
            "n_val": len(val_ov),
        }
        row.update(metrics(val_ov["overall"], y_pred_ov))
        results.append(row)

    res_df = pd.DataFrame(results)

    # 3. MEAN по аспектам (без Overall) — отдельно для каждой модели
    aspect_rows = res_df[res_df["aspect"] != "Overall"]
    mean_rows = []

    for model, grp in aspect_rows.groupby("model"):
        mean_rows.append({
            "aspect": "MEAN",
            "model": model,
            "n_train": "",
            "n_val": "",
            "accuracy": grp["accuracy"].mean(),
            "macro_f1": grp["macro_f1"].mean(),
            "weighted_f1": grp["weighted_f1"].mean(),
        })

    res_df = pd.concat([res_df, pd.DataFrame(mean_rows)], ignore_index=True)
    res_df = res_df.sort_values(["aspect", "model"]).reset_index(drop=True)

    print(res_df.to_string(index=False))

    DOCS_DIR.mkdir(exist_ok=True)
    out_path = DOCS_DIR / "results_exp4_ensembles.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    main()