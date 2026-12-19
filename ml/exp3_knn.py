import json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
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
    val_df = load_split("val")

    # Один общий словарь для аспектов
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])

    results = []

    # 1. Аспекты: перебор k и метрик для каждого аспекта
    for aspect in ASPECTS:
        mask_train = train_df[aspect] != ""
        mask_val = val_df[aspect] != ""

        X_tr = X_train[mask_train.values]
        y_tr = train_df.loc[mask_train, aspect].values
        X_va = X_val[mask_val.values]
        y_va = val_df.loc[mask_val, aspect].values

        for k in [1, 3, 5, 7, 11]:
            for metric in ["euclidean", "manhattan", "cosine"]:
                clf = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
                clf.fit(X_tr, y_tr)
                y_pred = clf.predict(X_va)

                results.append({
                    "aspect": aspect,
                    "k": k,
                    "metric": metric,
                    "n_train": int(mask_train.sum()),
                    "n_val": int(mask_val.sum()),
                    "accuracy": accuracy_score(y_va, y_pred),
                    "macro_f1": f1_score(y_va, y_pred, average="macro", zero_division=0),
                    "weighted_f1": f1_score(y_va, y_pred, average="weighted", zero_division=0),
                })

    # 2. Overall impression (отдельно, не входит в MEAN)
    train_ov = load_overall("train_marked.json")
    val_ov = load_overall("validation_marked.json")

    vec_ov = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_tr_ov = vec_ov.fit_transform(train_ov["text"])
    X_va_ov = vec_ov.transform(val_ov["text"])

    for k in [1, 3, 5, 7, 11]:
        for metric in ["euclidean", "manhattan", "cosine"]:
            clf_ov = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
            clf_ov.fit(X_tr_ov, train_ov["overall"])
            y_pred_ov = clf_ov.predict(X_va_ov)

            results.append({
                "aspect": "Overall",
                "k": k,
                "metric": metric,
                "n_train": len(train_ov),
                "n_val": len(val_ov),
                "accuracy": accuracy_score(val_ov["overall"], y_pred_ov),
                "macro_f1": f1_score(val_ov["overall"], y_pred_ov, average="macro", zero_division=0),
                "weighted_f1": f1_score(val_ov["overall"], y_pred_ov, average="weighted", zero_division=0),
            })

    res_df = pd.DataFrame(results)

    # 3. MEAN по аспектам (без Overall) — но теперь для каждой пары (k, metric)
    #    считаем среднее по 9 аспектам и добавляем строки с aspect="MEAN"
    mean_rows = []
    aspect_rows = res_df[res_df["aspect"] != "Overall"]

    for (k, metric), grp in aspect_rows.groupby(["k", "metric"]):
        mean_rows.append({
            "aspect": "MEAN",
            "k": k,
            "metric": metric,
            "n_train": "",
            "n_val": "",
            "accuracy": grp["accuracy"].mean(),
            "macro_f1": grp["macro_f1"].mean(),
            "weighted_f1": grp["weighted_f1"].mean(),
        })

    res_df = pd.concat([res_df, pd.DataFrame(mean_rows)], ignore_index=True)

    # Сортировка для удобства: сначала по aspect, потом k, metric
    res_df = res_df.sort_values(["aspect", "k", "metric"]).reset_index(drop=True)

    print(res_df.to_string(index=False))

    DOCS_DIR.mkdir(exist_ok=True)
    out_path = DOCS_DIR / "results_exp3_knn.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    main()