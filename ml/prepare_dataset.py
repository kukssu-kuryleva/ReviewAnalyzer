import json
import csv
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

EXCLUDED_ASPECTS = {"Safety & Security"}

# Тай-брейк при равенстве голосов
TIE_BREAK = "Neutral"


def majority_sentiment(sentiments):
    """Возвращает мажоритарную тональность, при равенстве — TIE_BREAK."""
    counts = Counter(sentiments)
    max_count = max(counts.values())
    winners = [s for s, c in counts.items() if c == max_count]
    if len(winners) == 1:
        return winners[0]
    return TIE_BREAK


def aggregate_reviews(reviews):
    """Превращает список отзывов в список словарей {text, aspect: label}."""
    rows = []
    aspects_seen = set()

    for r in reviews:
        text = r.get("text", "").strip()
        if not text:
            continue

        by_aspect = defaultdict(list)
        for a in r.get("aspects", []):
            label = a.get("label")
            sentiment = a.get("sentiment")
            if not label or not sentiment:
                continue
            if label in EXCLUDED_ASPECTS:
                continue
            by_aspect[label].append(sentiment)
            aspects_seen.add(label)

        row = {"text": text}
        for aspect, sents in by_aspect.items():
            row[aspect] = majority_sentiment(sents)
        rows.append(row)

    return rows, aspects_seen


def save_csv(rows, aspects, path):
    fieldnames = ["text"] + aspects
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def print_distribution(rows, aspects, name):
    print(f"\n=== {name} (N={len(rows)}) ===")
    for aspect in aspects:
        c = Counter(row.get(aspect, "") for row in rows if row.get(aspect))
        total = sum(c.values())
        if total == 0:
            print(f"  {aspect}: нет данных")
            continue
        parts = ", ".join(f"{k}={v} ({v/total*100:.1f}%)" for k, v in c.most_common())
        print(f"  {aspect} ({total}): {parts}")


def main():
    names = {
        "train": "train_marked.json",
        "val": "validation_marked.json",
        "test": "test_marked.json",
    }

    all_aspects = set()
    datasets = {}

    for key, filename in names.items():
        path = DATA_DIR / filename
        with open(path, encoding="utf-8") as f:
            reviews = json.load(f)
        rows, aspects = aggregate_reviews(reviews)
        datasets[key] = rows
        all_aspects.update(aspects)

    aspects = sorted(all_aspects)
    print("Аспекты после фильтрации:", aspects)

    for key, rows in datasets.items():
        out_path = DATA_DIR / f"aggregated_{key}.csv"
        save_csv(rows, aspects, out_path)
        print(f"Сохранено: {out_path}")
        print_distribution(rows, aspects, key)


if __name__ == "__main__":
    main()