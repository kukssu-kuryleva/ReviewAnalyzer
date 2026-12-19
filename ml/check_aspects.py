import json
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parent.parent / "data"

for name in ["train_marked", "validation_marked", "test_marked"]:
    p = base / f"{name}.json"
    with open(p, encoding="utf-8") as f:
        d = json.load(f)

    labels = Counter()
    sents = Counter()
    aspect_sent = Counter()

    for r in d:
        for a in r.get("aspects", []):
            labels[a["label"]] += 1
            sents[a["sentiment"]] += 1
            aspect_sent[(a["label"], a["sentiment"])] += 1

    print(f"=== {name} (N={len(d)}) ===")
    print("LABELS:", labels.most_common())
    print("SENTIMENTS:", sents)
    print("ASPECT×SENTIMENT:", aspect_sent.most_common())
    print()