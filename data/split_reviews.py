"""Воспроизводимое разбиение размеченных отзывов на три выборки."""

import json
from collections import defaultdict
from pathlib import Path
from random import Random
from typing import TypedDict


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "yandex_reviews_absa.json"
SPLIT_DIR = ROOT / "data" / "splits"
TRAIN_FILE = SPLIT_DIR / "train.json"


class AspectAnnotation(TypedDict):
    """Метки темы и тональности из разметки фрагмента отзыва."""

    label: str
    sentiment: str


class LabeledReview(TypedDict):
    """Поля размеченного отзыва, которые используются при обучении и разбиении."""

    text: str
    overall_impression: str
    aspects: list[AspectAnnotation]


def normalize_text(text: str) -> str:
    """Приводит регистр, букву «ё» и пробелы к одному виду.

    Args:
        text: Исходный текст одного отзыва.
    """
    return " ".join(text.casefold().replace("ё", "е").split())


def split_reviews(reviews: list[LabeledReview]) -> dict[str, list[LabeledReview]]:
    """Распределяет отзывы по train, validation и test примерно в долях 80/10/10.

    Группирует одинаковые нормализованные тексты и сохраняет пропорции
    общей тональности между выборками.

    Args:
        reviews: Размеченные отзывы с текстом и меткой общей тональности.
    """
    # Одинаковые тексты должны целиком попасть в одну выборку.
    groups: dict[str, list[LabeledReview]] = defaultdict(list)
    for review in reviews:
        groups[normalize_text(review["text"])].append(review)

    by_sentiment: dict[str, list[list[LabeledReview]]] = defaultdict(list)
    for group in groups.values():
        sentiment = group[0]["overall_impression"]
        if any(review["overall_impression"] != sentiment for review in group):
            raise ValueError("Одинаковые тексты имеют разные метки общей тональности.")
        by_sentiment[sentiment].append(group)

    # Фиксированный seed даёт воспроизводимое разбиение внутри каждой тональности.
    rng = Random(42)
    splits: dict[str, list[LabeledReview]] = {"train": [], "validation": [], "test": []}
    for sentiment in sorted(by_sentiment):
        examples = by_sentiment[sentiment]
        rng.shuffle(examples)
        holdout_size = round(len(examples) * 0.1)
        slices = {
            "train": examples[2 * holdout_size:],
            "validation": examples[:holdout_size],
            "test": examples[holdout_size:2 * holdout_size],
        }
        for name, split_groups in slices.items():
            for group in split_groups:
                splits[name].extend(group)

    for split in splits.values():
        rng.shuffle(split)
    return splits


def main() -> None:
    """Читает исходный JSON и записывает три файла выборок в data/splits."""
    # Записываем исходные словари целиком, включая поля, которые модель не использует.
    reviews: list[LabeledReview] = json.loads(SOURCE.read_text(encoding="utf-8"))
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in split_reviews(reviews).items():
        path = SPLIT_DIR / f"{name}.json"
        path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{path.relative_to(ROOT)} — {len(split)} отзывов")


if __name__ == "__main__":
    main()
