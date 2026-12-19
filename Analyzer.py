"""Обучение моделей тональности (exp1 baseline) и подготовка сводки по отзывам."""
import json
from collections import Counter
from pathlib import Path
from typing import TypedDict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

try:
    from ml.split_reviews import normalize_text
except ImportError:
    from split_reviews import normalize_text

SENTIMENTS = {
    "Positive": "Позитивная",
    "Neutral": "Нейтральная",
    "Negative": "Негативная",
}
ASPECTS = {
    "Food": "Еда и напитки",
    "Service": "Обслуживание",
    "Price & Value": "Цена и качество",
    "Atmosphere": "Атмосфера",
    "Cleanliness": "Чистота",
    "Waiting Time": "Время ожидания",
    "Menu & Variety": "Меню и разнообразие",
    "Portion Size": "Размер порций",
    "Safety & Security": "Безопасность",
    "Other": "Прочее",
}

# Аспекты, которые реально обучаются (Safety & Security исключён, как в exp1)
ASPECTS_TO_TRAIN = [
    "Atmosphere", "Cleanliness", "Food", "Menu & Variety", "Other",
    "Portion Size", "Price & Value", "Service", "Waiting Time",
]

# Порог вероятности: если max(p) < ASPECT_THRESHOLD, аспект считается не упомянутым
ASPECT_THRESHOLD = 0.5

AspectPrediction = tuple[str, str]
ReviewPrediction = tuple[str, str, tuple[AspectPrediction, ...]]


class TopicSummary(TypedDict):
    """Число отзывов по теме в целом и отдельно по каждой тональности."""
    name: str
    total: int
    sentiments: dict[str, int]


class AnalysisResult(TypedDict):
    """Сводка по набору отзывов и прогнозы для отображения в интерфейсе."""
    total: int
    overall: Counter[str]
    topics: list[TopicSummary]
    problems: list[TopicSummary]
    reviews: list[ReviewPrediction]


class ReviewAnalyzer:
    """Предсказывает общую тональность и тональность отдельных тем (exp1 baseline)."""

    def __init__(self, train_file: Path) -> None:
        """Обучает модели по aggregated_train.csv и train_marked.json."""
        train_dir = train_file.parent

        # 1. Ищем aggregated_train.csv: сначала рядом с train_file, потом на уровень выше
        candidates = [
            train_dir / "aggregated_train.csv",
            train_dir.parent / "aggregated_train.csv",
        ]
        aggregated_path = next((p for p in candidates if p.exists()), None)
        if aggregated_path is None:
            raise FileNotFoundError(
                "Не найден aggregated_train.csv. Проверены пути: "
                + ", ".join(str(p) for p in candidates)
            )

        train_df = pd.read_csv(aggregated_path).fillna("")

        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize_text,
            ngram_range=(1, 2),
            max_features=20000,
        )
        X_train = self.vectorizer.fit_transform(train_df["text"])

        # 2. Обучаем отдельную модель на каждый аспект
        self.aspect_models: dict[str, LogisticRegression] = {}
        for aspect in ASPECTS_TO_TRAIN:
            mask = train_df[aspect] != ""
            if mask.sum() == 0:
                continue
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X_train[mask.values], train_df.loc[mask, aspect].values)
            self.aspect_models[aspect] = clf

        # 3. Overall: из train_marked.json (отдельный vectorizer)
        reviews = json.loads(train_file.read_text(encoding="utf-8"))
        overall_texts, overall_labels = [], []
        for r in reviews:
            text = (r.get("text") or "").strip()
            overall = r.get("overall_impression")
            if text and overall:
                overall_texts.append(text)
                overall_labels.append(overall)

        self.vec_overall = TfidfVectorizer(
            preprocessor=normalize_text,
            ngram_range=(1, 2),
            max_features=20000,
        )
        X_ov = self.vec_overall.fit_transform(overall_texts)
        self.overall_model = LogisticRegression(max_iter=1000)
        self.overall_model.fit(X_ov, overall_labels)

    def analyze(self, texts: list[str]) -> AnalysisResult:
        """Возвращает сводку по всем текстам и подробности по первым 20."""
        # Overall
        X_ov = self.vec_overall.transform(texts)
        overall_preds = self.overall_model.predict(X_ov)

        # Аспекты: для каждого текста — набор пар (aspect, sentiment)
        X_aspects = self.vectorizer.transform(texts)
        all_pairs: list[tuple[AspectPrediction, ...]] = []

        for i in range(len(texts)):
            row = X_aspects[i:i + 1]
            pairs: list[AspectPrediction] = []
            for aspect, clf in self.aspect_models.items():
                proba = clf.predict_proba(row)[0]
                if proba.max() >= ASPECT_THRESHOLD:
                    pred = clf.classes_[proba.argmax()]
                    pairs.append((aspect, pred))
            all_pairs.append(tuple(pairs))

        # Сводка
        overall_counts = Counter(overall_preds)
        pair_counts = Counter(pair for review_pairs in all_pairs for pair in review_pairs)
        topic_counts = Counter(
            topic
            for review_pairs in all_pairs
            for topic in {topic for topic, _ in review_pairs}
        )

        topics: list[TopicSummary] = [
            {
                "name": ASPECTS.get(topic, topic),
                "total": count,
                "sentiments": {
                    sentiment: pair_counts[topic, sentiment] for sentiment in SENTIMENTS
                },
            }
            for topic, count in sorted(
                topic_counts.items(), key=lambda item: (-item[1], ASPECTS.get(item[0], item[0]))
            )
        ]

        problems = sorted(
            (topic for topic in topics if topic["sentiments"]["Negative"] >= 2),
            key=lambda topic: (-topic["sentiments"]["Negative"], topic["name"]),
        )

        return {
            "total": len(texts),
            "overall": overall_counts,
            "topics": topics,
            "problems": problems,
            "reviews": [
                (texts[i], overall_preds[i], all_pairs[i])
                for i in range(min(20, len(texts)))
            ],
        }