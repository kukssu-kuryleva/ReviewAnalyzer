"""Обучение моделей тональности и подготовка сводки по отзывам."""

import json
from collections import Counter
from pathlib import Path
from typing import TypedDict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from .split_reviews import LabeledReview, normalize_text


SENTIMENTS = {"Positive": "Позитивная", "Neutral": "Нейтральная", "Negative": "Негативная"}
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
    """Предсказывает общую тональность и тональность отдельных тем."""

    def __init__(self, train_file: Path) -> None:
        """Обучает модели по размеченным отзывам из указанного JSON-файла.

        Args:
            train_file: Путь к JSON-файлу обучающей выборки.
        """
        reviews: list[LabeledReview] = json.loads(train_file.read_text(encoding="utf-8"))
        # Обе модели используют TF-IDF слов и пар соседних слов.
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize_text, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        features = self.vectorizer.fit_transform([review["text"] for review in reviews])

        self.overall = LogisticRegression(class_weight="balanced", max_iter=500)
        self.overall.fit(features, [review["overall_impression"] for review in reviews])

        # Каждая пара «тема и тональность» становится отдельной бинарной меткой.
        self.aspect_labels = MultiLabelBinarizer()
        targets = self.aspect_labels.fit_transform(
            {(aspect["label"], aspect["sentiment"]) for aspect in review["aspects"]}
            for review in reviews
        )
        self.aspect_model = OneVsRestClassifier(
            LogisticRegression(class_weight="balanced", max_iter=500)
        )
        self.aspect_model.fit(features, targets)

    def analyze(self, texts: list[str]) -> AnalysisResult:
        """Возвращает сводку по всем текстам и подробности по первым 20.

        Args:
            texts: Непустой список, в котором каждая строка — отдельный отзыв.
        """
        features = self.vectorizer.transform(texts)
        sentiments = self.overall.predict(features)
        pairs = self.aspect_labels.inverse_transform(self.aspect_model.predict(features))

        overall_counts = Counter(sentiments)
        pair_counts = Counter(pair for review_pairs in pairs for pair in review_pairs)
        # В общей частоте тема учитывается один раз на отзыв, даже если у неё несколько тональностей.
        topic_counts = Counter(
            topic
            for review_pairs in pairs
            for topic in {topic for topic, _ in review_pairs}
        )

        topics: list[TopicSummary] = [
            {
                "name": ASPECTS[topic],
                "total": count,
                "sentiments": {sentiment: pair_counts[topic, sentiment] for sentiment in SENTIMENTS},
            }
            for topic, count in sorted(
                topic_counts.items(), key=lambda item: (-item[1], ASPECTS[item[0]])
            )
        ]
        # Проблема считается повторяющейся при двух и более негативных упоминаниях.
        problems = sorted(
            (topic for topic in topics if topic["sentiments"]["Negative"] >= 2),
            key=lambda topic: (-topic["sentiments"]["Negative"], topic["name"]),
        )
        return {
            "total": len(texts),
            "overall": overall_counts,
            "topics": topics,
            "problems": problems,
            "reviews": list(zip(texts[:20], sentiments[:20], pairs[:20])),
        }
