"""Веб-интерфейс для загрузки отзывов и просмотра результатов анализа."""

import csv
import io
import json
from collections.abc import Iterable, Sequence
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from flask import Flask, render_template, request
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge

from ml.analyzer import ASPECTS, SENTIMENTS, AnalysisResult, ReviewAnalyzer
from ml.split_reviews import TRAIN_FILE


TEXT_COLUMNS = {"text", "отзыв", "текст", "текст отзыва"}


def read_column(rows: Iterable[Sequence[object]]) -> list[object]:
    """Находит столбец с текстом по первой строке CSV или XLSX.

    Args:
        rows: Строки таблицы. Первая строка содержит заголовки столбцов.
    """
    row_iterator = iter(rows)
    header = next(row_iterator, ())
    columns = [
        index for index, value in enumerate(header)
        if isinstance(value, str) and value.strip().casefold() in TEXT_COLUMNS
    ]
    if not columns:
        raise ValueError("Добавьте столбец «Текст отзыва» или «text».")
    index = columns[0]
    return [row[index] for row in row_iterator if len(row) > index and row[index] is not None]


def clean_texts(values: Iterable[object]) -> list[str]:
    """Проверяет тип значений и пропускает пустые строки.

    Args:
        values: Значения из формы или файла, которые должны быть строками.
    """
    texts: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("Каждый отзыв должен быть текстом.")
        text = value.strip()
        if text:
            texts.append(text)
    return texts


def read_upload(upload: FileStorage) -> list[str]:
    """Извлекает тексты отзывов из файла TXT, CSV, JSON или XLSX.

    Вызывает ValueError, если формат не поддерживается, файл повреждён
    или его содержимое не соответствует ожидаемой структуре.

    Args:
        upload: Файл, полученный из формы Flask. Расширение имени задаёт формат.
    """
    extension = (upload.filename or "").lower().rpartition(".")[2]
    if extension == "xlsx":
        try:
            workbook = load_workbook(upload.stream, read_only=True, data_only=True)
            try:
                values = read_column(workbook.worksheets[0].values)
            finally:
                workbook.close()
        except (BadZipFile, InvalidFileException, ParseError, KeyError, IndexError, OSError) as exc:
            raise ValueError("Не удалось открыть XLSX. Проверьте файл.") from exc
        return clean_texts(values)

    if extension not in {"txt", "csv", "json"}:
        raise ValueError("Загрузите файл в формате TXT, CSV, JSON или XLSX.")
    # utf-8-sig позволяет прочитать файлы как с меткой BOM, так и без неё.
    try:
        content = upload.read().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Сохраните текстовый файл в кодировке UTF-8.") from exc

    if extension == "txt":
        return clean_texts(content.splitlines())
    if extension == "csv":
        header = next(iter(content.splitlines()), "")
        delimiter = ";" if ";" in header and "," not in header else ","
        try:
            rows = csv.reader(io.StringIO(content, newline=""), delimiter=delimiter, strict=True)
            return clean_texts(read_column(rows))
        except csv.Error as exc:
            raise ValueError("Не удалось прочитать CSV. Проверьте разделители и кавычки.") from exc

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Не удалось прочитать JSON. Проверьте синтаксис файла.") from exc
    if not isinstance(data, list):
        raise ValueError("В JSON нужен массив строк или объектов с полем «text».")
    return clean_texts([item.get("text") if isinstance(item, dict) else item for item in data])


def create_app() -> Flask:
    """Обучает модели на train.json и создаёт приложение Flask."""
    if not TRAIN_FILE.exists():
        raise FileNotFoundError("Сначала создайте выборки командой python -m ml.split_reviews")
    # Обучаем модели один раз при запуске. Все запросы используют этот экземпляр.
    analyzer = ReviewAnalyzer(TRAIN_FILE)
    from pathlib import Path
    
    # Находим корень проекта
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    
    app = Flask(
        __name__,
        template_folder=PROJECT_ROOT / "templates",
        static_folder=PROJECT_ROOT / "static"
    )
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    app.config["MAX_FORM_MEMORY_SIZE"] = 8 * 1024 * 1024

    def page(
        text: str = "",
        mode: str = "single",
        result: AnalysisResult | None = None,
        error: str | None = None,
    ) -> str:
        """Формирует HTML формы с результатом анализа или сообщением об ошибке.

        Args:
            text: Введённый текст, который нужно сохранить в форме.
            mode: Режим ввода. `single` означает один отзыв, `lines` — отзыв на строку.
            result: Сводка анализа, если отзывы уже обработаны.
            error: Сообщение об ошибке для показа рядом с формой.
        """
        return render_template(
            "index.html", text=text, mode=mode, result=result, error=error,
            sentiments=SENTIMENTS, aspects=ASPECTS,
        )

    @app.route("/", methods=["GET", "POST"])
    def index() -> str | tuple[str, int]:
        """Показывает форму и анализирует отзывы из отправленного запроса."""
        if request.method == "GET":
            return page()

        text = request.form.get("text", "")
        mode = request.form.get("mode", "single")
        upload = request.files.get("reviews")
        try:
            texts = clean_texts(text.splitlines() if mode == "lines" else [text])
            if upload and upload.filename:
                texts.extend(read_upload(upload))
            if not texts:
                raise ValueError("Введите текст отзыва или загрузите файл с отзывами.")
        except ValueError as exc:
            return page(text, mode, error=str(exc)), 400
        return page(text, mode, result=analyzer.analyze(texts))

    @app.errorhandler(413)
    def too_large(_error: RequestEntityTooLarge) -> tuple[str, int]:
        """Показывает ошибку 413 при превышении лимита размера запроса.

        Args:
            _error: Исключение о превышении размера запроса, переданное Flask.
        """
        return page(error="Размер запроса должен быть меньше 8 МБ."), 413

    return app


