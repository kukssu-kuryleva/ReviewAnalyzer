#!/usr/bin/env python3
"""
Парсер отзывов Яндекс Карт по ссылке на заведение -> Excel / CSV.
Собирает: имя пользователя, количество звёзд, текст отзыва.

Установка:
    pip install playwright pandas openpyxl
    playwright install chromium

Использование:
    python yandex_maps_reviews_parser.py "https://yandex.ru/maps/org/nazvanie/1234567890/"
    python yandex_maps_reviews_parser.py URL1 URL2 -o reviews.xlsx
    python yandex_maps_reviews_parser.py URL --csv --max 500
    python yandex_maps_reviews_parser.py URL --show     # с окном браузера (для капчи)

Яндекс подгружает отзывы по мере прокрутки и может показать капчу.
Если капча появилась, запустите с --show и пройдите её вручную: скрипт подождёт.
Вёрстка Яндекса меняется, селекторы вынесены в блок SELECTORS ниже.
"""

import argparse
import os
import re
import sys
import time

import pandas as pd
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

# ---- Селекторы (если Яндекс поменяет вёрстку, правим только здесь) ----
SELECTORS = {
    "review": ".business-review-view",
    "author": ".business-review-view__author-name, [itemprop='author'] [itemprop='name']",
    "text": ".business-review-view__body-text, .spoiler-view__text-container",
    "expand": ".business-review-view__expand, .spoiler-view__button",
    "star_full": ".business-rating-badge-view__star._full",
    "star_half": ".business-rating-badge-view__star._half",
    "rating_meta": "meta[itemprop='ratingValue']",
}


def build_reviews_url(url: str) -> str:
    """Приводит ссылку к странице отзывов заведения."""
    m = re.search(r"(https?://[^/]*yandex\.[a-z]+/maps/org/[^/]+/\d+)", url)
    if not m:
        m2 = re.search(r"/maps/org/(\d+)", url)
        if m2:
            return f"https://yandex.ru/maps/org/{m2.group(1)}/reviews/"
        raise ValueError(f"Не похоже на ссылку на заведение Яндекс Карт: {url}")
    return m.group(1).rstrip("/") + "/reviews/"


def wait_for_captcha(page, headless: bool):
    """Если появилась капча, просим пройти её вручную."""
    if "showcaptcha" in page.url or page.locator("[class*='CheckboxCaptcha']").count():
        if headless:
            print("Яндекс показал капчу. Запустите с --show и пройдите её вручную.", file=sys.stderr)
            sys.exit(2)
        print("Пройдите капчу в окне браузера, жду до 3 минут...")
        page.wait_for_url(lambda u: "showcaptcha" not in u, timeout=180_000)
        page.wait_for_load_state("domcontentloaded")



def set_newest_sort(page):
    """Пытается включить сортировку отзывов от новых к старым."""
    choices = ("По новизне", "Сначала новые", "Сначала новые отзывы")
    controls = ("По умолчанию", "По популярности", "Сначала старые",
                "Сначала новые", "По новизне")

    # Сначала проверяем, не открыт ли уже список вариантов сортировки.
    for label in choices:
        try:
            option = page.get_by_text(label, exact=True).first
            if option.is_visible(timeout=500):
                option.click(timeout=1500)
                page.wait_for_timeout(700)
                print("  сортировка: по новизне")
                return True
        except Exception:
            pass

    # Ищем элемент управления сортировкой по его видимому тексту.
    for selector in ("[class*='reviews'] [class*='sort']",
                     "[class*='review'] [class*='sort']", "button"):
        try:
            items = page.locator(selector)
            for i in range(min(items.count(), 40)):
                item = items.nth(i)
                try:
                    if not item.is_visible():
                        continue
                    label = (item.inner_text(timeout=300) or "").strip()
                    if any(x in label for x in controls):
                        item.click(timeout=1500)
                        page.wait_for_timeout(300)
                        for choice in choices:
                            try:
                                option = page.get_by_text(choice, exact=True).first
                                if option.is_visible(timeout=500):
                                    option.click(timeout=1500)
                                    page.wait_for_timeout(700)
                                    print("  сортировка: по новизне")
                                    return True
                            except Exception:
                                pass
                except Exception:
                    continue
        except Exception:
            pass

    print("  предупреждение: не удалось подтвердить сортировку «по новизне»; "
          "проверьте порядок отзывов в интерфейсе Яндекса.", file=sys.stderr)
    return False


# JS, который одним вызовом вытаскивает данные со всех видимых отзывов
EXTRACT_JS = """
(sel) => Array.from(document.querySelectorAll(sel.review)).map(el => {
    const q = (s) => { const n = el.querySelector(s); return n ? n.textContent.trim() : null; };

    let stars = el.querySelectorAll(sel.star_full).length
              + 0.5 * el.querySelectorAll(sel.star_half).length;
    if (!stars) {
        const meta = el.querySelector(sel.rating_meta);
        stars = meta ? parseFloat(meta.getAttribute('content')) : null;
    }
    return { author: q(sel.author), stars: stars || null, text: q(sel.text) };
})
"""


def parse_place(page, url: str, max_reviews: int, per_rating: int, headless: bool) -> list[dict]:
    reviews_url = build_reviews_url(url)
    print(f"Открываю {reviews_url}")
    page.goto(reviews_url, wait_until="domcontentloaded", timeout=60_000)
    wait_for_captcha(page, headless)

    try:
        page.wait_for_selector(SELECTORS["review"], timeout=20_000)
    except PWTimeout:
        print("Отзывы не найдены (нет отзывов, капча или изменилась вёрстка).", file=sys.stderr)
        return []

    set_newest_sort(page)

    # Подгружаем отзывы, пока не наберётся нужное количество для каждой оценки.
    # При стандартных настройках сохраняется до 40 отзывов каждой оценки (всего до 200).
    stale_rounds, prev_count = 0, 0
    while stale_rounds < 4:
        reviews = page.locator(SELECTORS["review"])
        count = reviews.count()
        rating_counts = page.evaluate("""(sel) => {
            const counts = {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0};
            for (const el of document.querySelectorAll(sel.review)) {
                let stars = el.querySelectorAll(sel.star_full).length
                          + 0.5 * el.querySelectorAll(sel.star_half).length;
                if (!stars) {
                    const meta = el.querySelector(sel.rating_meta);
                    stars = meta ? parseFloat(meta.getAttribute('content')) : 0;
                }
                if (Number.isInteger(stars) && stars >= 1 && stars <= 5) {
                    counts[String(stars)]++;
                }
            }
            return counts;
        }""", SELECTORS)
        if all(rating_counts[str(star)] >= per_rating for star in range(1, 6)):
            break
        reviews.last.scroll_into_view_if_needed()
        page.mouse.wheel(0, 3000)
        time.sleep(1.2)
        stale_rounds = stale_rounds + 1 if count == prev_count else 0
        prev_count = count
        print("\\r  загружено: " + str(count) + "; по оценкам: " +
              ", ".join(f"{star}★ {rating_counts[str(star)]}" for star in range(1, 6)),
              end="", flush=True)
    print()

    # Раскрываем длинные тексты («Ещё»)
    for btn in page.locator(SELECTORS["expand"]).all():
        try:
            btn.click(timeout=500)
        except Exception:
            pass

    data = page.evaluate(EXTRACT_JS, SELECTORS)
    rows = []
    per_rating_counts = {star: 0 for star in range(1, 6)}
    # data сохраняет порядок карточек на странице; при сортировке «по новизне»
    # это позволяет взять самые свежие отзывы отдельно для каждой оценки.
    for d in data:
        stars = d["stars"]
        if stars not in per_rating_counts:
            continue
        if per_rating_counts[stars] >= per_rating:
            continue
        rows.append({
            "Заведение": url,
            "Пользователь": d["author"],
            "Звёзды": stars,
            "Текст отзыва": d["text"],
        })
        per_rating_counts[stars] += 1
        if len(rows) >= max_reviews:
            break

    print(f"  собрано отзывов: {len(rows)}")
    print("  распределение: " + ", ".join(
        f"{star}★ — {per_rating_counts[star]}" for star in range(1, 6)
    ))
    missing = [star for star, n in per_rating_counts.items() if n < per_rating]
    if missing:
        print("  предупреждение: не удалось набрать по "
              f"{per_rating} отзывов для оценок: " +
              ", ".join(f"{s}★" for s in missing), file=sys.stderr)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Парсер отзывов Яндекс Карт")
    ap.add_argument("urls", nargs="+", help="Ссылки на заведения")
    ap.add_argument("-o", "--output", default="yandex_reviews.xlsx")
    ap.add_argument("--csv", action="store_true", help="Сохранить в CSV")
    ap.add_argument("--max", type=int, default=200, help="Общий максимум отзывов на заведение (по умолчанию 200)")
    ap.add_argument("--per-rating", type=int, default=40, help="Сколько отзывов брать для каждой оценки 1–5 (по умолчанию 40)")
    ap.add_argument("--show", action="store_true", help="Показать окно браузера")
    args = ap.parse_args()

    if args.max < 5 * args.per_rating:
        ap.error("--max должен быть не меньше 5 * --per-rating")
    headless = not args.show
    all_rows = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            locale="ru-RU",
            viewport={"width": 1366, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            ),
        )
        page = context.new_page()
        for u in args.urls:
            try:
                all_rows.extend(parse_place(page, u, args.max, args.per_rating, headless))
            except ValueError as e:
                print(e, file=sys.stderr)
            time.sleep(2)
        browser.close()

    if args.csv:
        out = args.output.rsplit(".", 1)[0] + ".csv"
        new_df = pd.DataFrame(all_rows, columns=["Заведение", "Пользователь", "Звёзды", "Текст отзыва"])
        if os.path.exists(out):
            old_df = pd.read_csv(out, encoding="utf-8-sig")
            df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            df = new_df
        df = df.drop_duplicates(
            subset=["Заведение", "Пользователь", "Звёзды", "Текст отзыва"], keep="first"
        )
        df.to_csv(out, index=False, encoding="utf-8-sig")
    else:
        out = args.output
        new_df = pd.DataFrame(all_rows, columns=["Заведение", "Пользователь", "Звёзды", "Текст отзыва"])
        if os.path.exists(out):
            try:
                old_df = pd.read_excel(out, sheet_name="Отзывы", engine="openpyxl")
                df = pd.concat([old_df, new_df], ignore_index=True)
            except ValueError:
                # В книге нет листа «Отзывы» — создаём его из новых данных.
                df = new_df
            writer_args = {"engine": "openpyxl", "mode": "a", "if_sheet_exists": "replace"}
        else:
            df = new_df
            writer_args = {"engine": "openpyxl", "mode": "w"}

        df = df.drop_duplicates(
            subset=["Заведение", "Пользователь", "Звёзды", "Текст отзыва"], keep="first"
        )
        with pd.ExcelWriter(out, **writer_args) as writer:
            df.to_excel(writer, index=False, sheet_name="Отзывы")
            ws = writer.sheets["Отзывы"]
            for letter, w in zip("ABCD", (45, 25, 10, 90)):
                ws.column_dimensions[letter].width = w
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

    added = len(new_df)
    print(f"Готово: получено {added} новых записей; всего в таблице {len(df)} уникальных отзывов -> {out}")


if __name__ == "__main__":
    main()
