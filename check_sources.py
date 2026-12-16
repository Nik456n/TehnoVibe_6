r"""Быстрая проверка PDF в data/raw: что это за документ и похож ли он на правила КАСКО.

Запуск из корня репозитория:
    .\.venv\Scripts\python.exe check_sources.py
Читает только локальные файлы data/raw/*.pdf, ничего не скачивает и не отправляет.
"""
import csv
import pathlib
import sys

import pymupdf

RAW = pathlib.Path("data/raw")
SOURCES = pathlib.Path("data/sources.csv")

# Слова, по которым отличаем КАСКО от «поломок», GAP, ОСАГО и т. п. (ищем без учёта регистра).
MARKERS = {
    "ущерб": "ущерб",
    "угон": "угон",
    "хищение": "хищени",
    "исключения": "исключени",
    "ДТП": "дорожно-транспортн",
    "пожар": "пожар",
    "поломка": "поломк",
    "GAP": "gap",
    "ОСАГО": "осаго",
}


def title_lines(doc, n=3):
    out = []
    for page in doc:
        for line in page.get_text().splitlines():
            line = " ".join(line.split())
            if len(line) > 8:
                out.append(line[:110])
            if len(out) >= n:
                return out
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    insurers = {}
    if SOURCES.exists():
        with SOURCES.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh, delimiter=";"):
                insurers[row["doc_id"]] = row["insurer"]
    files = sorted(RAW.glob("*.pdf"))
    if not files:
        print(f"В {RAW} нет PDF. Запусти из корня репозитория и положи файлы в data/raw/<doc_id>.pdf")
        return 1
    for path in files:
        doc = pymupdf.open(path)
        text = "\n".join(page.get_text() for page in doc).lower()
        pages = len(doc)
        per_page = len(text) / max(pages, 1)
        counts = {name: text.count(stem.lower()) for name, stem in MARKERS.items()}
        casco_like = counts["ущерб"] >= 5 and (counts["угон"] + counts["хищение"]) >= 3 and counts["исключения"] >= 3
        flags = []
        if per_page < 300:
            flags.append("МАЛО ТЕКСТА (скан?)")
        if not casco_like:
            flags.append("НЕ ПОХОЖЕ НА КАСКО")
        if counts["поломка"] > counts["ущерб"]:
            flags.append("ПРО ПОЛОМКИ")
        if counts["ОСАГО"] > 20:
            flags.append("МНОГО ПРО ОСАГО")
        print("=" * 78)
        print(f"{path.stem}  ({insurers.get(path.stem, 'нет в sources.csv')})  страниц: {pages}")
        for line in title_lines(doc):
            print("   >", line)
        print("   слова:", ", ".join(f"{k}={v}" for k, v in counts.items()))
        print("   ВЕРДИКТ:", "похоже на КАСКО" if not flags else "ПРОВЕРИТЬ ГЛАЗАМИ: " + "; ".join(flags))
    expected = set(insurers)
    missing = sorted(expected - {p.stem for p in files})
    if missing:
        print("=" * 78)
        print("Нет файла в data/raw для:", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
