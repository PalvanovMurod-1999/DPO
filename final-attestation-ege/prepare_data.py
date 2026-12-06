"""Создаёт набор переходов между кампаниями бюджетного приёма 2022–2025 годов.

Источник: мониторинг качества приёма НИУ ВШЭ, https://ege.hse.ru/.
Можно передать каталог локальных страниц: python prepare_data.py --source-dir ./html
Без параметра страницы загружаются с сайта. Нужен только Python 3.10+.
"""

import argparse
import csv
import hashlib
import json
import math
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen


SOURCES = {
    2022: "https://ege.hse.ru/rating/2022/91645021/all/",
    2023: "https://ege.hse.ru/rating/2023/95405408/all/",
    2024: "https://ege.hse.ru/rating/2024/98607722/all/",
    2025: "https://ege.hse.ru/rating/2025/102338950/all/",
}
MIN_BUDGET_COUNT = 100
OUTPUT_COLUMNS = [
    "base_year", "target_year", "university_name", "ege_mean", "ege_change",
    "budget_count", "bvi_share", "target_ege_mean",
]


class AdmissionTable(HTMLParser):
    """Извлекает строки таблицы бюджетного приёма."""

    def __init__(self):
        super().__init__()
        self.found = False
        self.in_table = False
        self.row = None
        self.cell = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "table" and dict(attrs).get("id") == "transparence_t":
            if self.found:
                raise ValueError("В документе более одной таблицы результатов.")
            self.found = self.in_table = True
        elif self.in_table and tag == "tr":
            self.row = []
        elif self.row is not None and tag in ("th", "td"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.in_table:
            self.in_table = False


@dataclass(frozen=True)
class Admission:
    name: str
    ege_mean: float | None
    ege_change: float | None
    budget_count: int | None
    bvi_count: int | None
    id_points_excluded: bool | None


def number(value, convert):
    if value in ("", "-", "–", "—"):
        return None
    result = convert(value.replace(",", ".").replace(" ", ""))
    if not math.isfinite(result):
        raise ValueError(f"Недопустимое числовое значение: {value!r}")
    return result


def normalized_name(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def parse_admissions(year, raw_html):
    parser = AdmissionTable()
    parser.feed(raw_html.decode("utf-8-sig"))
    parser.close()
    if len(parser.rows) < 2:
        raise ValueError(f"Пустая таблица бюджетного приёма за {year} год.")
    header, *body = parser.rows
    if len(header) != 6 or not (
        header[0] == "Вуз"
        and "среднего балла ЕГЭ" in header[1] and str(year) in header[1]
        and f"{year}-{year - 1}" in header[2]
        and "зачисленных на бюджетные места" in header[3]
        and ("без экзаменов" in header[4] or "БВИ" in header[4])
        and "вычетом баллов" in header[5]
    ):
        raise ValueError(f"Проверьте структуру таблицы за {year} год: {header!r}")
    rows = {}
    for name, score, change, count, bvi, id_excluded in body:
        key = normalized_name(name)
        if not key or key in rows:
            raise ValueError(f"Пустой или повторный ключ вуза за {year} год: {name!r}")
        rows[key] = Admission(name, number(score, float), number(change, float), number(count, int),
                              number(bvi, int), {"Да": True, "Нет": False, "": None}[id_excluded])
    return rows, header[4]


def build_transitions(tables):
    rows = []
    audit = {}
    for base_year in range(2022, 2025):
        target_year = base_year + 1
        previous = tables[base_year]
        current = tables[target_year]
        summary = {
            "base_year_rows": len(previous),
            "target_year_rows": len(current),
            "eligible_budget_ge_100": 0,
            "not_matched": 0,
            "missing_required_after_match": 0,
            "invalid_rows": 0,
            "included_rows": 0,
            "points_exclusion_flag_changed": 0,
        }
        for key, base in sorted(previous.items(), key=lambda item: item[1].name):
            if base.budget_count is None or base.budget_count < MIN_BUDGET_COUNT:
                continue
            summary["eligible_budget_ge_100"] += 1
            target = current.get(key)
            if target is None:
                summary["not_matched"] += 1
                continue
            if None in (base.ege_mean, base.ege_change, base.bvi_count, target.ege_mean):
                summary["missing_required_after_match"] += 1
                continue
            if (not 0 <= base.bvi_count <= base.budget_count
                or base.ege_mean < 0 or target.ege_mean < 0
                or (base.id_points_excluded and base.ege_mean > 100)
                or (target.id_points_excluded and target.ege_mean > 100)):
                summary["invalid_rows"] += 1
                continue
            rows.append((base_year, target_year, base.name, base.ege_mean, base.ege_change,
                         base.budget_count, base.bvi_count / base.budget_count, target.ege_mean))
            summary["included_rows"] += 1
            if None not in (base.id_points_excluded, target.id_points_excluded):
                summary["points_exclusion_flag_changed"] += int(
                    base.id_points_excluded != target.id_points_excluded
                )
        audit[f"{base_year}→{target_year}"] = summary
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Каталог с файлами 2022.html … 2025.html")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("data") / "monitoring_history.csv")
    args = parser.parse_args()
    tables = {}
    provenance = {}
    for year, url in SOURCES.items():
        if args.source_dir is None:
            request = Request(url, headers={"User-Agent": "Academic data analysis (Python)"})
            with urlopen(request, timeout=30) as response:
                raw_html = response.read()
        else:
            raw_html = (args.source_dir / f"{year}.html").read_bytes()
        tables[year], bvi_column = parse_admissions(year, raw_html)
        provenance[year] = {
            "url": url,
            "sha256": hashlib.sha256(raw_html).hexdigest(),
            "object_count": len(tables[year]),
            "bvi_source_column": bvi_column,
        }
    rows, audit = build_transitions(tables)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(OUTPUT_COLUMNS)
        writer.writerows(rows)
    audit_json = json.dumps({"sources": provenance, "transitions": audit}, ensure_ascii=False, indent=2)
    args.output.with_name("monitoring_audit.json").write_text(audit_json + "\n", encoding="utf-8")
    print(audit_json)


if __name__ == "__main__":
    main()
