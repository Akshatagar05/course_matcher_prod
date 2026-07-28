"""
Reads any supported file format into a list of plain dicts with the same
shape, regardless of source format. loaders.py (and everything past it)
never needs to know or care which format a file arrived in.

Supported: .csv, .json, .txt, .xlsx
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from course_matcher.exceptions import DataValidationError

SUPPORTED_EXTENSIONS = {".csv", ".json", ".txt", ".xlsx"}
_JSON_LIST_KEYS = ("rows", "data", "records", "courses", "items")


def read_rows(path: str) -> list[dict]:
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return _read_csv(path)
    if ext == ".json":
        return _read_json(path)
    if ext == ".txt":
        return _read_delimited_text(path)
    if ext == ".xlsx":
        return _read_xlsx(path)
    raise DataValidationError(
        f"unsupported file extension {ext!r} -- supported: {sorted(SUPPORTED_EXTENSIONS)}", source=path
    )


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: str) -> list[dict]:
    """Accepts either a bare top-level array of objects, or an object
    wrapping the array under a common key (rows/data/records/courses/items)
    -- covers both a raw export and a typical `{"data": [...]}` API shape."""
    with open(path, encoding="utf-8") as f:
        try:
            payload = json.load(f)
        except json.JSONDecodeError as e:
            raise DataValidationError(f"invalid JSON: {e}", source=path) from e

    if isinstance(payload, dict):
        for key in _JSON_LIST_KEYS:
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            raise DataValidationError(
                f"JSON object must contain a list under one of {_JSON_LIST_KEYS}, or be a bare top-level array",
                source=path,
            )
    if not isinstance(payload, list):
        raise DataValidationError("JSON file must be a list of objects", source=path)
    return payload


def _read_delimited_text(path: str) -> list[dict]:
    """.txt is treated as delimited text with an auto-detected delimiter
    (comma, tab, pipe, or semicolon) -- covers plain flat-file exports that
    aren't quite CSV. Falls back to tab-delimited if sniffing fails, since
    that's the most common plain-text export delimiter."""
    with open(path, encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t|;")
        except csv.Error:
            dialect = csv.excel_tab
        return list(csv.DictReader(f, dialect=dialect))


def _read_xlsx(path: str) -> list[dict]:
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise DataValidationError(
            "reading .xlsx requires openpyxl (pip install openpyxl)", source=path
        ) from e

    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)
    try:
        headers = [str(h).strip() if h is not None else "" for h in next(rows_iter)]
    except StopIteration:
        return []

    out: list[dict] = []
    for raw_row in rows_iter:
        if all(cell is None for cell in raw_row):
            continue  # blank trailing rows are common in exported sheets
        out.append({headers[i]: raw_row[i] for i in range(len(headers)) if headers[i]})
    return out
