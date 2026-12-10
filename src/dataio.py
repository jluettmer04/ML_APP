"""File repair, semantic types and lossless raw/typed table separation."""
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from datetime import date, datetime
import csv
import hashlib
import json
import re
import unicodedata
import warnings
import zipfile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

MAX_BYTES = 200 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 500
DEFAULT_MISSING = ("", "NA", "N/A", "NULL", "null", "NaN", "nan", "None", "?", "-", "#N/A")
ROLES = ["Number", "Category", "Date", "Text", "Identifier", "Ignore"]
ENCODINGS = {"Auto": "Detect automatically", "utf-8-sig": "Standard text (Unicode)", "utf-16": "Unicode text from Excel", "cp1252": "Windows text", "latin-1": "Western European text"}
SEPARATORS = {"Auto": "Detect automatically", ",": "Comma", ";": "Semicolon", "\t": "Tab", "|": "Vertical bar"}


class UploadError(ValueError):
    """An actionable message safe to show to an analyst."""


@dataclass(frozen=True)
class ReadOptions:
    delimiter: str = "Auto"
    encoding: str = "Auto"
    decimal: str = "Auto"
    sheet: str | None = None
    missing: tuple[str, ...] = DEFAULT_MISSING


def fingerprint(data: bytes, options: ReadOptions) -> str:
    return hashlib.sha256(data + json.dumps(options.__dict__, sort_keys=True).encode()).hexdigest()


def _check_bytes(data):
    if not data:
        raise UploadError("This file is empty. Export a table with a header row and at least one data row, then upload it again.")
    if len(data) > MAX_BYTES:
        raise UploadError("This file exceeds 200 MB. Upload a smaller export or a representative sample.")


def _workbook(data):
    _check_bytes(data)
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
                raise UploadError("This workbook expands beyond 200 MB. Export one sheet as a CSV instead.")
        return load_workbook(BytesIO(data), read_only=True, data_only=True)
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError("This Excel file could not be opened. Save it as a new .xlsx workbook or export it as CSV.") from exc


def sheet_names(data):
    book = _workbook(data)
    try:
        return book.sheetnames
    finally:
        book.close()


def _blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _repair_table(header, rows):
    if not header:
        raise UploadError("No header row was found. Export a table with column names in its first row.")
    header = list(header)
    notes = []
    removed = 0
    while len(header) > 1 and _blank(header[-1]) and all(len(row) < len(header) or _blank(row[len(header) - 1]) for row in rows):
        header.pop()
        removed += 1
    if len(header) > MAX_COLUMNS:
        raise UploadError("This file has more than 500 columns. Export only the columns you need.")
    originals = [str(v).strip() if v is not None else "" for v in header]
    reserved = set(originals) - {""}
    used = set()
    names = []
    for index, name in enumerate(originals, 1):
        if not name:
            base = f"Column_{index}"
            name = base
            suffix = 2
            while name in reserved or name in used:
                name = f"{base}_{suffix}"
                suffix += 1
            notes.append(f"Named blank header {index} '{name}'.")
        elif name in used:
            base = name
            suffix = 2
            while f"{base}_{suffix}" in reserved or f"{base}_{suffix}" in used:
                suffix += 1
            name = f"{base}_{suffix}"
            notes.append(f"Renamed duplicate header '{base}' to '{name}'.")
        used.add(name)
        names.append(name)
    clean = []
    repaired_rows = 0
    for line, row in enumerate(rows, 2):
        row = list(row)
        if len(row) > len(names) and all(_blank(v) for v in row[len(names):]):
            row = row[:len(names)]
            repaired_rows += 1
        if len(row) != len(names):
            noun = "value" if len(row) == 1 else "values"
            raise UploadError(f"Row {line:,} has {len(row)} {noun}, but the header has {len(names)} columns. Check the separator in File settings or repair that row.")
        clean.append(row)
    if removed or repaired_rows:
        notes.append("Removed trailing separators or empty trailing columns; no populated cells were removed.")
    return pd.DataFrame(clean, columns=names), notes


def read_table(name, data, options=ReadOptions()):
    _check_bytes(data)
    suffix = Path(name).suffix.lower()
    notes = []
    if suffix in (".csv", ".tsv"):
        encodings = ["utf-8-sig", "utf-16", "cp1252"] if options.encoding == "Auto" else [options.encoding]
        text = None
        for encoding in encodings:
            try:
                if encoding == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
                    continue
                text = data.decode(encoding)
                break
            except UnicodeError:
                continue
        if text is None or "\x00" in text:
            raise UploadError("The text could not be read. Choose a text format in File settings, or export a fresh CSV.")
        delimiter = options.delimiter
        if delimiter == "Auto":
            try:
                delimiter = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
            except csv.Error:
                candidates = ["\t", ",", ";", "|"] if suffix == ".tsv" else [",", ";", "\t", "|"]
                delimiter = max(candidates, key=lambda sep: len(next(csv.reader(StringIO(text), delimiter=sep), [])))
        try:
            reader = csv.reader(StringIO(text), delimiter=delimiter, strict=True)
            header = next(reader, [])
            rows = []
            for row in reader:
                if not row:
                    continue
                rows.append(row)
                if len(rows) > MAX_ROWS:
                    raise UploadError("This file exceeds 100,000 rows. Upload a smaller export or a representative sample.")
            frame, repairs = _repair_table(header, rows)
        except UploadError:
            raise
        except (csv.Error, ValueError) as exc:
            raise UploadError("The CSV structure is broken. Check quotation marks and separators, then export the table again.") from exc
        notes.append(f"{ENCODINGS[encoding]}; {SEPARATORS[delimiter].lower()} separator.")
        notes.extend(repairs)
    elif suffix == ".xlsx":
        book = _workbook(data)
        try:
            sheet = options.sheet or book.sheetnames[0]
            if sheet not in book.sheetnames:
                raise UploadError("That worksheet is unavailable. Choose another worksheet.")
            ws = book[sheet]
            if (ws.max_column or 0) > MAX_COLUMNS + 1 or (ws.max_row or 0) > MAX_ROWS + 1:
                raise UploadError("This worksheet exceeds 100,000 rows or 500 columns. Export a smaller table.")
            iterator = ws.iter_rows(values_only=True)
            header = next(iterator, [])
            rows = []
            for row in iterator:
                if all(v is None for v in row):
                    continue
                rows.append(row)
                if len(rows) > MAX_ROWS:
                    raise UploadError("This worksheet exceeds 100,000 rows. Export a smaller table.")
            frame, repairs = _repair_table(header, rows)
            notes.append(f"Worksheet: {sheet}.")
            notes.extend(repairs)
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError("This worksheet could not be read as a table. Put column names in its first row, or export as CSV.") from exc
        finally:
            book.close()
    else:
        raise UploadError("Choose a .csv, .tsv or .xlsx file. Other formats are not supported.")
    if frame.empty:
        raise UploadError("Only the header was found. Add at least one data row and upload again.")
    tokens = set(options.missing)
    frame = frame.map(lambda v: pd.NA if isinstance(v, str) and v.strip() in tokens else v)
    if frame.isna().all().all():
        raise UploadError("Every cell is empty under the current missing-value rules. Check File settings or upload a populated table.")
    if len(frame.columns) == 1:
        notes.append("Only one column was found. Check the separator or worksheet if you expected more.")
    return frame, notes


def _number_text(value):
    text = str(value).strip().replace("−", "-")
    text = "".join(c for c in text if unicodedata.category(c) != "Sc")
    text = re.sub(r"[\s'’]", "", text)
    percent = text.endswith("%")
    text = text.removesuffix("%")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    return text, percent


def _number_decimal(values):
    comma = dot = 0
    for value in values:
        text, _ = _number_text(value)
        if "," in text and "." in text:
            if text.rfind(",") > text.rfind("."):
                comma += 1
            else:
                dot += 1
        elif "," in text and not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", text):
            comma += 1
        elif "." in text:
            dot += 1
    return "," if comma > dot else "."


def detect_decimal(frame):
    return _number_decimal([v for col in frame for v in frame[col].dropna().head(1000)])


def _numeric(values, decimal="Auto"):
    mark = _number_decimal(values.dropna()) if decimal == "Auto" else decimal
    thousands = "," if mark == "." else "."
    d, t = re.escape(mark), re.escape(thousands)
    pattern = rf"^[+-]?(?:(?:\d{{1,3}}(?:{t}\d{{3}})+|\d+)(?:{d}\d+)?|{d}\d+)(?:[eE][+-]?\d+)?$"
    def convert(value):
        if pd.isna(value):
            return pd.NA
        text, percent = _number_text(value)
        if text.lower() in ("inf", "+inf", "-inf", "infinity"):
            return float(text)
        if not re.fullmatch(pattern, text):
            return pd.NA
        number = float(text.replace(thousands, "").replace(mark, "."))
        return number / 100 if percent else number
    return pd.Series([convert(v) for v in values], index=values.index, dtype="Float64")


def date_order(values):
    """Resolve a column's convention from unambiguous dates, never a locale guess."""
    first, second = False, False
    ambiguous = False
    for value in values.dropna():
        match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", str(value).strip())
        if not match:
            continue
        a, b = int(match[1]), int(match[2])
        first |= a > 12
        second |= b > 12
        ambiguous |= a <= 12 and b <= 12
    if first and second:
        return "Mixed"
    if first:
        return "Day first"
    if second:
        return "Month first"
    return "Choose format" if ambiguous else "Month first"


def _looks_like_date(values):
    if pd.api.types.is_datetime64_any_dtype(values) or all(isinstance(v, (datetime, date, pd.Timestamp)) for v in values):
        return True
    return values.astype(str).str.strip().str.match(r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].*)?|\d{1,2}[/.-]\d{1,2}[/.-]\d{4})$").all()


def _dates(values, order):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(values, format="mixed", errors="coerce", dayfirst=order == "Day first")


def infer_role(series, decimal="Auto"):
    values = series.dropna()
    if values.empty:
        return "Ignore"
    if _looks_like_date(values):
        return "Date"
    text = values.astype(str).str.strip()
    unique = values.nunique()
    padded = text.str.match(r"^[+-]?0\d+$").any()
    numbers = _numeric(values, decimal)
    if numbers.notna().all() and not padded:
        decorated = not text.str.match(r"^[+-]?\d+$").all()
        if unique <= 2 and not decorated:
            return "Category"
        if not decorated and len(values) >= 10 and unique == len(values) and numbers.is_monotonic_increasing:
            return "Identifier"
        return "Number"
    if len(values) >= 10 and unique == len(values):
        return "Identifier" if text.str.len().max() < 64 else "Text"
    return "Category" if padded or unique <= 20 or unique / len(values) <= .05 else "Text"


def schema_for(frame, decimal="Auto"):
    rows = []
    for col in frame:
        role = infer_role(frame[col], decimal)
        rows.append({"Column": col, "Detected type": role, "Use as": role,
                     "Missing": int(frame[col].isna().sum()), "Distinct": int(frame[col].nunique())})
    return pd.DataFrame(rows)


def role_errors(frame, schema, decimal="Auto", date_orders=None):
    errors = []
    date_orders = date_orders or {}
    if not schema["Use as"].isin(ROLES).all():
        return ["Choose a supported type for each column."]
    if schema["Use as"].isin(["Ignore", "Identifier"]).all():
        errors.append("Keep at least one column as Number, Category, Date or Text.")
    for _, row in schema.iterrows():
        col, role = row["Column"], row["Use as"]
        values = frame[col].dropna()
        if role not in ("Ignore", "Identifier") and values.empty:
            errors.append(f"{col}: this column is empty; set it to Ignore.")
        if role == "Number" and len(values):
            numbers = _numeric(values, decimal)
            if numbers.isna().any() or not np.isfinite(numbers.astype(float)).all():
                errors.append(f"{col}: some values are not finite numbers; use Category, Text or Ignore, or correct the file.")
        if role == "Date" and len(values):
            order = date_orders.get(col, date_order(values))
            if order not in ("Month first", "Day first"):
                errors.append(f"{col}: choose the date order in Column types before continuing.")
            elif _dates(values, order).isna().any():
                errors.append(f"{col}: some dates could not be read; use Text or correct the file.")
    return errors


def build_typed_frame(frame, schema, decimal="Auto", date_orders=None, strict=True):
    errors = role_errors(frame, schema, decimal, date_orders)
    if strict and errors:
        raise UploadError(" ".join(errors))
    result = frame.copy(deep=True)
    date_orders = date_orders or {}
    for _, row in schema.iterrows():
        col, role = row["Column"], row["Use as"]
        if role == "Number":
            values = _numeric(frame[col], decimal)
            if strict or not any(e.startswith(f"{col}:") for e in errors):
                result[col] = values
        elif role == "Date":
            order = date_orders.get(col, date_order(frame[col]))
            if order in ("Month first", "Day first") and (strict or not any(e.startswith(f"{col}:") for e in errors)):
                result[col] = _dates(frame[col], order)
        elif role == "Category":
            result[col] = frame[col].astype("category")
        elif role in ("Identifier", "Text"):
            result[col] = frame[col].astype("string")
    return result


def quality_notes(frame):
    notes = []
    missing = int(frame.isna().sum().sum())
    duplicate = int(frame.duplicated().sum())
    constant = sum(frame[col].nunique() <= 1 for col in frame)
    if missing:
        notes.append(f"{missing:,} empty cells need review in Inspect; no values have been filled in.")
    if duplicate:
        notes.append(f"{duplicate:,} repeated rows were found; no rows have been removed.")
    if constant:
        notes.append(f"{constant:,} columns have one or no distinct values and may add little information.")
    if len(frame) < 20:
        notes.append("This is a small dataset. Later analysis may need more observations.")
    return notes
