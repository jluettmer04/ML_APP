"""Bounded file reading and advisory schema inference; no ML preprocessing."""
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
import csv
import hashlib
import json
import re
import warnings
import zipfile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

MAX_BYTES = 200 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 500
ROLES = ["Number", "Category", "Date", "Text", "Identifier", "Ignore"]


class UploadError(ValueError):
    """An actionable message safe to show to an analyst."""


@dataclass(frozen=True)
class ReadOptions:
    delimiter: str = "Auto"
    encoding: str = "Auto"
    decimal: str = "Auto"
    sheet: str | None = None
    missing: tuple[str, ...] = ("", "NA", "N/A", "NULL", "null")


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
            if sum(i.file_size for i in archive.infolist()) > 200 * 1024 * 1024:
                raise UploadError("This workbook expands beyond 200 MB. Export one sheet as a CSV instead.")
        return load_workbook(BytesIO(data), read_only=True, data_only=True)
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError("This Excel file could not be opened. Save it as a new .xlsx workbook or export it as CSV.") from exc


def sheet_names(data: bytes) -> list[str]:
    book = _workbook(data)
    try:
        return book.sheetnames
    finally:
        book.close()


def _headers(values):
    names = [str(v).strip() if v is not None else "" for v in values]
    if not names or any(not n for n in names):
        raise UploadError("A column header is blank. Give every column a name in the first row and upload again.")
    if len(set(names)) != len(names):
        raise UploadError("Column headers repeat. Give each column a unique name and upload again.")
    if len(names) > MAX_COLUMNS:
        raise UploadError("This file has more than 500 columns. Export only the columns you need.")
    return names


def read_table(name: str, data: bytes, options: ReadOptions = ReadOptions()):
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
            raise UploadError("The text encoding could not be read. Choose an encoding in File settings, or export as UTF-8 CSV.")
        delimiter = options.delimiter
        if delimiter == "Auto":
            try:
                delimiter = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
            except csv.Error:
                # Inconsistent rows must still be checked against the header.
                candidates = ["\t", ",", ";", "|"] if suffix == ".tsv" else [",", ";", "\t", "|"]
                delimiter = max(candidates, key=lambda sep: len(next(csv.reader(StringIO(text), delimiter=sep), [])))
        try:
            reader = csv.reader(StringIO(text), delimiter=delimiter, strict=True)
            headers = _headers(next(reader, []))
            rows = []
            for line, row in enumerate(reader, start=2):
                if not row:  # empty lines carry no observation
                    continue
                if len(row) != len(headers):
                    noun = "value" if len(row) == 1 else "values"
                    raise UploadError(f"Row {line:,} has {len(row)} {noun}, but the header has {len(headers)} columns. Check the separator in File settings or repair that row.")
                rows.append(row)
                if len(rows) > MAX_ROWS:
                    raise UploadError("This file exceeds 100,000 rows. Upload a smaller export or a representative sample.")
            frame = pd.DataFrame(rows, columns=headers)
        except UploadError:
            raise
        except (csv.Error, ValueError) as exc:
            raise UploadError("The CSV structure is broken. Check quotation marks and separators, then export the table again.") from exc
        notes.append(f"Read as {encoding} with {repr(delimiter)} separator.")
    elif suffix == ".xlsx":
        book = _workbook(data)
        try:
            sheet = options.sheet or book.sheetnames[0]
            if sheet not in book.sheetnames:
                raise UploadError("That worksheet is no longer available. Choose another worksheet.")
            ws = book[sheet]
            if (ws.max_column or 0) > MAX_COLUMNS or (ws.max_row or 0) > MAX_ROWS + 1:
                raise UploadError("This worksheet exceeds 100,000 rows or 500 columns. Export a smaller table.")
            rows = ws.iter_rows(values_only=True)
            headers = _headers(next(rows, []))
            values = []
            for row in rows:
                if all(v is None for v in row):
                    continue
                values.append(row)
                if len(values) > MAX_ROWS:
                    raise UploadError("This worksheet exceeds 100,000 rows. Export a smaller table.")
            frame = pd.DataFrame(values, columns=headers)
            notes.append(f"Read worksheet: {sheet}.")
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
    # Missing tokens are explicit, editable parsing rules, not imputation.
    frame = frame.replace(list(options.missing), pd.NA)
    if frame.isna().all().all():
        raise UploadError("Every cell is empty under the current missing-value rules. Check File settings or upload a populated table.")
    if len(frame.columns) == 1:
        notes.append("Only one column was found. Check the separator if you expected more.")
    decimal = detect_decimal(frame) if options.decimal == "Auto" else options.decimal
    notes.append(f"Decimal mark: '{decimal}'.")
    return frame, notes


def detect_decimal(frame) -> str:
    """A suggestion only: mixed/ambiguous conventions require confirmation."""
    comma = dot = 0
    for col in frame:
        text = frame[col].dropna().astype(str).str.strip().head(1000)
        comma += int(text.str.match(r"^[+-]?\d+,\d+$").sum())
        dot += int(text.str.match(r"^[+-]?\d+\.\d+$").sum())
    return "," if comma > dot else "."


def _numeric(values, decimal="."):
    text = values.astype(str).str.strip()
    if decimal == ",":
        text = text.str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def infer_role(series: pd.Series, decimal=".") -> str:
    values = series.dropna()
    if values.empty:
        return "Ignore"
    unique = values.nunique()
    if pd.api.types.is_datetime64_any_dtype(values):
        return "Date"
    text = values.astype(str).str.strip()
    # Keep zero-padded codes as codes even when they contain only digits.
    padded = text.str.match(r"^[+-]?0\d+$").any()
    numbers = _numeric(values, decimal)
    if numbers.notna().all() and not padded:
        if unique <= 2:
            return "Category"
        if len(values) >= 10 and unique == len(values) and (numbers % 1 == 0).all() and numbers.is_monotonic_increasing:
            return "Identifier"
        return "Number"
    date_shape = text.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].*)?$")
    if date_shape.all():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if pd.to_datetime(text, errors="coerce", format="mixed").notna().all():
                return "Date"
    if len(values) >= 10 and unique == len(values):
        return "Identifier" if text.str.len().max() < 64 else "Text"
    if padded or unique <= 20 or unique / len(values) <= .05:
        return "Category"
    return "Text"


def schema_for(frame: pd.DataFrame, decimal=".") -> pd.DataFrame:
    return pd.DataFrame([{
        "Column": col,
        "Detected type": infer_role(frame[col], decimal),
        "Use as": infer_role(frame[col], decimal),
        "Missing": int(frame[col].isna().sum()),
        "Distinct": int(frame[col].nunique()),
    } for col in frame.columns])


def role_errors(frame, schema, decimal=".") -> list[str]:
    errors = []
    if not schema["Use as"].isin(ROLES).all():
        return ["Choose a supported type for each column."]
    if schema["Use as"].isin(["Ignore", "Identifier"]).all():
        errors.append("Keep at least one column as Number, Category, Date or Text.")
    for _, row in schema.iterrows():
        values = frame[row["Column"]].dropna()
        if row["Use as"] not in ("Ignore", "Identifier") and values.empty:
            errors.append(f"{row['Column']}: this column is empty; set it to Ignore.")
        if row["Use as"] == "Number" and len(values):
            numbers = _numeric(values, decimal)
            if numbers.isna().any() or not np.isfinite(numbers.astype(float)).all():
                errors.append(f"{row['Column']}: some values are not finite numbers; use Category, Text or Ignore, or correct the file.")
        if row["Use as"] == "Date" and len(values):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if pd.to_datetime(values, errors="coerce", format="mixed").isna().any():
                    errors.append(f"{row['Column']}: some dates could not be read; use Text or correct the file.")
    return errors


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
