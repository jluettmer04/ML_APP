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
    header_row: int | None = None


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


def _xls(data):
    import xlrd
    _check_bytes(data)
    try: return xlrd.open_workbook(file_contents=data, on_demand=True)
    except Exception as exc: raise UploadError("This Excel file could not be opened. Export a fresh .xls, .xlsx or CSV file.") from exc


def sheet_names(data):
    if data.startswith(bytes.fromhex('d0cf11e0')):
        book=_xls(data)
        try: return book.sheet_names()
        finally: book.release_resources()
    book = _workbook(data)
    try: return book.sheetnames
    finally: book.close()


def select_header(rows, options):
    if not rows: raise UploadError('No header row was found.')
    widths=[sum(not _blank(v) for v in row) for row in rows[:30]]
    width=max(widths,default=0)
    suggested=next((i+1 for i,w in enumerate(widths) if w==width),1) if width>1 else 1
    # Only suggest skipping a short title/blank preamble; never skip a full-width first row.
    if widths[0]>1 or widths[0]>=width: suggested=1
    if options.header_row is None:
        extra=_extra_header_rows(rows,suggested-1,options.missing)
        if extra:
            # Keep the row with the more telling names: LIMIT_BAL says more than X1.
            first,last=suggested,suggested+extra
            named=last if _placeholder_names(rows[first-1]) else first
            examples=', '.join(str(v).strip() for v in rows[named-1][:4] if not _blank(v))
            notes=[f'Header row: {named}.',f'Suggested header row {named}: this file has {extra+1} rows of column names. FinSight uses row {named} ({examples}, ...) and skips the other. You can change this under File settings.']
            return rows[named-1],[row for row in rows[last:] if len(row)],notes
    chosen=options.header_row or suggested
    if not 1<=chosen<=min(100,len(rows)): raise UploadError('Choose a header row present in the first 100 rows.')
    notes=[f'Header row: {chosen}.']
    if options.header_row is None and suggested>1:
        notes.append(f'Suggested header row {suggested}: earlier rows look like a title. Confirm or change Header row in File settings.')
    return rows[chosen-1], [row for row in rows[chosen:] if len(row)], notes


def _is_number(value):
    if isinstance(value,(int,float)) and not isinstance(value,bool): return True
    return isinstance(value,str) and bool(re.fullmatch(r'[+-]?[\d.,]*\d[\d.,]*',_number_text(value)[0]))


def _extra_header_rows(rows,start,missing):
    """Count rows below the header that still hold names: words sitting on top of number columns."""
    extra=0
    while extra<3 and start+extra+3<len(rows):
        below=rows[start+extra+2:start+extra+42]
        numeric=[]
        for c in range(len(rows[start])):
            values=[row[c] for row in below if c<len(row) and not _blank(row[c]) and str(row[c]).strip() not in missing]
            if values and all(_is_number(v) for v in values): numeric.append(c)
        row=rows[start+extra+1]
        cells=[row[c] if c<len(row) else None for c in numeric]
        words=[v for v in cells if isinstance(v,str) and not _blank(v) and v.strip() not in missing and not _is_number(v)]
        if len(numeric)<2 or len(words)<.8*len(numeric): break
        extra+=1
    return extra


def _placeholder_names(row):
    """X1, X2, V3, Column 4, Unnamed: 5 and blanks carry no meaning."""
    generic=sum(_blank(v) or bool(re.fullmatch(r'(?:[A-Za-z]{1,2}|var|col|column|field|feature|unnamed:?)?[ _]?\d*',str(v).strip(),re.I)) for v in row)
    return generic>=.8*len(row)


def _one_kind(values):
    """A column holding both words and numbers becomes text, so it can be shown and grouped."""
    if values.dtype!=object: return values
    kinds={isinstance(v,str) for v in values if not pd.isna(v)}
    if len(kinds)<2: return values
    return values.map(lambda v: v if isinstance(v,str) or pd.isna(v) else str(int(v)) if isinstance(v,float) and v.is_integer() else str(v))


def stray_text(values):
    """The few words that keep an otherwise numeric column from being read as numbers."""
    filled=values.dropna()
    if pd.api.types.is_numeric_dtype(values) or len(filled)<20: return []
    bad=filled[_numeric(filled).isna().to_numpy()].astype(str).str.strip()
    if bad.empty or len(bad)>.1*len(filled) or bad.nunique()>5: return []
    return sorted(bad.unique())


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
                def score(sep):
                    widths=[len(r) for r in list(csv.reader(StringIO(text),delimiter=sep))[:30] if r]
                    width=max(widths,default=0)
                    return (width>1,sum(w==width for w in widths),width)
                delimiter=max(candidates,key=score)
        try:
            reader = csv.reader(StringIO(text), delimiter=delimiter, strict=True)
            rows = []
            for row in reader:
                rows.append(row)
                if len(rows) > MAX_ROWS + 100:
                    raise UploadError("This file exceeds 100,000 rows. Upload a smaller export or a representative sample.")
            header, rows, header_notes = select_header(rows, options)
            if len(rows)>MAX_ROWS: raise UploadError("This file exceeds 100,000 rows.")
            frame, repairs = _repair_table(header, rows)
        except UploadError:
            raise
        except (csv.Error, ValueError) as exc:
            raise UploadError("The CSV structure is broken. Check quotation marks and separators, then export the table again.") from exc
        notes.append(f"{ENCODINGS[encoding]}; {SEPARATORS[delimiter].lower()} separator.")
        notes.extend(header_notes + repairs)
    elif suffix == ".xls":
        import xlrd
        book=_xls(data)
        try:
            sheet=options.sheet or book.sheet_names()[0]
            if sheet not in book.sheet_names(): raise UploadError("That worksheet is unavailable. Choose another worksheet.")
            ws=book.sheet_by_name(sheet)
            if ws.nrows>MAX_ROWS+100 or ws.ncols>MAX_COLUMNS+1: raise UploadError("This worksheet exceeds 100,000 rows or 500 columns.")
            rows=[]
            for i in range(ws.nrows):
                row=[]
                for cell in ws.row(i):
                    value=cell.value
                    if cell.ctype in (xlrd.XL_CELL_EMPTY,xlrd.XL_CELL_BLANK): value=None
                    elif cell.ctype==xlrd.XL_CELL_DATE: value=xlrd.xldate_as_datetime(value,book.datemode)
                    elif cell.ctype==xlrd.XL_CELL_NUMBER and float(value).is_integer(): value=int(value)
                    elif cell.ctype==xlrd.XL_CELL_ERROR: value="#N/A"
                    row.append(value)
                rows.append(row)
            header,rows,header_notes=select_header(rows,options)
            if len(rows)>MAX_ROWS: raise UploadError("This worksheet exceeds 100,000 rows.")
            frame,repairs=_repair_table(header,rows)
            notes=[f"Worksheet: {sheet}."]+header_notes+repairs
        finally: book.release_resources()
    elif suffix == ".xlsx":
        book = _workbook(data)
        try:
            sheet = options.sheet or book.sheetnames[0]
            if sheet not in book.sheetnames:
                raise UploadError("That worksheet is unavailable. Choose another worksheet.")
            ws = book[sheet]
            if (ws.max_column or 0) > MAX_COLUMNS + 1 or (ws.max_row or 0) > MAX_ROWS + 100:
                raise UploadError("This worksheet exceeds 100,000 rows or 500 columns. Export a smaller table.")
            iterator = ws.iter_rows(values_only=True)
            rows = []
            for row in iterator:
                rows.append(row)
                if len(rows) > MAX_ROWS + 100:
                    raise UploadError("This worksheet exceeds 100,000 rows. Export a smaller table.")
            header,rows,header_notes=select_header(rows,options)
            if len(rows)>MAX_ROWS: raise UploadError("This worksheet exceeds 100,000 rows.")
            frame, repairs = _repair_table(header, rows)
            notes.append(f"Worksheet: {sheet}.")
            notes.extend(header_notes+repairs)
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError("This worksheet could not be read as a table. Put column names in its first row, or export as CSV.") from exc
        finally:
            book.close()
    else:
        raise UploadError("Choose a .csv, .tsv, .xls or .xlsx file. Other formats are not supported.")
    if frame.empty:
        raise UploadError("Only the header was found. Add at least one data row and upload again.")
    tokens = set(options.missing)
    frame = frame.map(lambda v: pd.NA if isinstance(v, str) and v.strip() in tokens else v)
    frame = frame.apply(_one_kind)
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


CURRENCY_SIGNS = '$¢£¤¥֏؋߾߿৲৳৻૱௹฿៛₠₡₢₣₤₥₦₧₨₩₪₫€₭₮₯₰₱₲₳₴₵₶₷₸₹₺₻₼₽₾₿꠸﷼﹩＄￠￡￥￦𑿝𑿞𑿟𑿠𞋿𞲰'


def _number_strings(values):
    text=values.astype('string').str.strip().str.replace('−','-',regex=False)
    text=text.str.replace('['+re.escape(CURRENCY_SIGNS)+']','',regex=True).str.replace(r"[\s'’]",'',regex=True)
    percent=text.str.endswith('%').fillna(False)
    text=text.str.removesuffix('%')
    parens=text.str.startswith('(').fillna(False) & text.str.endswith(')').fillna(False)
    text=text.where(~parens,'-'+text.str.slice(1,-1))
    return text,percent


def _decimal_from_text(text):
    comma=text.str.contains(',',regex=False).fillna(False);dot=text.str.contains('.',regex=False).fillna(False)
    both=comma & dot
    comma_last=text.str.rfind(',')>text.str.rfind('.')
    leading=text.str.match(r'^[+-]?0,\d+$').fillna(False)
    grouping=text.str.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+').fillna(False)
    if leading.any(): return ','
    comma_votes=(both & comma_last) | (comma & ~dot & (~grouping | leading))
    dot_votes=(both & ~comma_last) | (dot & ~comma)
    return ',' if comma_votes.sum()>dot_votes.sum() else '.'


def _number_decimal(values):
    return _decimal_from_text(_number_strings(pd.Series(values))[0])


def detect_decimal(frame):
    return _number_decimal([v for col in frame for v in frame[col].dropna().head(1000)])


def _numeric(values, decimal='Auto'):
    if pd.api.types.is_numeric_dtype(values): return pd.to_numeric(values).astype('Float64')
    text,percent=_number_strings(values)
    mark=_decimal_from_text(text) if decimal=='Auto' else decimal
    thousands=',' if mark=='.' else '.'
    d,t=re.escape(mark),re.escape(thousands)
    pattern=rf'^[+-]?(?:(?:\d{{1,3}}(?:{t}\d{{3}})+|\d+)(?:{d}\d+)?|{d}\d+)(?:[eE][+-]?\d+)?$'
    valid=text.str.fullmatch(pattern).fillna(False) | text.str.lower().isin(['inf','+inf','-inf','infinity'])
    normalized=text.str.replace(thousands,'',regex=False).str.replace(mark,'.',regex=False)
    numbers=pd.to_numeric(normalized.where(valid),errors='coerce').astype('Float64')
    return numbers.where(~percent,numbers/100)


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


def decimal_ambiguous(values):
    if pd.api.types.is_numeric_dtype(values): return False
    text,_=_number_strings(values.dropna())
    commas=text[text.str.contains(',',regex=False).fillna(False)]
    return bool(len(commas)) and bool(commas.str.fullmatch(r'[+-]?[1-9]\d{0,2}(?:,\d{3})+').all()) and not bool(text.str.contains('.',regex=False).any())


def category_question(series):
    values=series.dropna()
    if pd.api.types.is_numeric_dtype(values) and 3<=values.nunique()<=10 and len(values)>=values.nunique()*2 and (values % 1 == 0).all():
        return 'Are these whole-number codes really categories, or are the distances between them meaningful? Confirm Number or Category in Column types.'
    return None


def role_errors(frame, schema, decimal="Auto", date_orders=None, number_orders=None, require_input=True):
    errors = []
    date_orders = date_orders or {}
    number_orders = number_orders or {}
    if not schema["Use as"].isin(ROLES).all():
        return ["Choose a supported type for each column."]
    if require_input and schema["Use as"].isin(["Ignore", "Identifier"]).all():
        errors.append("Keep at least one column as Number, Category, Date or Text.")
    for _, row in schema.iterrows():
        col, role = row["Column"], row["Use as"]
        values = frame[col].dropna()
        if role not in ("Ignore", "Identifier") and values.empty:
            errors.append(f"{col}: this column is empty; set it to Ignore.")
        if role == "Number" and len(values):
            mark=number_orders.get(col,decimal)
            if mark=="Auto" and decimal_ambiguous(values):
                errors.append(f"{col}: choose the decimal mark in Column types; comma grouping is ambiguous.")
            numbers = _numeric(values, mark)
            if numbers.isna().any() or not np.isfinite(numbers.astype(float)).all():
                errors.append(f"{col}: some values are not finite numbers; use Category, Text or Ignore, or correct the file.")
        if role == "Date" and len(values):
            order = date_orders.get(col, date_order(values))
            if order not in ("Month first", "Day first"):
                errors.append(f"{col}: choose the date order in Column types before continuing.")
            elif _dates(values, order).isna().any():
                errors.append(f"{col}: some dates could not be read; use Text or correct the file.")
    return errors


def build_typed_frame(frame, schema, decimal="Auto", date_orders=None, strict=True, number_orders=None, checked_errors=None):
    errors = role_errors(frame, schema, decimal, date_orders, number_orders) if checked_errors is None else checked_errors
    if strict and errors:
        raise UploadError(" ".join(errors))
    result = frame.copy(deep=True)
    date_orders = date_orders or {}
    for _, row in schema.iterrows():
        col, role = row["Column"], row["Use as"]
        if role == "Number":
            values = _numeric(frame[col], (number_orders or {}).get(col,decimal))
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
