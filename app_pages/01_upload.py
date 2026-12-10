"""Upload is a view over durable WorkflowState, never a source of durable settings."""
import hashlib
import streamlit as st
from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype
from src import ui
from src.dataio import (ReadOptions, UploadError, read_table, sheet_names, fingerprint,
                        schema_for, role_errors, build_typed_frame, quality_notes,
                        date_order, ENCODINGS, SEPARATORS)
from src.sample import sample_bytes

wf = st.session_state.wf


def notify_change(changed, was_confirmed):
    if changed and was_confirmed:
        st.toast("Dataset details changed. Confirm the dataset again to continue.", icon=":material/info:")


def save_setting(field, key):
    was_confirmed = wf.is_complete("upload")
    value = st.session_state[key]
    if field == "missing":
        value = tuple([""] + [v.strip() for v in value.split(";") if v.strip()])
    notify_change(wf.update_upload_options(**{field: value}), was_confirmed)


def save_types():
    was_confirmed = wf.is_complete("upload")
    schema = wf.upload_schema.copy(deep=True)
    for row, changes in st.session_state.column_editor.get("edited_rows", {}).items():
        if "Use as" in changes:
            schema.loc[int(row), "Use as"] = changes["Use as"]
    notify_change(wf.update_upload_schema(schema), was_confirmed)


def save_date_order(column, key):
    was_confirmed = wf.is_complete("upload")
    notify_change(wf.update_date_order(column, st.session_state[key]), was_confirmed)


def load_file(key):
    file = st.session_state.get(key)
    # Streamlit deleting a widget during navigation is never a source change.
    if file is not None and wf.set_source(file.name, file.getvalue()):
        ui.reset_upload_widgets()


@st.cache_data(show_spinner=False, max_entries=3, ttl=1800)
def parse(name, data, options):
    return read_table(name, data, options)


def restore(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


@st.dialog("Replace dataset")
def replace_file():
    key = f"replacement_file_{wf.source_revision}"
    file = st.file_uploader("Choose a replacement", type=["csv", "tsv", "xlsx"], key=key)
    st.caption("Your current dataset stays in place until you choose a replacement.")
    if file is not None:
        if wf.set_source(file.name, file.getvalue()):
            ui.reset_upload_widgets()
        st.rerun()


def render_settings(slot):
    options = wf.upload_options
    values = {"separator": options.delimiter, "encoding": options.encoding,
              "decimal": options.decimal, "missing_tokens": ";".join(v for v in options.missing if v)}
    for key, value in values.items():
        restore(key, value)
    with slot.expander("File settings", icon=":material/settings:"):
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Separator", list(SEPARATORS), format_func=SEPARATORS.get, key="separator",
                     on_change=save_setting, args=("delimiter", "separator"))
        c2.selectbox("Text format", list(ENCODINGS), format_func=ENCODINGS.get, key="encoding",
                     on_change=save_setting, args=("encoding", "encoding"))
        c3.selectbox("Decimal mark", ["Auto", ".", ","],
                     format_func=lambda v: {"Auto": "Detect automatically", ".": "Point (1.25)", ",": "Comma (1,25)"}[v],
                     key="decimal", on_change=save_setting, args=("decimal", "decimal"))
        if wf.source["name"].lower().endswith(".xlsx"):
            names = sheet_names(wf.source["data"])
            restore("sheet", options.sheet or names[0])
            st.selectbox("Worksheet", names, key="sheet", on_change=save_setting, args=("sheet", "sheet"))
            st.caption("Formula cells use their last saved values. Text settings apply only to CSV and TSV files.")
        st.text_input("Treat these values as empty (separated by semicolons)", key="missing_tokens",
                      on_change=save_setting, args=("missing", "missing_tokens"))
        st.caption("Blank cells are always empty. Currency and grouping signs are read as numbers; percentages become fractions (12.5% becomes 0.125).")
        st.caption("Limits: 200 MB upload and expanded workbook, 100,000 rows, 500 columns. Files are processed on this app server; the temporary parsing cache expires after 30 minutes.")


def file_bar(slot, disabled=False):
    with slot.container(border=True, key="file_bar"):
        name, replace, use = st.columns([4, 1.3, 1.8], vertical_alignment="center")
        name.text(wf.source["name"])
        name.caption("Confirmed dataset" if wf.is_complete("upload") else "Review the preview, then confirm")
        if replace.button("Replace file", icon=":material/swap_horiz:", width="stretch"):
            replace_file()
        return use.button("Use this dataset", type="primary", icon=":material/arrow_forward:",
                          key="confirm_upload", disabled=disabled, width="stretch")


def render():
    loaded = wf.source is not None
    ui.header("Upload your data", "Choose a spreadsheet to begin your analysis." if not loaded else "", 1)
    if not loaded:
        key = f"upload_file_{wf.source_revision}"
        st.file_uploader("Choose a dataset", type=["csv", "tsv", "xlsx"], key=key,
                         on_change=load_file, args=(key,), help="CSV, TSV or Excel. Up to 200 MB, 100,000 rows and 500 columns.")
        st.caption(":material/privacy_tip: Use public or anonymized data only. No data is sent to an external AI service.")
        with st.container(border=True, key="state_card"):
            st.markdown("**Start with one table**")
            st.write("Choose your file above, or try 48 generated financial records with no real customer data.")
            if st.button("Load sample dataset", icon=":material/science:"):
                wf.set_source("synthetic_finance.csv", sample_bytes())
                ui.reset_upload_widgets()
                st.rerun()
        return

    bar, kpis, preview, settings, types, notes_slot = [st.container() for _ in range(6)]
    try:
        render_settings(settings)
        signature = fingerprint(wf.source["data"], wf.upload_options)
        with st.spinner("Reading your spreadsheet…"):
            frame, notes = parse(wf.source["name"], wf.source["data"], wf.upload_options)
            if wf.upload_schema is None:
                wf.upload_schema = schema_for(frame, wf.upload_options.decimal)
            schema = wf.upload_schema
            errors = role_errors(frame, schema, wf.upload_options.decimal, wf.date_orders)
            typed = build_typed_frame(frame, schema, wf.upload_options.decimal, wf.date_orders, strict=False)
    except UploadError as exc:
        file_bar(bar, disabled=True)
        preview.error(str(exc), icon=":material/error_outline:")
        preview.caption("Choose Replace file to try a repaired file, or adjust File settings below.")
        return
    except Exception:
        file_bar(bar, disabled=True)
        preview.error("This file could not be read. Choose Replace file and try a fresh CSV or Excel export.", icon=":material/error_outline:")
        return

    if file_bar(bar, disabled=bool(errors)):
        if not wf.is_complete("upload"):
            wf.confirm_upload(frame, schema, signature, wf.upload_options.decimal)
        st.switch_page(st.session_state.pages["inspect"])
    with kpis:
        ui.metrics([("Rows", f"{len(frame):,}"), ("Columns", f"{len(frame.columns):,}"),
                    ("Empty cells", f"{frame.isna().sum().sum() / frame.size:.1%}"),
                    ("Repeated rows", f"{frame.duplicated().sum():,}")])
        for note in notes[1:]:
            if any(word in note.lower() for word in ("named", "renamed", "trailing")):
                st.caption(note)
    with preview:
        st.subheader("Data preview")
        st.caption(f"First {min(20, len(frame))} of {len(frame):,} rows · Numbers and dates reflect the column types below.")
        config = {}
        for _, row in schema.iterrows():
            col = row["Column"]
            if row["Use as"] == "Number" and is_numeric_dtype(typed[col]):
                config[col] = st.column_config.NumberColumn(col)
            elif row["Use as"] == "Date" and is_datetime64_any_dtype(typed[col]) and typed[col].dropna().eq(typed[col].dropna().dt.normalize()).all():
                config[col] = st.column_config.DateColumn(col, format="YYYY-MM-DD")
        st.dataframe(typed.head(20), hide_index=True, height=315, width="stretch", column_config=config)
        for error in errors:
            st.error(error, icon=":material/error_outline:")
    editor_signature = f"{wf.source_revision}:{signature}"
    if st.session_state.get("editor_signature") != editor_signature:
        st.session_state.pop("column_editor", None)
        st.session_state.editor_signature = editor_signature
    dates = [row["Column"] for _, row in schema.iterrows() if row["Use as"] == "Date"]
    pending_dates = [col for col in dates if wf.date_orders.get(col, date_order(frame[col])) not in ("Month first", "Day first")]
    with types.expander("Column types", icon=":material/table_chart:", expanded=bool(pending_dates)):
        st.caption("Correct any suggestion in Use as. Identifier is a reference code; Ignore leaves a column out of later analysis.")
        st.data_editor(schema, key="column_editor", hide_index=True, width="stretch",
                       height=min(400, 36 * (len(schema) + 1) + 4), on_change=save_types,
                       disabled=["Column", "Detected type", "Missing", "Distinct"],
                       column_config={"Use as": st.column_config.SelectboxColumn(options=["Number", "Category", "Date", "Text", "Identifier", "Ignore"], required=True)})
        for col in dates:
            # ISO dates state their order already. Other date styles remain correctable.
            if frame[col].dropna().astype(str).str.match(r"^\d{4}[-/]").all():
                continue
            key = "date_order_" + hashlib.sha256(col.encode()).hexdigest()[:12]
            inferred = date_order(frame[col])
            restore(key, wf.date_orders.get(col, inferred if inferred != "Mixed" else "Choose format"))
            st.selectbox(f"Date order: {col}", ["Choose format", "Month first", "Day first"], key=key,
                         on_change=save_date_order, args=(col, key),
                         help="For 01/02/2024, Month first means January 2; Day first means February 1.")
    with notes_slot.expander("Reading and data notes", icon=":material/fact_check:"):
        for note in notes + quality_notes(frame):
            st.write(note)
        st.caption("Use public or anonymized data only. No external AI service is called. The source values are retained separately from the typed dataset.")


render()
