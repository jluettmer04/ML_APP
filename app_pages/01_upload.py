"""Upload is a view over durable WorkflowState, never a source of durable settings."""
import hashlib
import streamlit as st
from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype
from src import ui
from src.dataio import (ReadOptions, UploadError, read_table, sheet_names, fingerprint,
                        schema_for, role_errors, build_typed_frame, quality_notes,
                        date_order, decimal_ambiguous, category_question, stray_text, ENCODINGS, SEPARATORS)

wf = st.session_state.wf


def notify_change(changed, was_confirmed):
    if changed and was_confirmed:
        st.toast("Dataset details changed. Confirm the dataset again to continue.", icon=":material/info:")


def save_setting(field, key):
    was_confirmed = wf.is_complete("upload")
    value = st.session_state[key]
    if field == "header_row": value=value or None
    if field == "missing":
        value = tuple([""] + [v.strip() for v in value.split(";") if v.strip()])
    if getattr(wf.upload_options,field)!=value:
        ui.apply_change('upload',lambda:notify_change(wf.update_upload_options(**{field:value}),was_confirmed))


def save_types():
    was_confirmed = wf.is_complete("upload")
    schema = wf.upload_schema.copy(deep=True)
    for row, changes in st.session_state.column_editor.get("edited_rows", {}).items():
        if "Use as" in changes:
            schema.loc[int(row), "Use as"] = changes["Use as"]
    if not wf.upload_schema.equals(schema): ui.apply_change('upload',lambda:notify_change(wf.update_upload_schema(schema),was_confirmed))


def save_date_order(column, key):
    was_confirmed = wf.is_complete("upload")
    value=st.session_state[key]
    if wf.date_orders.get(column)!=value: ui.apply_change('upload',lambda:notify_change(wf.update_date_order(column,value),was_confirmed))


def save_number_order(column,key):
    value=st.session_state[key]
    if wf.number_orders.get(column)!=value: ui.apply_change('upload',lambda:wf.update_number_order(column,value))


def load_file(key):
    file = st.session_state.get(key)
    # Streamlit deleting a widget during navigation is never a source change.
    if file is not None:
        name,data=file.name,file.getvalue()
        ui.apply_change('upload',lambda:(wf.set_source(name,data),ui.reset_upload_widgets()))


@st.cache_data(show_spinner=False, max_entries=3, ttl=1800)
def parse(name, data, options):
    return read_table(name, data, options)


def restore(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


@st.dialog("Replace dataset")
def replace_file():
    key = f"replacement_file_{wf.source_revision}"
    file = st.file_uploader("Choose a replacement", type=["csv", "tsv", "xlsx", "xls"], key=key)
    st.caption("Your current dataset stays in place until you choose a replacement.")
    if file is not None:
        name,data=file.name,file.getvalue()
        # A replacement is already in a dialog; queue the reset warning for the next run.
        ui.apply_change('upload',lambda:(wf.set_source(name,data),ui.reset_upload_widgets()))
        st.rerun()


def render_settings(slot):
    options = wf.upload_options
    values = {"separator": options.delimiter, "encoding": options.encoding,
              "decimal": options.decimal, "header_row": options.header_row or 0, "missing_tokens": ";".join(v for v in options.missing if v)}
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
        st.number_input("Header row (0 = suggest automatically)",min_value=0,max_value=100,key="header_row",on_change=save_setting,args=("header_row","header_row"))
        if wf.source["name"].lower().endswith((".xlsx",".xls")):
            names = sheet_names(wf.source["data"])
            restore("sheet", options.sheet or names[0])
            st.selectbox("Worksheet", names, key="sheet", on_change=save_setting, args=("sheet", "sheet"))
            st.caption("Formula cells use their last saved values. Text settings apply only to CSV and TSV files.")
        st.text_input("Treat these values as empty (separated by semicolons)", key="missing_tokens",
                      on_change=save_setting, args=("missing", "missing_tokens"))
        st.caption("Blank cells are always empty. Currency and grouping signs are read as numbers; percentages become fractions (12.5% becomes 0.125).")
        st.caption("Limits: 200 MB upload and expanded workbook, 100,000 rows, 500 columns. Files are processed on this app server; the temporary parsing cache expires after 30 minutes.")


def file_bar(slot):
    with slot.container(border=True, key="file_bar"):
        name, replace = st.columns([4, 1.3], vertical_alignment="center")
        name.text(wf.source["name"])
        name.caption("Confirmed dataset" if wf.is_complete("upload") else "Not confirmed yet")
        if replace.button("Replace file", icon=":material/swap_horiz:", width="stretch"):
            replace_file()


def render():
    loaded = wf.source is not None
    ui.header("Upload your data", "Choose a spreadsheet from your computer." if not loaded else "Check the preview, then click Use this dataset.", 1)
    if not loaded:
        key = f"upload_file_{wf.source_revision}"
        st.file_uploader("Choose a dataset", type=["csv", "tsv", "xlsx", "xls"], key=key,
                         on_change=load_file, args=(key,), help="CSV, TSV or Excel. Up to 200 MB, 100,000 rows and 500 columns.")
        st.caption("CSV or Excel. One row per record, with column names in the first row.")
        st.caption(":material/privacy_tip: Please use public or anonymized data. The AI sees column summaries only, never single records.")
        ui.next_button("upload", disabled=True, hint="Choose a file first.")
        return

    if wf.split_indices is not None:
        with st.container(border=True):
            st.text(wf.source['name'])
            st.info('A training sample is reserved. Only its rows are shown here; test rows stay locked until Final test.')
            if st.button('Edit source settings or replace the file'):
                ui.apply_change('upload',lambda:wf.invalidate_from('prepare'))
        frame=wf.analysis_df
        ui.metrics([('Training rows',f'{len(frame):,}'),('Columns',f'{len(frame.columns):,}')])
        st.dataframe(frame.head(20),hide_index=True,width='stretch')
        if ui.next_button('upload','Continue to Inspect'):st.switch_page(st.session_state.pages['inspect'])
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
            errors,typed = wf.upload_preview(frame)
    except UploadError as exc:
        file_bar(bar)
        preview.error(str(exc), icon=":material/error_outline:")
        preview.caption("Choose Replace file to try a repaired file, or adjust File settings below.")
        ui.next_button("upload", "Use this dataset", disabled=True, hint="This file cannot be read yet.")
        return
    except Exception:
        file_bar(bar)
        preview.error("This file could not be read. Choose Replace file and try a fresh CSV or Excel export.", icon=":material/error_outline:")
        ui.next_button("upload", "Use this dataset", disabled=True, hint="This file cannot be read yet.")
        return

    file_bar(bar)
    with kpis:
        ui.metrics([("Rows", f"{len(frame):,}"), ("Columns", f"{len(frame.columns):,}"),
                    ("Empty cells", f"{wf._upload_cache['summary']['empty']:.1%}"),
                    ("Repeated rows", f"{wf._upload_cache['summary']['duplicates']:,}")])
        for note in notes[1:]:
            if any(word in note.lower() for word in ("named", "renamed", "trailing")):
                st.caption(note)
        for note in notes:
            if "Suggested header" in note: st.info(note)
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
        strays = {col: words for col in frame if schema.loc[schema.Column == col, "Use as"].iloc[0] in ("Text", "Category", "Identifier") and (words := stray_text(frame[col]))}
        if strays:
            words = sorted({w for group in strays.values() for w in group})
            st.warning(f"These columns look like numbers but also contain words ({', '.join(words[:8])}): {', '.join(list(strays)[:8])}.".replace("$", "\\$"), icon=":material/rule:")
            if st.button("Treat these words as empty", icon=":material/backspace:"):
                ui.apply_change("upload", lambda: (wf.update_upload_options(missing=tuple(dict.fromkeys([*wf.upload_options.missing, *words]))), ui.reset_upload_widgets()))
                st.rerun()
    editor_signature = f"{wf.source_revision}:{signature}"
    if st.session_state.get("editor_signature") != editor_signature:
        st.session_state.pop("column_editor", None)
        st.session_state.editor_signature = editor_signature
    dates = [row["Column"] for _, row in schema.iterrows() if row["Use as"] == "Date"]
    pending_dates = [col for col in dates if wf.date_orders.get(col, date_order(frame[col])) not in ("Month first", "Day first")]
    with types.expander("Column types", icon=":material/table_chart:", expanded=bool(pending_dates) or any("decimal" in e for e in errors)):
        st.caption("Correct any suggestion in Use as. Identifier is a reference code; Ignore leaves a column out of later analysis.")
        st.data_editor(schema, key="column_editor", hide_index=True, width="stretch",
                       height=min(400, 36 * (len(schema) + 1) + 4), on_change=save_types,
                       disabled=["Column", "Detected type", "Missing", "Distinct"],
                       column_config={"Use as": st.column_config.SelectboxColumn(options=["Number", "Category", "Date", "Text", "Identifier", "Ignore"], required=True)})
        for col in frame:
            if schema.loc[schema.Column==col,'Use as'].iloc[0]!='Number': continue
            if wf.upload_options.decimal=='Auto' and col in wf._upload_cache['summary']['ambiguous']:
                key='number_order_'+hashlib.sha256(col.encode()).hexdigest()[:12]
                restore(key,wf.number_orders.get(col,'Auto'))
                st.selectbox('Decimal mark: '+col,['Auto','.',','],format_func=lambda v:{'Auto':'Choose the interpretation','.':'Comma groups thousands (1,234 = 1234)',',':'Comma is decimal (1,234 = 1.234)'}[v],key=key,on_change=save_number_order,args=(col,key))
            question=wf._upload_cache['summary']['questions'].get(col)
            if question: st.info(col+': '+question)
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
        for note in notes + wf._upload_cache['summary']['notes']:
            st.write(note)
        st.caption("Use public or anonymized data only. The optional agent receives only schema and summary statistics when requested. The source values are retained separately from the typed dataset.")
    if ui.next_button("upload", "Use this dataset", disabled=bool(errors), hint="Fix the message above first."):
        if not wf.is_complete("upload"):
            wf.confirm_upload(frame, schema, signature, wf.upload_options.decimal)
        st.switch_page(st.session_state.pages["inspect"])


render()
