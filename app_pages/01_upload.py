import streamlit as st
from src import ui
from src.dataio import ReadOptions, UploadError, read_table, sheet_names, fingerprint, schema_for, role_errors, quality_notes, detect_decimal, ROLES
from src.sample import sample_bytes

wf = st.session_state.wf


def invalidate_review():
    if wf.is_complete("upload"):
        st.toast("Dataset details changed. Review and confirm again before continuing.", icon=":material/info:")
    wf.invalidate_from("upload")
    st.session_state.pop("reviewed", None)


def on_file_change():
    file = st.session_state[st.session_state.active_upload_key]
    if file is None:
        wf.set_source("", b"")
        wf.source = None
    else:
        wf.set_source(file.name, file.getvalue())
    ui.reset_upload_widgets()


@st.cache_data(show_spinner=False, max_entries=3, ttl=1800)
def parse(name, data, options):
    return read_table(name, data, options)


ui.header("Upload your data", "Bring in a spreadsheet, check how it was read, and confirm the dataset for your analysis.", 1)
ui.explain("A dataset is a table with one observation per row and one field per column. FinSight suggests column types from the values it finds, and you can correct them. Confirming a dataset opens Inspect; it does not train a model. Choose the outcome to predict later in Define problem.")
st.caption(":material/privacy_tip: Use public or anonymized data only. No data is sent to an external AI service.")
tab_upload, tab_sample = st.tabs(["Upload file", "Sample datasets"])
with tab_upload:
    st.session_state.active_upload_key = f"upload_file_{st.session_state.get('uploader_version', 0)}"
    st.file_uploader("Choose a dataset", type=["csv", "tsv", "xlsx"], key=st.session_state.active_upload_key, on_change=on_file_change,
                     help="One table with column names in the first row. Up to 200 MB, 100,000 rows and 500 columns.")
with tab_sample:
    with st.container(border=True, key="state_card"):
        st.markdown("**Synthetic financial records**")
        st.write("48 records · 6 columns · Generated example with numbers, categories, dates and a few empty cells.")
        st.caption("No target is preselected. Use it to try the upload review; it is not the course loan-default dataset.")
        if st.button("Load sample dataset", icon=":material/science:"):
            wf.set_source("synthetic_finance.csv", sample_bytes())
            ui.reset_upload_widgets(replace_uploader=True)
            st.rerun()

if not wf.source:
    with st.container(border=True):
        st.subheader(":material/upload_file: Your analysis starts with a table")
        st.write("Drop a CSV or Excel file above, or open Sample datasets to try a generated example.")
        st.caption("Next: review the preview and confirm the dataset. No columns or outcomes are assumed.")
    st.button("Use this dataset", type="primary", disabled=True, help="Choose a file or load a sample first.")
    st.stop()

name, data = wf.source["name"], wf.source["data"]
st.markdown(f"**Reviewing:** {name}")
try:
    with st.expander("File settings", icon=":material/settings:"):
        st.caption("Detected settings are suggestions. Override them if the preview does not match your spreadsheet.")
        c1, c2, c3 = st.columns(3)
        delimiter = c1.selectbox("Separator", ["Auto", ",", ";", "\t", "|"], format_func=lambda v: "Tab" if v == "\t" else v, key="separator", on_change=invalidate_review)
        encoding = c2.selectbox("Text encoding", ["Auto", "utf-8-sig", "utf-16", "cp1252", "latin-1"], key="encoding", on_change=invalidate_review)
        decimal = c3.selectbox("Decimal mark", ["Auto", ".", ","], key="decimal", on_change=invalidate_review)
        sheet = None
        if name.lower().endswith(".xlsx"):
            sheet = st.selectbox("Worksheet", sheet_names(data), key="sheet", on_change=invalidate_review)
            st.caption("Separator and encoding apply only to CSV/TSV files. Excel formula cells use their last saved values.")
        missing_text = st.text_input("Treat these values as empty (separated by semicolons)", value="NA;N/A;NULL;null", key="missing_tokens", help="Blank cells are always empty. Matching is exact and case-sensitive.", on_change=invalidate_review)
        st.caption("Safety limits: 200 MB upload, 200 MB expanded workbook, 100,000 rows, 500 columns.")
        st.caption("Files are read on this app server. The working copy stays in your session; a temporary parsing cache is retained for up to 30 minutes.")
    options = ReadOptions(delimiter, encoding, decimal, sheet, tuple([""] + [v for v in missing_text.split(";") if v]))
    signature = fingerprint(data, options)
    if st.session_state.get("parse_signature") != signature:
        wf.invalidate_from("upload")
        st.session_state.pop("column_editor", None)
        st.session_state.pop("reviewed", None)
        st.session_state.parse_signature = signature
    with st.spinner("Reading your file and checking its structure…"):
        frame, notes = parse(name, data, options)
        actual_decimal = detect_decimal(frame) if decimal == "Auto" else decimal
        schema = schema_for(frame, actual_decimal)
        if wf.accepted_signature == signature and wf.column_types is not None:
            schema = wf.column_types.copy(deep=True)
except UploadError as exc:
    wf.invalidate_from("upload")
    st.error(str(exc), icon=":material/error_outline:")
    st.info("Choose a repaired file above, try a different File setting, or load a sample dataset.", icon=":material/build:")
    st.button("Use this dataset", type="primary", disabled=True, help="Resolve the file issue first.")
    st.stop()
except Exception:
    wf.invalidate_from("upload")
    st.error("This file could not be read. Export a fresh CSV or XLSX file and try again.", icon=":material/error_outline:")
    st.button("Use this dataset", type="primary", disabled=True)
    st.stop()

missing_pct = frame.isna().sum().sum() / frame.size * 100
ui.metrics([("Rows", f"{len(frame):,}"), ("Columns", f"{len(frame.columns):,}"), ("Empty cells", f"{missing_pct:.1f}%"), ("Repeated rows", f"{frame.duplicated().sum():,}")])
st.caption(" ".join(notes))
st.subheader("Review your dataset")
preview_tab, types_tab, notes_tab = st.tabs(["Data preview", "Column types", "Data notes"])
with preview_tab:
    st.caption(f"First {min(20, len(frame))} rows of {len(frame):,}. Scroll to review the table; values should match your source.")
    st.dataframe(frame.head(20), hide_index=True, height=320, width="stretch")
with types_tab:
    st.caption("Types are suggestions. Edit Use as to correct them. Identifier means a reference code; Ignore leaves a column out of later analysis. No values are converted or filled in here.")
    edited = st.data_editor(schema, key="column_editor", hide_index=True, width="stretch", height=min(420, 36 * (len(schema) + 1) + 4),
                        disabled=["Column", "Detected type", "Missing", "Distinct"], on_change=invalidate_review,
                        column_config={"Use as": st.column_config.SelectboxColumn("Use as", options=ROLES, required=True), "Missing": st.column_config.NumberColumn(format="%d"), "Distinct": st.column_config.NumberColumn(format="%d")})
errors = role_errors(frame, edited, actual_decimal)
for error in errors:
    st.error(error, icon=":material/error_outline:")
with notes_tab:
    findings = quality_notes(frame)
    if findings:
        for finding in findings:
            st.write(f"• {finding}")
    else:
        st.write("No empty cells, repeated rows or constant columns were found. Inspect will provide a fuller review.")
ui.insight(f"This table contains {len(frame):,} observations and {len(frame.columns):,} columns. Review the preview and column types, then confirm it to unlock Inspect.")
confirmed = wf.is_complete("upload")
if "reviewed" not in st.session_state:
    st.session_state.reviewed = confirmed
reviewed = st.checkbox("I checked the preview, file settings and column types.", key="reviewed")
if confirmed:
    st.success("Dataset confirmed. Inspect is now unlocked.", icon=":material/check_circle:")
if st.button("Continue to Inspect" if confirmed else "Use this dataset", type="primary", icon=":material/arrow_forward:", disabled=bool(errors) or not reviewed):
    if confirmed:
        st.switch_page(st.session_state.pages["inspect"])
    wf.confirm_upload(frame, edited, signature, actual_decimal)
    st.toast("Dataset confirmed. Inspect is now unlocked.", icon=":material/check_circle:")
    st.rerun()
