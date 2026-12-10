# FinSight

FinSight guides financial analysts through a machine learning analysis in plain language. This release delivers Upload, Inspect and Explore. Home and all eleven workflow routes exist; Define problem and later steps remain guarded placeholders. Inspect records explicit data-review decisions; Explore provides descriptive findings and Plotly charts without inventing an outcome.

![FinSight Home](docs/screenshots/upload-fixes/home-1440x900.png)

## Run locally

Use Python 3.11. No API key is needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit. For Streamlit Community Cloud, select this repository, your feature branch, `app.py`, and Python 3.11 in Advanced settings. There is no deployed instance yet.

## Try Upload

1. Choose **Try with sample data** on Home, or **Start with my data** to upload a CSV, TSV or XLSX file.
2. Review the row count, column count, empty-cell percentage and repeated rows.
3. Review **Data preview**. Open **Column types** or **Reading and data notes** for more detail. Column names and values come from the file; no outcome or categories are preselected.
4. Correct **Use as** in Column types if a suggested type is wrong. For parsing issues, expand **File settings** to override separator, encoding, decimal mark, worksheet or missing-value tokens.
5. Select **Use this dataset** once to confirm and open Inspect. Review issues, explicitly keep or exclude columns and keep or remove duplicate rows, then confirm to open Explore. Later steps stay gated. If date order is ambiguous, choose Month first or Day first in Column types before confirming.

Changing a file, parsing rule or type choice cancels confirmation and discards downstream artifacts. Returning to a page preserves all settings, types, date choices and confirmed work. **Replace file** opens a chooser and keeps the current dataset until a replacement is selected. New files start with automatic settings. The sidebar reflects changes in the same run.

## Workflow

- Data: Upload → Inspect → Explore
- Model: Define problem → Prepare → Train & tune → Compare & choose → Final test
- Decide: Decide cutoff → Predict new customers
- Report: Report

Every route checks all earlier completion flags. Placeholder pages cannot mark themselves complete. One `WorkflowState` object in session state holds data, metadata and future analysis artifacts.

## Upload behavior and limits

- CSV/TSV: automatic comma, semicolon, tab or pipe detection; UTF-8, UTF-16 or Windows encoding detection; editable overrides. Zero-padded codes are preserved.
- Excel: `.xlsx` only, with worksheet selection. Formula cells use the workbook's last saved values.
- Currency signs, thousands grouping, decimal commas and percentages are recognized. Percentages are stored as fractions: `12.5%` becomes `0.125`. Formats such as `01/31/2024` and `31.01.2024` become dates. Ambiguous date order requires an explicit choice.
- Blank headers receive unique names, duplicate headers are renamed, and empty trailing separators are removed, with a short note for each repair. Populated cells are never dropped to make a malformed row fit.
- Empty markers include `NA`, `N/A`, `NULL`, `null`, `NaN`, `nan`, `None`, `?`, `-`, and `#N/A`. The list is editable.
- Empty, genuinely malformed and unsupported files get actionable errors. Non-numeric or infinite values cannot be confirmed as Number; unreadable dates cannot be confirmed as Date.
- Limits: 200 MB uploaded file, 200 MB expanded workbook, 100,000 observations, 500 columns. These are safety ceilings, not a guarantee that every file near those limits fits the deployment's memory budget.
- `raw_df` preserves the source values separately from a validated `typed_df`. Future analysis must use `wf.analysis_df`, which exposes the confirmed typed table. The preview shows typed, right-aligned numbers. No imputation, encoding, scaling, target selection or model fitting runs in this release.

## Verification and design evidence

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
pytest -q
# In another terminal, keep streamlit run app.py running:
python scripts/browser_check.py
python scripts/visual_check.py
```

The current [Upload fix review](docs/upload_fixes_review.md) records the regression-first tests, the exact Home round trip, the requirements check and new **1440×900** screenshots. The [original design review](docs/design_review.md) and [original screenshot gallery](docs/design-review.html) remain as historical evidence of the first build.

Tests cover unfamiliar schemas, regional CSVs, Excel sheets, repairs, missing markers, numerical/date types, overrides, confirmation, state invalidation and route locking. Real-browser checks exercise file inputs, replacement, the exact A1 settings/navigation sequence, Excel recovery and ambiguous-date blocking. AppTest covers date-order choices and nonfirst-worksheet persistence. ML tests will be added with the later ML steps.

## Structure

```text
app.py                    native st.navigation / st.Page router
app_pages/                Home, Upload, and ten guarded placeholders
src/state.py              WorkflowState and invalidation
src/workflow.py           ordered step definitions
src/dataio.py             file reading, inference and validation
src/ui.py                 shared layouts and responsive styling
src/sample.py             reproducible synthetic sample generator
sample_data/              generated example and provenance
tests/                    pure-function and Streamlit AppTest checks
scripts/                  real-browser checks and screenshot capture
.streamlit/config.toml    colors, typography and upload configuration
```

## Scope, privacy and future safeguards

Use public or anonymized records. Files are processed on the app server, with a session working copy and a temporary parsing cache retained for up to thirty minutes. No external AI service is called. Credentials and local environments are ignored by Git.

The course loan dataset and the other real sample datasets are not included. The included sample is synthetic and is not presented as course data. Modeling, the conversational assistant, predictions, reports, and deployment are future phases. The planned analytics safeguards in `docs/SPEC.md` require splitting before fitted preprocessing, training-only cross-validation, one final test assessment, cutoffs based on out-of-fold training predictions, and refitting before scoring new cases.

`docs/REQUIREMENTS.md` is checked at every phase boundary and takes precedence over `docs/SPEC.md`; explicit user instructions take precedence over both.

Educational decision support only. FinSight must not make automated credit decisions.

## Inspect and Explore

Inspect lists actual issues by severity and preserves the original table. Nothing is imputed. Decisions are stored in WorkflowState and applied to a separate analysis view only on confirmation. Explore starts with calculated findings, provides distributions and automatic relationship charts, and requires an explicit outcome choice. Correlations show at most 15 ranked numeric columns; scatter plots show at most 5,000 reproducibly sampled populated pairs. Charts limit categorical displays to the 20 largest groups and disclose that limit. No chart implies causation.

The notebook was read for reference and was not copied into the repository. See [phase validation](docs/data_pages_review.md). Run `python scripts/data_pages_check.py` against the running app for the two-page browser walkthrough and 1440×900 captures.
