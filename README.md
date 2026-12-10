# FinSight

FinSight guides financial analysts through a machine learning analysis in plain language. This release delivers the app skeleton and a complete Upload page. Home and all eleven workflow routes exist; Inspect and later steps are guarded placeholders, with no simulated analysis or model results.

![FinSight Home](docs/screenshots/after/home-1440.png)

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
3. Review **Data preview**, **Column types** and **Data notes**. Column names and values come from the file; no outcome or categories are preselected.
4. Correct **Use as** in Column types if a suggested type is wrong. For parsing issues, expand **File settings** to override separator, encoding, decimal mark, worksheet or missing-value tokens.
5. Check the review box and select **Use this dataset**. **Continue to Inspect** opens the next placeholder; later steps remain locked.

Changing a file, parsing rule or type choice cancels confirmation and discards downstream artifacts. Returning to a confirmed upload retains its types. New files start with automatic parsing settings.

## Workflow

- Data: Upload → Inspect → Explore
- Model: Define problem → Prepare → Train & tune → Compare & choose → Final test
- Decide: Decide cutoff → Predict new customers
- Report: Report

Every route checks all earlier completion flags. Placeholder pages cannot mark themselves complete. One `WorkflowState` object in session state holds data, metadata and future analysis artifacts.

## Upload behavior and limits

- CSV/TSV: automatic comma, semicolon, tab or pipe detection; UTF-8, UTF-16 or Windows encoding detection; editable overrides. Zero-padded codes are preserved.
- Excel: `.xlsx` only, with worksheet selection. Formula cells use the workbook's last saved values.
- Decimal commas are detected from values. Ambiguous conventions require analyst review; no inference is treated as a fact.
- Empty, malformed, unsupported, duplicate-header and blank-header files get actionable errors. Non-numeric or infinite values cannot be confirmed as Number; unreadable dates cannot be confirmed as Date.
- Limits: 200 MB uploaded file, 200 MB expanded workbook, 100,000 observations, 500 columns. These are safety ceilings, not a guarantee that every file near those limits fits the deployment's memory budget.
- CSV values stay as source strings; Excel values retain their loaded types. Confirmed column types are interpretation metadata. No imputation, encoding, scaling, target selection or model fitting runs in this release.

## Verification and design evidence

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
pytest -q
# In another terminal, keep streamlit run app.py running:
python scripts/browser_check.py
python scripts/visual_check.py after
```

The [design review](docs/design_review.md) names the five biggest design problems and their fixes, with before/after captures for Home, empty Upload, loaded Upload, broken Upload and a locked page at **1440 px and 800 px**. [Open the visual gallery](docs/design-review.html) for all twenty screenshots.

Tests cover unfamiliar schemas, regional CSVs, Excel sheets, invalid input, type overrides, explicit confirmation, state invalidation and route locking. Browser checks use three independently shaped generated files and exercise real upload controls and navigation. ML tests will be added with the later ML steps.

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

Educational decision support only. FinSight must not make automated credit decisions.
