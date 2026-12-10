# FinSight

FinSight guides financial analysts through a machine learning analysis in plain language. This release delivers Upload, Inspect, Explore, Define problem, Prepare and a bounded AI planning agent. Home and all eleven workflow routes exist; Predict and Report remain guarded placeholders. Inspect records explicit data-review decisions; Explore provides descriptive findings and Plotly charts without inventing an outcome.

![FinSight Home](docs/screenshots/upload-fixes/home-1440x900.png)

## Run locally

Use Python 3.11. An API key is optional; the full built workflow works manually.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit. For Streamlit Community Cloud, select this repository, your feature branch, `app.py`, and Python 3.11 in Advanced settings. There is no deployed instance yet.

## Try Upload

1. Choose **Try with sample data** on Home, or **Start with my data** to upload a CSV, TSV, XLS or XLSX file.
2. Review the row count, column count, empty-cell percentage and repeated rows.
3. Review **Data preview**. Open **Column types** or **Reading and data notes** for more detail. Column names and values come from the file; no outcome or categories are preselected.
4. Correct **Use as** in Column types if a suggested type is wrong. For parsing issues, expand **File settings** to override separator, encoding, decimal mark, worksheet or missing-value tokens.
5. Select **Use this dataset** once to confirm and open Inspect. Review issues, explicitly keep or exclude columns and keep or remove duplicate rows, then confirm to open Explore. Later steps stay gated. If date order is ambiguous, choose Month first or Day first in Column types before confirming.

Changing a file, parsing rule or type choice cancels confirmation and discards downstream artifacts. Returning to a page preserves all settings, types, date choices and confirmed work. **Replace file** opens a chooser and keeps the current dataset until a replacement is selected. New files start with automatic settings. The sidebar reflects changes in the same run.

## Workflow

- Data: Upload → Inspect → Explore
- Model: Define problem → Prepare → Train & tune → Compare & choose
- Decide: Decide cutoff → Final test → Predict new customers
- Report: Report

Every route checks all earlier completion flags. Placeholder pages cannot mark themselves complete. One `WorkflowState` object in session state holds data, metadata and future analysis artifacts.

## Upload behavior and limits

- CSV/TSV: automatic comma, semicolon, tab or pipe detection; UTF-8, UTF-16 or Windows encoding detection; editable overrides. Zero-padded codes are preserved.
- Excel: `.xls` and `.xlsx`, with worksheet and header-row selection. Formula cells use the workbook's last saved values.
- Currency signs, thousands grouping, decimal commas and percentages are recognized. Percentages are stored as fractions: `12.5%` becomes `0.125`. Formats such as `01/31/2024` and `31.01.2024` become dates. Ambiguous date order requires an explicit choice.
- Blank headers receive unique names, duplicate headers are renamed, and empty trailing separators are removed, with a short note for each repair. Populated cells are never dropped to make a malformed row fit.
- Empty markers include `NA`, `N/A`, `NULL`, `null`, `NaN`, `nan`, `None`, `?`, `-`, and `#N/A`. The list is editable.
- Empty, genuinely malformed and unsupported files get actionable errors. Non-numeric or infinite values cannot be confirmed as Number; unreadable dates cannot be confirmed as Date.
- Limits: 200 MB uploaded file, 200 MB expanded workbook, 100,000 observations, 500 columns. These are safety ceilings, not a guarantee that every file near those limits fits the deployment's memory budget.
- `raw_df` preserves the source values separately from a validated `typed_df`. Future analysis must use `wf.analysis_df`, which exposes the confirmed typed table. The preview shows typed, right-aligned numbers. No imputation, encoding, scaling or model fitting runs in this release. Target selection requires explicit confirmation in Define problem.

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
app_pages/                Home, Upload, Inspect, Explore, Define and guarded placeholders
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

Use public or anonymized records. Files are processed on the app server, with a session working copy and a temporary parsing cache retained for up to thirty minutes. OpenAI is called only after an explicit agent request when configured; only schema and aggregate statistics are supplied, with anonymous category tokens. Never enter customer records in the goal or chat. Credentials and local environments are ignored by Git.

The course loan dataset and the other real sample datasets are not included. The included sample is synthetic and is not presented as course data. Model fitting, predictions, reports, and deployment are future phases. The planned analytics safeguards in `docs/SPEC.md` require splitting before fitted preprocessing, training-only cross-validation, one final test assessment, cutoffs based on out-of-fold training predictions, and refitting before scoring new cases.

`docs/REQUIREMENTS.md` is checked at every phase boundary and takes precedence over `docs/SPEC.md`; explicit user instructions take precedence over both.

Educational decision support only. FinSight must not make automated credit decisions.

## Inspect and Explore

Inspect lists actual issues by severity and preserves the original table. Nothing is imputed. Decisions are stored in WorkflowState and applied to a separate analysis view only on confirmation. Explore starts with calculated findings, provides distributions and automatic relationship charts, and requires an explicit outcome choice. Correlations show at most 15 ranked numeric columns; scatter plots show at most 5,000 reproducibly sampled populated pairs. Charts limit categorical displays to the 20 largest groups and disclose that limit. No chart implies causation.

The notebook was read for reference and was not copied into the repository. See [phase validation](docs/data_pages_review.md). Run `python scripts/data_pages_check.py` against the running app for the two-page browser walkthrough and 1440×900 captures.


## Agent and Define problem

Describe the decision in Define problem, then choose **Propose a problem**. The agent proposes classification, regression or clustering, a target and event where appropriate, and possible leakage with reasons. **Accept** copies the proposal into editable controls; only **Confirm problem and continue** completes the step. You can also fill in those controls entirely manually. **Change**, **Ask why**, and **Reject** keep the analyst in control. Every built page has a next-action/proposal card and **Ask FinSight** in the sidebar.

Configure `OPENAI_API_KEY` and optionally `OPENAI_MODEL` through Streamlit secrets or Community Cloud's secrets settings. Do not commit credentials. The default model is defined once as `gpt-5.4-mini` in `src/agent.py`. The implementation follows the official [Responses function-calling guide](https://developers.openai.com/api/docs/guides/function-calling) and [mini model documentation](https://developers.openai.com/api/docs/models/gpt-5.4-mini). No API calls happen on rendering, navigation or reruns. A request makes at most seven model calls, with a session-wide limit of twenty-four calls, a per-request service timeout, and cached validated answers scoped to the dataset and workflow context. Failures leave manual controls available.

Read tools are registered in `src/tools.py`; they expose dataset/column profiles, quality findings, correlations, anonymous outcome comparisons and workflow status. Add future read tools there; analysis changes must continue through validated proposals and explicit confirmation. The model receives no individual rows, ID values or actual category labels. Known identifiers and high-cardinality record text are blocked in questions; numerical literals are also blocked outside column names. Free text cannot be perfectly anonymized, so only describe the business goal, not records. Dataset content is explicitly treated as untrusted data. Requests use `store=False`; this does not override your OpenAI organization's retention policy.

Numerical claims use references to calculated tool output, displayed under **Calculated evidence**. Unsupported numerical prose is rejected and corrected within the bounded request. Tools used and evidence remain inspectable. The agent's qualitative interpretation is a proposal, not proof of predictive usefulness or leakage.

For custom calculations, the agent may write DuckDB SQL and choose a Plotly chart. A parser permits only a single SELECT over `dataset` and a small function allowlist. SQL runs in a separate process on a copied in-memory table, with external access, extension installation/loading and Python replacement scans disabled, configuration locked, a five-second deadline, one execution thread and a database memory limit. Results are limited to the first thousand rows, shown locally with **View code**, and never sent back to OpenAI. No generated Python is executed. **Local SQL · no AI needed** in the chat panel provides the same safe executor without a key. This is a constrained SQL runner, not a general code sandbox.

See [agent phase review and real API proposals](docs/agent_review.md), [saved results](docs/agent_live_results.json), and [generated fixtures](scripts/agent_live_check.py). Reproduce the real calls explicitly with `python scripts/agent_live_check.py`; this consumes API credit. Screenshot replay uses the saved actual API answers without new calls:

```bash
streamlit run scripts/agent_proof_app.py --server.port 8502
# another terminal:
python scripts/agent_browser_check.py
```


## Prepare

Review each proposed input, reserve the split, then confirm the preparation plan. Sensitive fields and reference codes start excluded. Labeled tasks reserve an 80/20 split using random state 42, stratified for classification; time-ordered data recommends an earlier/later date split. Missing targets are removed before splitting. Clustering reserves no supervised test sample. After reservation, every built page, agent read tool and local SQL query uses training rows only; test values remain locked until Final test. Automatic leakage checks also use training rows only.

The stored sklearn Pipeline is **unfitted**: training-median imputation and scaling for numbers; most-frequent imputation and one-hot encoding for categories, tolerating unseen values and pandas nullable/category dtypes. Later training must clone and fit this pipeline inside each cross-validation fold. Revising inputs preserves the reserved split; changing an earlier analysis step shows a reset warning first. Upload caches validation and typed columns, asks about ambiguous decimal marks, supports header-row selection, and asks whether a small set of whole numbers represents category codes. Explore excludes identifiers from defaults/findings and shows an explicitly chosen binary event's rate by group.

Run `pytest -q` for the default suite. The 45,000-row tests are marked slow and excluded by default; run `pytest -m slow` explicitly when needed.


## Train, compare, decide, test

Train & tune offers a baseline, logistic regression, pruned CART, random forest and gradient boosting for classification; and a baseline, linear, ridge, lasso, CART and random forest for regression. Each candidate clones the prepared pipeline and uses five training-only CV folds with at most eight settings. Tuning above 10,000 training rows uses a reproducible sample. Binary targets use ROC AUC, multiple classes use balanced accuracy, and regression uses RMSE. Failed models do not stop the others. Compare shows mean CV score and standard error, recommends the simplest model within one standard error of the best, and shows training-only permutation importance.

**Decide cutoff precedes Final test.** Error costs default to 5 for a missed event and 1 for a false alarm. The cutoff minimizes cost on five-fold out-of-fold predictions from all training rows. Fix the model and cutoff before pressing the single-use final assessment button. The chosen pipeline is refitted on all training rows, then assessed on the reserved test rows. The session remembers consumed held-out splits even if later artifacts are reset. Model and cutoff controls lock after test exposure. CV/tuning and cutoff estimates may be optimistic because hyperparameters were selected on the same training data; the final test is the independent check.

Clustering fits K-Means for two through eight groups, shows elbow/silhouette evidence and group profiles, and skips cutoff and supervised testing. `src/results_summary.py` provides JSON-safe aggregate summaries for future agent tools, without estimators, record assignments or raw out-of-fold arrays. Actual categorical group labels are omitted from exported agent summaries.
