# Codex Prompt: FinSight, the full app specification

> **How to use it:** copy everything below the line into Codex, opened in the root of the FinSight repo on your own branch.
> Better still, save it as `docs/SPEC.md` in the repo and tell Codex: *"Read docs/SPEC.md and AGENTS.md, then start with Phase 0."*
> Codex automatically reads `AGENTS.md` in the repo root, so section 13 is written to be saved there.

---

You are working in the FinSight repository, a Streamlit app for a university Machine Learning course (BSAN 750). Read this whole specification before writing any code. You build it phase by phase (section 12). After each phase you stop, show what you did, and wait for my OK.

## 1. Product vision

**FinSight** is an AI-assisted machine learning toolbox for **financial analysts who are not ML experts**: credit risk analysts, loan officers, bank marketing analysts. It takes them from a raw spreadsheet to a defensible, explained decision:

> *"Which loan applicants are likely to default, which model should I trust, what approval cutoff minimizes our losses, and what does the model say about these 10 new applicants?"*

Design principles:
1. **Guided, gated workflow.** The user cannot skip steps. A step unlocks only when the step before it is complete.
2. **Correct by construction.** The app enforces good ML practice (no leakage, tuning by CV, a single test evaluation). The user cannot accidentally cheat.
3. **Plain finance language.** Every number comes with a sentence about what it means for a lending or marketing decision.
4. **Domain-specific but data-agnostic.** The guidance is finance-flavored, but any tidy tabular CSV or Excel file works.
5. **Looks like a real fintech product**, not a default Streamlit demo.
6. **Decision support, not decision making.** The app never auto-approves or auto-denies anyone.

The audience for grading: a professor who grades (a) understanding of the ML workflow (tuning, interpretation), (b) completeness of the modules, and (c) a convincing real-world finance use case. The professor also reads the README.

## 2. Tech stack and constraints

- Python 3.11, Streamlit (≥ 1.40; use `st.navigation` / `st.Page`), pandas, numpy, scikit-learn, statsmodels, plotly, openpyxl, openai.
- **No TensorFlow or PyTorch.** For neural networks use `sklearn.neural_network.MLPClassifier/MLPRegressor`, so the app deploys on Streamlit Community Cloud (about 1 GB RAM).
- No SHAP (too heavy). Explain individual predictions with the model-agnostic method in section 7.10.
- Deployment target: Streamlit Community Cloud. Pin versions in `requirements.txt`, add `runtime.txt` or set Python in the Cloud settings.
- Secrets: `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`) come only from `st.secrets` or environment variables. `.streamlit/secrets.toml` and `.env` must be in `.gitignore`. **The app must work fully without a key**, using rule-based fallback explanations.
- Global `RANDOM_STATE = 42` everywhere, for reproducibility.
- Performance budget: every training run on the 5,000-row demo dataset finishes in under 60 seconds in "Quick" mode. Use `n_jobs=-1` and cache with `st.cache_data` / `st.cache_resource` where it is safe.

## 3. Existing code: audit first, do not rewrite blindly

The repo already has a prototype with roughly this structure:
```
app.py
app_pages/ upload.py, explore.py, problem.py, prepare.py, models.py, train.py, results.py, advisor.py
src/       dataio.py, modeling.py, state.py, chat.py, report.py
```
**Phase 0 is an audit.** Read every file, run the app and the tests, and give me a table: *spec requirement → current status (done / partial / missing / wrong) → file → planned change*. Reuse what works. Refactor toward the target architecture in section 4 only where it is needed.

## 4. Target architecture

```
app.py                     # st.set_page_config, theme CSS, navigation, sidebar (stepper + dataset badge + assistant)
app_pages/
  00_home.py               # landing page
  01_upload.py
  02_inspect.py
  03_explore.py
  04_problem.py
  05_prepare.py
  06_train.py
  07_compare.py
  08_test.py
  09_decide.py             # cutoff / business decision (classification) | segment actions (clustering)
  10_predict.py
  11_report.py
src/
  state.py                 # single source of truth: WorkflowState dataclass in st.session_state, step completion + invalidation
  dataio.py                # robust CSV/Excel reading, type inference, data-quality checks
  eda.py                   # summary stats + plotly figure builders
  problem.py               # target-type detection, model availability rules
  preprocessing.py         # ColumnTransformer builder, leakage / ID / fairness checks
  models.py                # MODEL_REGISTRY: estimators, grids, interpretation hooks
  training.py              # CV tuning, out-of-fold predictions, leaderboard
  evaluation.py            # metrics, ROC/PR/confusion/residual plots, 1-SE recommendation
  decision.py              # cost-based cutoff, risk bands, expected loss
  explain.py               # coefficients/odds ratios, importances, per-case drivers
  assistant.py             # OpenAI chat with tool calls + offline fallback
  report.py                # HTML report + model card export
  ui.py                    # shared components: page header, step explainer, insight box, KPI cards, locked-step screen
sample_data/
  customer_loans.csv       # from CustomerData.csv (classification + clustering demo)
  new_applicants.csv       # 10 rows, no target (prediction demo)
  bank_marketing.csv       # ;-separated, classification, includes the 'duration' leakage trap
  housing_prices.csv       # regression demo (property valuation)
  README.md                # data dictionary + source of every dataset
tests/
.streamlit/config.toml
docs/SPEC.md, docs/demo_script.md
README.md, AGENTS.md, requirements.txt
```

### 4.1 State and gating (`src/state.py`)
- One `WorkflowState` object in `st.session_state["wf"]` holds: raw df, file meta, column types, problem definition, selected features, split indices, preprocessing config, trained results per model, chosen model, test result, cutoff and costs, final refit pipeline, predictions, and the assistant chat history.
- `STEPS` is an ordered list of step IDs. `is_complete(step)` and `is_unlocked(step)` (meaning all earlier steps are complete).
- **Invalidation:** changing an upstream step clears every downstream artifact. A new target clears the split, the models, the test result and the cutoff. Show a toast: "You changed the target, so models need to be retrained."
- A locked page shows a friendly "locked" card with a button to go to the first incomplete step. Never show a stack trace.

## 5. UX and visual design

- **Theme** (`.streamlit/config.toml`): light base, primary `#0F766E` (teal), dark navy text `#0B1F3A`, background `#F7F9FC`, secondary background `#FFFFFF`, font "sans serif". Add a toggle for a dark variant if it is cheap.
- **Custom CSS** (inject once in `app.py`): card containers with 12px radius and a subtle shadow, tighter top padding, styled `st.metric` cards, a hidden "Deploy" button. Keep the CSS in `src/ui.py`.
- **Sidebar:**
  - Logo and name "FinSight" with the tagline "ML decision support for finance"
  - **Progress stepper:** all 11 steps with icons, ✓ for done, ● for current, 🔒 for locked, clickable when unlocked
  - Dataset badge: file name, rows × cols, target, problem type
  - "Ask FinSight" assistant expander (section 9)
  - Footer: "Educational decision-support tool. Not for automated credit decisions."
- **Every page has the same skeleton** (helpers in `src/ui.py`):
  1. `page_header(step_no, title, subtitle)`
  2. `explain_step()`: a collapsed expander "📘 What happens here and why", 3 to 5 sentences in plain language that name the ML concept (e.g. "cross-validation")
  3. Main content
  4. `insight_box()`: a highlighted "💡 What this means for your decision" box with dynamic text built from the actual numbers
  5. `next_step_button()`: a primary button at the bottom, enabled only when the step is complete
- Charts: plotly only, one consistent color sequence (teal, navy, amber, slate, rose), white template, titles phrased as findings ("Defaulters carry higher debt-to-income").
- Use `st.status` / progress bars for training, `st.toast` for confirmations, `st.dialog` for destructive actions (resetting the workflow).
- Empty states always tell the user what to do next. Wrap errors in plain language ("This column has text in it, so it can't be used as a number").
- Tables: `st.dataframe` with `column_config` (number formats, progress bars for importance).

## 6. Page-by-page specification

### 00 Home
- Hero: "From spreadsheet to lending decision, explained." A three-sentence pitch.
- A row of 4 cards with the use cases: Predict loan default (classification) · Estimate a value (regression) · Segment customers (clustering) · Score new applicants.
- A visual workflow diagram (the 11 steps as a horizontal flow).
- Buttons: **"Start with my data"** and **"Try the demo: loan default"**. The second loads `sample_data/customer_loans.csv` and jumps to Inspect.

### 01 Upload
- Tabs: "Upload file" | "Sample datasets" (cards with a description, rows, target and problem type for each sample).
- Upload CSV/XLSX up to 200 MB. Auto-detect the delimiter (`,` `;` tab) and the decimal comma. Show the detected settings with manual overrides.
- Preview the first 20 rows, plus KPI cards: rows, columns, missing cells %, duplicate rows.
- A privacy notice: use public or anonymized data only.
- Complete when the dataset is confirmed with a "Use this dataset" button.

### 02 Inspect (automated data audit)
- Column table: name, inferred type (numeric / categorical / binary / date / ID-like / constant / text), % missing, # unique, example values. The user can override types with a selectbox per column.
- **Data-quality flags**, each with a plain-English recommendation:
  - ID-like column (unique ratio > 0.95, or the name matches `id|ID|number`): "exclude from modeling"
  - Constant or near-constant column (> 99% one value)
  - High missingness (> 40%)
  - Duplicate rows
  - Numeric stored as text, Yes/No columns, mixed types
- KPI summary and a data-quality score (simple and transparent: 100 minus the penalties).
- Complete when the user clicks "Types look right".

### 03 Explore (EDA)
- Section "One variable": a histogram or box plot for numeric columns, a bar chart for categorical ones, and summary stats.
- Section "Relationships": scatter (with optional color by a category), a box plot of a numeric column by a category, a correlation heatmap of the numeric columns (flag |r| > 0.8 as multicollinearity, as in the VIF discussion in class).
- Section "Missing values": a bar chart of missingness per column.
- If a likely target already exists (binary column named default/y/churn/LoanDefault), offer "Compare by outcome": default rate by category, and distributions split by outcome.
- An auto-generated "Top findings" list (3 to 5 bullets: strongest correlations, skewed variables, imbalanced categories).
- Complete when the page has been visited at least once (exploration is optional but encouraged).

### 04 Define problem
- A text area: "What business question do you want to answer?" Keyword plus optional LLM suggestion: "predict whether" means classification, "how much" or "price" means regression, "group" or "segment" means clustering.
- Radio: Classification / Regression / Clustering, preselected from the suggestion and editable.
- Target selectbox (hidden for clustering). Validate it:
  - Classification: 2 to 10 classes. For binary targets, ask **"Which value is the event you want to catch?"** (e.g. LoanDefault = "Yes") and store it as the positive class.
  - Regression: numeric with more than 15 unique values. Otherwise suggest classification.
  - Show the target distribution and the class balance. If the minority share is under 20%, show an imbalance note ("accuracy will be misleading, we will focus on AUC and recall").
- **Model availability table**: every registry model with ✅ available / ⛔ not suitable plus the reason (e.g. "KNN: slow above 20,000 rows", "Neural network: needs ≥ 1,000 rows").
- Complete when the problem type, the target and the positive class are set.

### 05 Prepare
- **Predictor selection:** a multiselect with all columns except the target, prefilled without ID, constant and date columns. Show a warning chip next to risky columns:
  - **Leakage check:** a single-feature AUC > 0.95 (classification) or |r| > 0.95 (regression) with the target, or a name in a post-outcome list (`duration`, `outcome`, `status_after`, `paid`, `chargeoff`): "This may contain information you would not have at decision time."
  - **Fairness check (lending context):** columns like Gender, Age, MaritalStatus, Race, Religion, Ethnicity, PoliticalPartyMem: "Protected or sensitive attribute. Using it in credit decisions may be unlawful (e.g. ECOA in the US). Consider excluding it." Excluded by default, and the user can re-include it with a checkbox.
- **Split settings:** test size slider (default 20%), stratified for classification, random state shown. A visual bar showing train vs test.
- **Preprocessing choices** (explained, not applied yet): numeric imputation (median default / mean), categorical imputation (most frequent), one-hot encoding (`handle_unknown="ignore"`, drop rare levels below 1% into "Other"), standard scaling (automatically on for distance-based and penalized models, explained why).
- Show a schematic of the pipeline: `Imputer → Encoder → Scaler → Model`, with the note: **"These steps learn from the training data only. The test set stays untouched until the final check."**
- Clicking "Create split" performs the split **once**, stores the indices, and shows the resulting row counts and the class balance in train and test.
- Complete when the split exists.

### 06 Train & tune
- Model picker: cards for all *available* models (checkbox per card) with a one-line description, "good for" and "watch out for".
- Mode: **Quick** (small grids, 3-fold) vs **Thorough** (full grids, 5-fold). For datasets above 20,000 rows in Quick mode, tune on a stratified subsample of 10,000 and say so.
- Optional "Advanced" expander per model to edit the grid.
- Tuning: `GridSearchCV` (or `cross_validate` for models without a grid) on the **training set only**, with `StratifiedKFold` for classification and `KFold` for regression. Scoring: ROC AUC for classification, negative RMSE for regression. Store the best params, the mean and std of the CV score, the fit time, and **out-of-fold predicted probabilities** (`cross_val_predict` with the best params). These are reused for the cutoff step.
- Clustering: fit K-Means for k = 2 to 10 on the scaled features. Store WSS (inertia) and the silhouette score for each k.
- A live status per model (queued / training / done ✓ / failed with a readable message).
- Model-specific tuning visuals (as in class):
  - CART: CV score vs `ccp_alpha` (pruning path from `cost_complexity_pruning_path`), with the chosen alpha marked, plus the pruned tree plotted to depth 3
  - Lasso / Ridge / Elastic net: CV score vs log(λ), plus a coefficient path; for Lasso, "variables dropped: …"
  - KNN: CV score vs k
  - Random Forest / GB: a heatmap or bar chart of the CV score across the grid
  - K-Means: elbow plot + silhouette plot with the suggested k
- Complete when at least 1 model (or K-Means) has trained successfully.

### 07 Compare & choose
- **Leaderboard** (CV results only, never test): model, CV metric mean ± std, secondary CV metrics (classification: log loss, PR AUC, accuracy at 0.5; regression: RMSE, MAE, R²), fit time, interpretability rating (High / Medium / Low).
- A chart of the CV score with error bars per model. Overlay the out-of-fold ROC curves (classification) or show predicted vs actual (regression).
- **Recommendation** using the **one-standard-error rule**: among the models within 1 SE of the best CV score, recommend the most interpretable one. Explain it in a sentence: "Gradient Boosting scores highest (AUC 0.84 ± 0.02), but Logistic Regression is within one standard error (0.83) and is much easier to explain to a credit committee, so we recommend it." The user may pick any model.
- An interpretation panel for the selected model:
  - Logistic: an odds-ratio table (fit with statsmodels `Logit` on the training data, unscaled one-hot design) with p-values and plain-English lines: "Each extra 1 point of debt-to-income multiplies the odds of default by 1.12."
  - Linear: coefficients with p-values, R², adjusted R²
  - Trees, RF, GB: feature importance (impurity) + permutation importance on the training CV folds
  - KNN, MLP: permutation importance only
- Clustering branch: choose k (default = best silhouette), then the **segment profile** table (mean of each feature per cluster, size, % of customers) plus auto-generated segment names ("High-income, low-debt", etc.) and a 2D PCA scatter colored by segment.
- Complete when the user clicks **"Confirm final model"**.

### 08 Final test (classification and regression)
- A big warning card: "The test set is used exactly once, for the model you chose. This is the honest estimate of how it will perform on new customers."
- Button **"Run final test"**. Fit the chosen pipeline on the full training set, evaluate it on the test set, and store the result. After that the button turns into "✓ Test completed on <timestamp>". Re-running requires going back and changing the model, which marks the result "re-tested ⚠️" (transparency).
- Classification: test ROC AUC, PR AUC, log loss; ROC and PR curves; confusion matrix at 0.5 (updated after step 09); a calibration plot (10 bins).
- Regression: test RMSE, MAE, R²; predicted vs actual scatter; residuals vs fitted; residual histogram.
- Compare CV and test: "CV AUC 0.83 → test AUC 0.82: performance held up, no sign of overfitting." Flag a drop larger than 0.05 AUC (or 15% RMSE).
- Complete when the test has been run.

### 09 Decide: the finance decision layer
**Classification (binary):**
- Inputs in business terms:
  - "Average loss when an approved customer defaults ($)" (default 5,000)
  - "Average profit from a good customer you approve ($)", which is also the cost of wrongly rejecting a good customer (default 1,000)
- Compute the **expected cost per applicant across cutoffs 0.01 to 0.99** using the **out-of-fold training predictions** (not the test set, as in Lab 4: choose the cutoff on training/validation data). Cost = FN × loss + FP × lost profit, where "positive" = default. Plot cost vs cutoff with the minimum marked. Also show the naive 0.5 cutoff for comparison.
- A slider to override the cutoff, with a live update of: confusion matrix, approval rate, % of defaulters caught (recall), % of approved customers who default (bad rate among approved), and expected cost per 1,000 applicants.
- Then show the same metrics **on the test set at the chosen cutoff** (read-only, it is just a report).
- **Risk bands:** Low (< cutoff/2), Medium (cutoff/2 to cutoff), High (≥ cutoff), with the share of customers and the observed default rate per band.
- Insight sentence: "At a cutoff of 0.27 you would approve 71% of applicants, catch 78% of future defaulters, and save about $412 per applicant compared with approving everyone."

**Regression:** a prediction interval from the test residuals (±1.96 × residual SD), and "how far off are we typically" in dollars.

**Clustering:** a per-segment action table (e.g. which segment to target with a credit-card offer), with editable action notes.

- Complete when the cutoff (or the segment actions) is confirmed.

### 10 Predict new customers
- Before scoring: **refit the chosen pipeline (best params) on ALL labeled data** (train + test) and say why ("more data → a better final model; its performance estimate is the test result from step 8").
- Mode A, **single applicant form:** inputs generated automatically from the selected predictors (number inputs with training min/median/max hints, selectboxes for categories), prefilled with medians and modes.
  - Output: a gauge of the default probability, the decision at the chosen cutoff (*"Flag for manual review"* / *"Low risk"*, never "Approve" or "Deny"), the risk band, and the **top 5 drivers** (section 7.10) shown as a horizontal bar chart in plain language.
- Mode B, **batch CSV upload:** validate the columns (list the missing ones and block; ignore extra ones with a notice), score all rows, and show a table with the probability, the band and the flag, plus summary KPIs (# flagged, average risk). Download as CSV.
- Clustering: assign new customers to segments.
- Regression: predicted value plus the interval.
- A disclaimer on every output.

### 11 Report
- An auto-generated summary: data, problem, preprocessing, models tried (leaderboard), chosen model and why, test performance, cutoff and its business impact, top drivers, limitations (sample size, possible bias, the data is historical, correlation is not causation), and next steps.
- An optional "Write executive summary with AI" (LLM) section, with a template fallback.
- Downloads: **HTML report** (self-contained with the plotly figures), **model card** (Markdown), **predictions CSV**, **the trained pipeline** (`joblib`).

## 7. Analytics rules (non-negotiable)

1. Split train/test **before** any fitted preprocessing. All imputation, encoding and scaling live inside an sklearn `Pipeline` / `ColumnTransformer`.
2. Hyperparameters are chosen **only** by cross-validation on the training set.
3. Model selection uses CV results. The **test set is touched once**, for the chosen model only.
4. The cutoff is chosen on **out-of-fold training predictions**, never on the test set.
5. The final model for prediction is **refit on all labeled data** with the chosen hyperparameters.
6. Positive class = the event the user wants to catch (default). Recall, precision and the costs are defined relative to it.
7. Class imbalance: primary metric ROC AUC, also report PR AUC. Offer `class_weight="balanced"` as an option for logistic regression, trees and RF (off by default, explained).
8. Every reported number states whether it is **CV (training)** or **test**.
9. Interpretation: odds ratios for logistic, coefficients for linear, impurity + permutation importance for trees and ensembles, permutation importance for KNN and MLP.
10. **Per-case drivers (model-agnostic):** for one applicant, replace each feature in turn with its training median (numeric) or mode (categorical), re-predict, and rank the features by how much the probability changes. Show the direction ("raises risk" / "lowers risk"). Cheap, works for every model, easy to explain.

## 8. Model registry (`src/models.py`)

Each entry has: `key, label, task, estimator factory, needs_scaling, quick_grid, full_grid, interpretability, description, good_for, watch_out, availability_rule(df, target_info) -> (bool, reason)`.

**Classification**
| Model | Grid (full) | Notes |
|---|---|---|
| Logistic regression | none (baseline), `max_iter=1000` | odds ratios via statsmodels |
| Ridge logistic (L2) | `C`: logspace(-3, 2, 12) | scaled |
| Lasso logistic (L1) | `C`: logspace(-3, 2, 12), `solver="saga"` | shows dropped variables |
| Elastic-net logistic | `C`: logspace(-3,2,8), `l1_ratio`: [0.2, 0.5, 0.8], saga | |
| KNN | `n_neighbors`: 3…41 odd, `weights`: uniform/distance | scaled; unavailable if > 20k rows |
| CART (pruned) | `ccp_alpha` from the pruning path (≤ 25 values), `min_samples_leaf` [1, 5, 20] | tree plot |
| Random Forest | `n_estimators` [300], `max_features` ["sqrt", 0.3, 0.5], `min_samples_leaf` [1, 5, 20] | |
| Gradient Boosting | `n_estimators` [100, 300], `learning_rate` [0.05, 0.1], `max_depth` [2, 3] | `GradientBoostingClassifier`, as in Lab 6 |
| Neural network (MLP) | `hidden_layer_sizes` [(16,), (32, 16)], `alpha` [1e-4, 1e-2], `early_stopping=True` | scaled; unavailable if < 1,000 rows |

**Regression:** Linear regression (OLS via statsmodels for the summary), Ridge (`alpha` logspace(-3, 3, 13)), Lasso (`alpha` logspace(-3, 1, 12)), CART regression (`ccp_alpha` path), Random Forest regression, Gradient Boosting regression, KNN regression. Optional: stepwise selection by AIC/BIC (statsmodels) as an "Explainable linear" variant.

**Clustering:** K-Means (`n_init=10`, k 2 to 10), using numeric features plus one-hot categoricals, all scaled.

Quick grids are about one third of the full grids.

## 9. AI assistant (`src/assistant.py`)

- The OpenAI Python SDK, key from `st.secrets["OPENAI_API_KEY"]`, model from `st.secrets.get("OPENAI_MODEL")` (configurable, no hard-coded model name beyond a default constant in one place).
- **Context, never raw rows:** only the schema, aggregate statistics, the current step, the problem definition, the leaderboard, the chosen model, the test metrics, the cutoff and the costs. **Never send individual customer records to the API** (privacy). State this in the UI.
- **Tool calling** with read-only functions that return JSON from the `WorkflowState`: `get_dataset_summary()`, `get_column_profile(col)`, `get_problem_definition()`, `get_leaderboard()`, `get_chosen_model_details()`, `get_test_results()`, `get_cutoff_analysis()`, `explain_metric(name)`.
- System prompt rules: a friendly finance-analytics tutor; answer using only numbers from the tools; say "I don't have that yet, complete step X first" instead of guessing; never give an approve/deny decision on a real person; keep answers under 150 words unless asked; end with a suggested next action.
- UI: a sidebar expander chat on every page (history kept in state), plus "✨ Explain this" buttons on the key outputs (EDA findings, leaderboard, test results, cutoff), which send a prepared question.
- **Offline fallback** when there is no key or the API fails: template explanations from a dict keyed by step and metric, filled in with the actual numbers. Show a small badge: "AI: online / offline mode".

## 10. Sample data (`sample_data/`)
- `customer_loans.csv`: copied from the course dataset CustomerData.csv (5,000 customers, 59 columns, target `LoanDefault` Yes/No, about 23% default). It contains `CustomerID` (ID trap), sensitive columns (`Gender`, `Age`, `MaritalStatus`, `PoliticalPartyMem`: fairness check demo), irrelevant columns (pets, car brand: variable-selection demo) and some missing values (imputation demo). **This is the main demo dataset.**
- `new_applicants.csv`: 10 realistic rows with the same predictors and no target. Create them by sampling and perturbing rows that are not in the demo split, and drop `LoanDefault`.
- `bank_marketing.csv`: the UCI Bank Marketing subset (4,521 rows, `;`-separated, target `y`, about 11.5% yes). It contains `duration`, a known leakage variable, so the leakage check must flag it.
- `housing_prices.csv`: 420 homes, target `sale_price` (regression and property valuation demo). `home_id` is an ID trap.
- `sample_data/README.md`: the source, a data dictionary and the intended use for each file.

I will copy the raw files into `sample_data/` myself if you can't reach them. Tell me which ones you need.

## 11. Quality: tests, docs, deployment
**Tests (`pytest`), at a minimum:**
- Reading `;` CSVs with decimal commas, and Excel
- ID / constant / leakage / fairness detection on the sample datasets (`duration` flagged, `CustomerID` flagged, `Gender` flagged)
- Problem-type detection and model availability rules
- The pipeline is fitted on train only (assert that the scaler mean equals the training mean, not the full-data mean)
- The test set is evaluated only once (state flag), and invalidation clears downstream state
- Cost-curve math on a hand-computed toy example
- Prediction rejects missing columns and handles unseen categories
- A smoke test with `streamlit.testing.v1.AppTest`: run the demo workflow end to end with Quick mode and 2 models

**README.md** (for the professor): a one-paragraph pitch, the deployed app link, a screenshot or GIF, the workflow diagram, **"Try it in 3 minutes" with the sample data step by step**, the models and when each is used, the analytics safeguards (section 7, in plain language), the AI assistant and privacy, local setup (`pip install -r requirements.txt`, `streamlit run app.py`, the secrets template), the project structure, the team (Srijana Poudel, Evelyn Bui, Julia Lüttmer), the limitations and the disclaimer.

**docs/demo_script.md:** an 8-minute demo story on `customer_loans.csv` (credit risk manager persona), what to click at each step, the numbers to point out, and 8 likely professor questions with answers: why AUC over accuracy, why stratified CV, why the test set is used once, how CART was pruned, what the 1-SE rule is, why the cutoff isn't 0.5, how odds ratios are read, why the final model is refit on all data.

**Deployment:** pinned `requirements.txt`, `.streamlit/config.toml`, `.streamlit/secrets.toml.example`, verified from a fresh venv. Write instructions for Streamlit Community Cloud, including where to paste the secret.

## 12. Delivery phases (stop after each one for my review)

| Phase | Content | Done when |
|---|---|---|
| **0 Audit** | Read the repo, run the app and the tests, gap table (section 3) | I approve the plan |
| **1 Skeleton** | Architecture, `state.py` with gating and invalidation, `ui.py`, theme, sidebar stepper, home page, all pages present (locked/placeholder) | Navigation and locking work; screenshot |
| **2 Data** | Upload, Inspect, Explore, sample datasets | Demo data loads and all flags appear; tests pass |
| **3 Problem & Prepare** | Problem definition, availability table, leakage and fairness checks, split | `duration` and `Gender` get flagged; the split is stored |
| **4 Modeling** | Registry, Train & tune with visuals, Compare with the 1-SE recommendation, clustering | The demo trains 4 classifiers in < 60 s in Quick mode |
| **5 Test & Decide** | Single-use final test, cost-based cutoff, risk bands | The insight sentence shows real numbers |
| **6 Predict & Report** | Refit, single form + batch, drivers, HTML report, downloads | `new_applicants.csv` gets scored and the report downloads |
| **7 AI assistant** | Tools, context, fallback, "Explain this" buttons | Works with and without a key |
| **8 Polish & ship** | Visual polish pass (screenshot every page, fix inconsistencies), README, demo script, full test suite, deployment prep | All tests green; fresh-venv run OK |

**Priority if time is short:** Phases 1 to 6 on the classification path with the demo dataset come first. Regression and clustering may be simpler, but must not break.

## 13. Working rules for you (save as `AGENTS.md`)
- Work on my current branch. Small commits per phase with clear messages. Never commit to `main`, never commit secrets or private data.
- Before you say something works: run `pytest`, start the app, walk through the affected pages with the demo dataset, and show screenshots or describe exactly what you saw.
- Keep the UI logic in `app_pages/` and all the analytics in `src/` (pure functions that can be tested without Streamlit).
- If the spec is ambiguous or conflicts with existing code, ask; don't guess. If you deviate from the spec, say so and say why.
- After each phase, give me: what you built, the files changed, the test results, known issues, and what's next.
- Explain the ML decisions in plain words. I must be able to defend every choice in a Q&A.

**Start now with Phase 0.**
