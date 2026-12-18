# FinSight — AI-Assisted Machine Learning for Financial Analysis

**BSAN 750 | Machine Learning Application Project**
**Built with:** Python, Streamlit, scikit-learn, pandas, Plotly and an OpenAI assistant

**Live application:** [Open FinSight](https://ku-machinelearning-app.streamlit.app/) — no login or API key needed
**Sample dataset:** [`sample_data/default_credit_clients_clean.csv`](sample_data/default_credit_clients_clean.csv) (30,000 credit-card customers)

## 1. Project overview

FinSight is an educational, browser-based machine learning application that helps business and financial analysts move from a spreadsheet to an evidence-based decision **without writing code**. It guides the user through **11 fixed steps**: upload and check the data, define the question, prepare the inputs, train and tune several models, choose one, set a decision cutoff, test it once on held-out data, predict new cases and download a report.

**Our learning objective:** demonstrate and explain the complete ML workflow, not merely produce a prediction. FinSight separates **machine learning**, which computes every prediction and metric with scikit-learn, from **generative AI**, which plans and explains. The AI never invents scores or trains models, and the user confirms every decision.

### Supported analyses

| Analysis | Example question | Output |
|---|---|---|
| **Classification (supervised)** | Which customers will miss their next payment? | Probabilities, cost-based cutoff, confusion matrix, ROC-AUC, accuracy, precision, recall, specificity, F1, log loss, ROC and precision–recall curves |
| **Regression (supervised)** | What number can we expect, e.g. a price or a rate? | Predictions with a typical range, RMSE, MAE, MSE, MAPE, R², actual-versus-predicted and error plots |
| **Clustering (unsupervised)** | Which customers are alike? | K-Means groups, elbow curve, silhouette score, group profiles |

## 2. How to test the app (about 5 minutes)

Our presentation and testing example is the public **[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)** dataset: 30,000 historical credit-card customers from Taiwan (2005). One row is one customer.

1. Download [`sample_data/default_credit_clients_clean.csv`](sample_data/default_credit_clients_clean.csv) (one header row, 25 columns, no missing values). The original [`default of credit card clients.xls`](<sample_data/default of credit card clients.xls>) works as well.
2. Open the [live app](https://ku-machinelearning-app.streamlit.app/) and click **Start with my data**.
3. Follow the steps below. Each page has a dark **"Your task"** bar at the top and one button at the bottom that leads to the next step. The sidebar shows your progress. The **"Need help?"** panel on the right is optional: you can ask the AI assistant questions in plain English at any step.

| Step | What to do | ML concept |
|---|---|---|
| **1 Upload** | Upload the CSV and click **Use this dataset**. | Reading the file, detecting the header row and column types. Expect 30,000 rows and 25 columns. |
| **2 Inspect** | Keep FinSight's recommendations (it excludes the `ID` reference code). Optional: click **Explain my columns** for an AI description of every column, shown with a caution note. | Data quality: missing values, repeated rows, codes and identifiers. |
| **3 Explore** | Look at `PAY_0`, `LIMIT_BAL`, **Compare by outcome**, **Correlations** and **Statistics**. | Distributions, class imbalance (22% defaults), correlation and multicollinearity. |
| **4 Define problem** | Type *"Which customers will default next month?"* and press Enter. Check the plan: **Predict a category**, target **`default payment next month`**, outcome to catch **`1`**. Confirm. | Supervised binary classification with historical labels. |
| **5 Prepare** | Keep the preselected inputs (FinSight leaves out `SEX`, `AGE` and `MARRIAGE` as sensitive attributes). Keep the **Random 80/20 split** and click **Create training split**, then confirm. | Split **before** any preprocessing; leakage and fairness checks. 24,000 training and 6,000 test rows, stratified. |
| **6 Train & tune** | Keep all models and **5 folds**, click **Train selected models** (about 1 minute). | Grid search with stratified 5-fold cross-validation on training data only. |
| **7 Compare & choose** | Read the recommendation (**Random forest**), switch **Compare the models by** to recall or F1, open **How it was tuned** (elbow curve for K-nearest neighbors) and **How it decides**. Confirm the model. | Several metrics per model, the one-standard-error rule, permutation importance, coefficients and tree rules. |
| **8 Decide cutoff** | Keep the costs (a missed default costs 5, a false alarm 1) and click **Find the cheapest cutoff**, then use it. | Cost-based threshold from out-of-fold training predictions, chosen **before** the test. |
| **9 Final test** | Click **Run final test once**. | The held-out test set is used exactly once: all metrics, confusion matrix, ROC and precision–recall curves. |
| **10 Predict new cases** | Click **Load an example from your data**, change `PAY_0` to `2` and click **Predict**. Or upload a list of customers. | The chosen model is refit on all labeled rows before it scores new cases. |
| **11 Report** | Read the summary and click **Download report**. | Results, decision rule, limits and next steps in plain language. |

**Expected result** (our run; numbers may differ slightly): FinSight recommends a random forest (cross-validated ROC-AUC 0.776). On the 6,000 unseen test customers the ROC-AUC is about 0.77. With a cutoff of about 17%, the model finds **941 of 1,327 defaults (71%)** with 1,480 false alarms, which is about **30% cheaper** than the usual 0.5 cutoff. Accuracy is about 69%, lower than the 78% of always predicting "no default", which shows why accuracy alone is misleading for a rare outcome. The strongest signal is `PAY_0`, a recent late payment.

### What the dataset columns mean

| Column(s) | Meaning |
|---|---|
| `LIMIT_BAL` | Credit limit |
| `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Demographic attributes (sex, marriage and age are left out of the model by default) |
| `PAY_0`, `PAY_2`–`PAY_6` | Repayment status in the last six months, newest first (`PAY_1` does not exist). 0 or below means on time; 1, 2, … means that many months late |
| `BILL_AMT1`–`BILL_AMT6` | Monthly bill amounts |
| `PAY_AMT1`–`PAY_AMT6` | Monthly amounts paid |
| `default payment next month` | **Outcome to predict:** 1 = default, 0 = no default |
| `ID` | Record identifier; not used as an input |

### Other ways to test

- The app does not depend on these column names. Any CSV, TSV or Excel file works, including regression (a numeric target) and clustering (no target).
- **Try with sample data** on the home page loads 48 synthetic rows. They show the upload and data checks; they are too small for meaningful modeling.
- For records over time (for example quarterly economic data), choose **Earlier dates for training, later dates for test** in step 5. Cross-validation then always learns from the past and checks on later records.

## 3. Machine-learning workflow and methodology

### A. Define the task and target

The user describes the goal in plain words. The AI assistant proposes the task, the target column and, for yes/no targets, the outcome to catch; Python validates the proposal, and the user can change and must confirm it. Without the AI, the same choices are made in the form.

- **Classification:** 2 to 10 categories; binary targets use ROC-AUC, multi-class targets balanced accuracy.
- **Regression:** a numeric target; RMSE.
- **Clustering:** no target; K-Means.

### B. Split first, then prepare

1. The test sample is reserved **before** anything is learned from the data: a stratified **random 80/20 split** (random state 42), or, for data ordered over time, **earlier dates for training and the latest 20% for testing**.
2. FinSight preselects the inputs and flags identifiers, possible leakage (columns that would not be known at decision time, or that are almost identical to the target) and sensitive attributes.
3. A scikit-learn **`Pipeline`** with a **`ColumnTransformer`** does the preprocessing: median imputation and standard scaling for numbers; most-frequent imputation and one-hot encoding for categories (rare categories grouped, unseen categories ignored). The pipeline is **fitted inside each cross-validation fold**, so no information leaks from the validation or test rows.

### C. Models, tuning and cross-validation

| Task | Models (each with a simple baseline for comparison) | Tuned settings |
|---|---|---|
| Classification | Logistic regression, pruned CART, K-nearest neighbors, random forest, gradient boosting | C; cost-complexity pruning; k; tree depth and leaf size; number of trees, learning rate and depth |
| Regression | Linear, Ridge and Lasso regression, pruned CART, K-nearest neighbors, random forest | alpha; pruning; k; tree depth and leaf size |
| Clustering | K-Means with 2 to 8 groups | number of groups |

- **GridSearchCV** with **3, 5 (default) or 10 folds**, on training data only: `StratifiedKFold` for classification, shuffled `KFold` for regression, and `TimeSeriesSplit` when the split is by date. Above 10,000 training rows, tuning uses a reproducible 10,000-row sample; the final fit uses all training rows.
- Every model is scored on several metrics in the same folds: ROC-AUC, accuracy, precision, recall, F1 and log loss (classification) or RMSE, MAE, MSE and R² (regression), each with its standard error.
- **Model choice:** the **one-standard-error rule** recommends the simplest model whose cross-validated score is within one standard error of the best. The user can compare by another metric and choose another model.
- **Interpretation:** permutation importance (training rows only), coefficients and odds ratios for linear models, the first levels of a decision tree as rules, and an **elbow curve** of the score against the tuned setting. A warning appears when a result is almost too good to be true, which usually means leakage.

### D. Decision cutoff, final test and prediction

- **Cutoff (binary only):** the user states what a missed case and a false alarm cost. FinSight picks the cheapest cutoff from **out-of-fold predictions on the training data**, before the test.
- **Final test:** the chosen model is refit on all training rows and evaluated **once** on the held-out test set. The test is then locked, so it cannot be used to change the model. Classification: ROC-AUC, accuracy, precision, recall (sensitivity), specificity, F1, balanced accuracy, average precision, log loss, Brier score, confusion matrices at the chosen cutoff and at 0.5, ROC and precision–recall curves. Regression: MAE, RMSE, MSE, MAPE, R² and the RMSE of always guessing the training average, plus actual-versus-predicted and error plots. Multi-class: precision, recall and F1 per category.
- **Prediction:** the model is **refit on all labeled rows** and scores one case (form) or a whole uploaded list (with a template and download). Regression predictions come with a typical error range.
- **Report:** a plain-language summary, the decision rule, the main factors, limits and next steps, downloadable as an HTML file.

## 4. AI assistant: what it does and does not do

- It **plans and explains**: it suggests the problem definition, which inputs to use, what stands out in the data and what the results mean, and answers questions in plain English.
- **Python calculates**: the assistant can only call validated tools (column summaries, quality checks, correlations, a restricted read-only SQL query). It sees **summaries only, never individual records or identifiers**, and every number in its answer is checked against the data.
- **The user decides**: proposals appear as cards that the user accepts or changes; nothing is applied automatically.
- The app works fully without the AI; every step has manual controls. Calls are limited per question and per session.

## 5. Run it locally

```bash
git clone https://github.com/jluettmer04/ML_APP.git
cd ML_APP
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

For the AI assistant, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your own `OPENAI_API_KEY` (never commit this file). Tests: `pip install -r requirements-dev.txt`, then `pytest`.

## 6. Source code organization

```text
app.py                  Streamlit application, theme and 11-step navigation
app_pages/              One page per step (Home, Upload … Report)

src/dataio.py           File reading, header detection, column types and validation
src/eda.py              Data quality checks and exploratory charts
src/problem.py          Problem definition and validation
src/preprocessing.py    Train/test split, input checks and preprocessing pipeline
src/models.py           Models and tuning grids
src/training.py         Cross-validation, tuning, metrics and model recommendation
src/explain.py          Coefficients, tree rules and tuning summaries
src/decision.py         Cost-based cutoff
src/evaluation.py       Single held-out final test and all test metrics
src/scoring.py          Refit on all data and predictions for new cases
src/report.py           Report and HTML export
src/agent.py            AI assistant (plans, checks numbers)
src/agent_ui.py         Help panel and proposal cards
src/columns_guide.py    AI column explanations
src/tools.py            Validated tools and read-only SQL for the assistant
src/state.py            Workflow and session state

sample_data/            Credit-card sample dataset and a small synthetic example
tests/                  Automated tests (pytest)
docs/                   Specification and design notes
```

## 7. Limitations and responsible use

- FinSight is a **classroom demonstration**, not a production credit-scoring or automated lending system. A person should make the final decision.
- Model results show **associations, not causes**. Leaving out sensitive columns does not remove every indirect effect, so fairness must be checked separately.
- Results from historical data may not hold when customers, markets or policies change. A random split describes the past; forecasting needs the date-based split.
- Uploads are limited to 200 MB, 100,000 rows and 500 columns. Data stays in the app's server memory for the session. Upload only public, synthetic or anonymized data.

## Dataset credits

- **Credit-card default dataset:** Yeh, I. C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licensed under CC BY 4.0. `default_credit_clients_clean.csv` is the same data saved as CSV with a single header row.
- **Synthetic example:** `sample_data/synthetic_finance.csv`, generated by `src/sample.py`; it contains no real people.
