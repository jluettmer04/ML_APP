# FinSight — AI-Assisted Machine Learning for Financial Analysis

**BSAN 750 | Machine Learning Application Project**  
**Built with:** Python, Streamlit, scikit-learn, pandas, Plotly, and optional OpenAI assistance

**Live application:** [Open FinSight](https://ku-machinelearning-app.streamlit.app/)  
**GitHub repository:** **[ADD THE FINAL TEAM REPOSITORY URL HERE]**

> **Submission check:** These links must lead to the **same version of FinSight**. This README describes the eight-step application in the uploaded `BSAN_750_Agent_Project-main` source code. Before submitting, verify that the deployed application matches these instructions, or update this README to match the version deployed.

## 1. Project overview

FinSight is an educational, browser-based machine learning application designed to help business and financial analysts move from a spreadsheet to evidence-based insights **without writing code**. Users upload a tabular dataset, inspect its variables, describe a business problem, choose predictors and a suitable model, train and evaluate it, and explore the results. An optional AI advisor explains methods and model outputs in beginner-friendly language.

**Our learning objective:** Demonstrate and explain the complete ML workflow—not merely generate a prediction. FinSight separates **machine learning**, which computes predictions and evaluation metrics using scikit-learn, from **generative AI**, which provides explanations and suggestions. The AI does not invent model scores or train models itself.

### Supported analyses

| Analysis | Example question | Output |
|---|---|---|
| **Classification (supervised)** | Which customers are more likely to miss a payment? | Predicted categories/probabilities, confusion matrix, precision, recall, F1, ROC-AUC |
| **Regression (supervised)** | Can we estimate a numerical financial outcome? | Predicted amounts, RMSE, MAE, R², actual-versus-predicted graph |
| **Clustering (unsupervised)** | Are there groups with similar financial behavior? | K-Means labels, silhouette score, cluster profiles, PCA visualization |

## 2. Presentation example: predict credit-card default vs. no default

Our **presentation and grader testing example** uses the public **[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)** dataset, which includes **30,000 historical credit-card account records**. This is one example of FinSight's classification workflow: **the app also supports regression and clustering with other suitable datasets**, as described above.

**Sample file:** [`data/default_of_credit_card_clients_original.xls`](data/default_of_credit_card_clients_original.xls)  
**Presentation question:** *Can we predict whether a customer will default on their next credit-card payment based on past payment and account information?*  
**Target column:** `default payment next month` (`1` = default; `0` = no default).

### Prepare the original UCI Excel file before upload

The original UCI `.xls` workbook includes an extra title row above the actual column headings. **For the uploaded eight-step version of FinSight, prepare a clean CSV first:**

1. Open `data/default_of_credit_card_clients_original.xls` in Excel and select the worksheet with customer records.
2. Delete only the extra top title row so that **the first row contains column names**, starting with `ID`, `LIMIT_BAL`, `SEX` and ending with `default payment next month`.
3. Save that sheet as **CSV UTF-8 (comma-delimited)**, for example `default_credit_clients_clean.csv`. Keep the 30,000 customer rows and all 25 columns.
4. Upload the cleaned CSV in FinSight. The app supports Excel files too, but this CSV preparation avoids the original workbook's header-format issue.

**Do not use `ID` as a predictor**, and do not include the target column among the predictors. For the classroom exercise, use historical account variables such as `LIMIT_BAL`, `PAY_0` through `PAY_6`, `BILL_AMT1`–`BILL_AMT6`, and `PAY_AMT1`–`PAY_AMT6`. Exclude demographic attributes from the default lending-related model and discuss their fairness implications separately.

### Step-by-step test of the deployed eight-step app

| App step | What to do | ML concept to explain |
|---|---|---|
| **1 — Upload data** | Upload the prepared `default_credit_clients_clean.csv`; click **Use this dataset**. | Verify approximately **30,000 observations** and **25 columns**. Each row is a historical customer record. |
| **2 — Explore data** | Inspect missing values; graph repayment status (`PAY_0`) or credit limit (`LIMIT_BAL`), and inspect the target-class counts. | Exploratory data analysis, feature distributions, class imbalance and data quality. |
| **3 — Define the problem** | Ask “Which customers are likely to default next month?”; select **Classification** and target **`default payment next month`**. | Supervised binary classification: known historical labels `1` and `0`. |
| **4 — Prepare variables** | Choose past repayment-status, credit-limit, bill and repayment columns. Remove `ID`, `SEX`, `AGE`, the target, and any feature not available at prediction time. | Feature selection, leakage prevention, median imputation, one-hot encoding and scaling within the pipeline. |
| **5 — Choose a model** | Select **Logistic Regression** first. | An interpretable benchmark for binary classification. |
| **6 — Train & tune** | Set the positive class to **`1`**, keep a **25% holdout** and **5-fold stratified CV**, then train. Optional: enable grid-search tuning. | Roughly **22,500 training / 7,500 test** rows, stratification, validation and hyperparameter tuning. |
| **7 — Results & comparison** | Inspect accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC and precision–recall curves. Change the probability cutoff. | False positives, missed defaults, class imbalance and threshold trade-offs. |
| **8 — AI advisor** | Ask, “Why is recall important for credit-card default?” or “Why might accuracy be misleading?” | Context-sensitive explanations; model predictions and scores are calculated by scikit-learn, not invented by AI. |

**Optional model comparison:** Return to Step 5, choose **Random Forest Classifier**, and run it using the same target, predictors and holdout fraction. Then use Step 7 to compare the trained models. In this uploaded eight-step version, models are **trained one at a time** and compared after compatible runs—not necessarily trained together with one button.

**Expected result:** The app should produce calculated evaluation metrics, a confusion matrix and plots. **Do not assume a specific accuracy or ROC-AUC**: results depend on the split, selected variables, model and tuning settings. The minority default class makes recall especially important; a model can achieve relatively high accuracy while missing many actual defaults.

### What the dataset columns mean

| Column(s) | Meaning |
|---|---|
| `LIMIT_BAL` | Amount of credit available |
| `PAY_0`, `PAY_2`–`PAY_6` | Previous monthly repayment status |
| `BILL_AMT1`–`BILL_AMT6` | Monthly bill statement amounts |
| `PAY_AMT1`–`PAY_AMT6` | Previous payment amounts |
| `default payment next month` | **Outcome to predict:** 1 = default, 0 = no default |
| `ID` | Record identifier; **do not use as an ML feature** |

The data are historical Taiwanese credit-card records. They are for a **classroom demonstration**, not a current lending model or an automatic credit approval system. The original dataset is attributed to I-Cheng Yeh via the UCI Machine Learning Repository; see the dataset credits below.

### Other supported demonstrations

The included [`data/macroeconomic_example_REAL.csv`](data/macroeconomic_example_REAL.csv), if copied from the original repository, is useful for upload, data inspection and exploratory charts. It is **not our main presentation dataset**.

**Time-series limitation:** The uploaded eight-step version uses random splitting and shuffled cross-validation for regression. Its macroeconomic evaluation should not be described as a valid future GDP forecast. A genuine forecasting setup needs chronological splitting, time-aware validation and predictors available at forecast time.

## 3. Machine-learning workflow and methodology

### A. Define the task and target

The problem type is selected from the business question:

- **Classification:** predict one of a limited number of categories; requires historical labels.
- **Regression:** predict a numerical value; requires a numerical target.
- **Clustering:** discover similarities without a predefined target.

FinSight uses **rule-based, keyword/column-name heuristics** to suggest the problem type and potential target. The user must verify these choices. Optional AI discussion can help explain the decisions; it does not automatically establish the correct model.

### B. Choose predictors and prepare data

The user reviews features and excludes identifiers and the target itself. The app flags some potential leakage and sensitive-feature issues, but these warnings are not a substitute for domain expertise.

For supervised models, a scikit-learn **`Pipeline`** with a **`ColumnTransformer`** performs preprocessing:

- Numerical missing values: median imputation.
- Categorical missing values: most-frequent imputation.
- Categorical encoding: one-hot encoding, with unknown categories handled at prediction time.
- Numerical standardization: enabled for linear and distance-based supervised methods that use it.

These steps are **fitted inside each training/CV fold** rather than on all data beforehand, reducing preprocessing leakage. For K-Means, the selected numerical inputs are imputed and standardized before clustering.

### C. Train/test split and cross-validation

For **supervised** tasks, FinSight uses `train_test_split` with a fixed seed (`750`). Classification uses **stratification**, which helps preserve class proportions; regression uses a random split. The default holdout fraction is **25%** (user adjustable from 15–40%).

Within the training portion, the app uses **3, 4 or 5 folds** (5 by default):

- **StratifiedKFold** for classification.
- **Shuffled KFold** for regression.

The training folds support cross-validation and optional hyperparameter tuning. The held-out test records are not used to fit the model or select tuned parameters. **This implementation is not time-series- or group-aware.**

### D. Models implemented

| Task | Implemented algorithms | Key concept |
|---|---|---|
| Classification | Logistic Regression | Linear decision function expressed as class probabilities |
| Classification | CART Classification Tree | Decision rules; tree depth controls flexibility |
| Classification | Random Forest Classifier | Ensemble of multiple randomized trees |
| Classification | Gradient Boosting Classifier | Trees added sequentially to improve the fit |
| Classification | K-Nearest Neighbors | Classification based on distances to nearby examples |
| Regression | Linear Regression | Ordinary least squares baseline |
| Regression | Ridge Regression | L2 regularization; shrinks coefficients |
| Regression | Lasso Regression | L1 regularization; can set coefficients to zero |
| Regression | CART Regression Tree | Rule-based numerical prediction |
| Regression | Random Forest Regressor | Ensemble-based numerical prediction |
| Clustering | K-Means | Finds K groups based on similarity |

A **simple baseline** is also calculated for context in supervised problems (majority-class accuracy for classification; training-mean RMSE for regression).

### E. Hyperparameter tuning and evaluation

In Step 6 the user may enable a small **GridSearchCV** search over model-dependent settings, using **training-only cross-validation**. Examples include regularization strength (`alpha` or `C`), number of neighbors (`k`), tree depth and boosting learning rate.

**Classification:** Accuracy, precision, recall, F1, ROC-AUC (when available), confusion matrix, ROC curve and precision–recall curve. The tuning objective implemented in this code is **weighted F1**, while ROC-AUC is displayed as an evaluation metric. Users can modify the binary probability cutoff on the results page and inspect false positives, false negatives and illustrative error costs.

**Regression:** RMSE, MAE, R², cross-validation RMSE and a simple baseline RMSE. RMSE penalizes large errors more strongly than MAE. R² can be negative on a test set if a model is worse than the evaluation-set mean benchmark.

**Clustering:** Silhouette score, within-cluster sum of squares, cluster counts and profiles. The app can compare **K = 2 through up to 8** (depending on dataset size) and display a 2D PCA view.

**Model comparison:** Step 7 can display previously trained, compatible models from the same session. This is an educational comparison; repeatedly choosing a winner based on the same holdout test outcomes can bias model selection. For rigorous model selection, use CV within training and reserve the test set for final reporting.

### F. Interpretation, limitations and business meaning

The app displays model-specific **coefficients or native tree feature importances**, where available. These indicate model dependence or association; they **do not establish causation**. Cluster descriptions are descriptive patterns, not verified customer categories or credit decisions.

Predictions, model scores, and charts reflect the data and settings actually used. They do not establish that a model will generalize to a different population or future period.

## 4. AI advisor: what it does and does not do

FinSight's sidebar chatbot is accessible from every page. Conversation history and basic analysis state are shared within the current Streamlit session. When a live OpenAI key is configured, the advisor receives **column-level profiles, selected settings, aggregate target counts and computed model summaries**, not the raw dataset rows. User-entered chat text is sent to the API provider.

Without an API key or when the service is unavailable, the app falls back to **rule-based educational guidance**, which is more limited. The chatbot **does not autonomously change model settings, create an arbitrary chart on request, or generate numerical model results** in this version; model calculations and plots come from the Python application.

For finance use, upload only public, synthetic or appropriately anonymized data. FinSight is a **classroom demonstration**, not a production credit scoring or automated lending system.

## 5. Run the application locally

You need Python **3.10 or later** (Python 3.11 recommended).

```bash
git clone YOUR_FINAL_GITHUB_REPOSITORY_URL
cd BSAN_750_Agent_Project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

If your repository directory has a different name, change the `cd` command accordingly. Streamlit normally opens the app at `http://localhost:8501`.

The OpenAI integration is **optional**. For a hosted deployment, configure the API key privately under **Streamlit Community Cloud → App settings → Secrets** (do not commit secrets to GitHub):

```toml
OPENAI_API_KEY = "YOUR_PRIVATE_API_KEY"
OPENAI_MODEL = "gpt-4o-mini"
```

With no API key, model training, visualizations, and built-in help still work.

To run the automated checks:

```bash
python -m pytest -q
```

The uploaded source contains tests in `tests/test_dataio.py` and `tests/test_models.py` covering CSV/Excel reading and multiple ML operations.

## 6. Deployment and grading verification

This project is designed to run on **Streamlit Community Cloud** using `app.py` as the entry point and `requirements.txt` as the dependency list.

Before submitting, complete every check:

- [ ] The **live Streamlit URL** above opens without signing in or displaying an exception.
- [ ] The **GitHub repository link** above points to the exact source version used by the live deployment.
- [ ] This README is at the repository root and describes the pages in the deployed app accurately.
- [ ] The UCI sample `.xls` is committed in `data/`; the README gives instructions for preparing its first header row as a CSV that can be uploaded.
- [ ] A different browser, private browsing window, or computer can upload the cleaned UCI CSV and complete Steps 1–7.
- [ ] At least one classification model trains successfully, metrics/plots display, and the report or prediction CSV downloads.
- [ ] The AI advisor either responds with live AI or clearly uses the built-in fallback; **the core ML workflow must work without an API key**.
- [ ] No private records, `.env` files, or API keys appear in the public repository.
- [ ] The deployed application remains available **until grading is complete**.

## 7. Source code organization

```text
app.py                 # Streamlit app and eight-step navigation
app_pages/              # Upload, explore, problem, prepare, models, train, results, advisor
src/dataio.py           # Read and profile CSV / XLS / XLSX
src/modeling.py         # scikit-learn models, pipelines, evaluation and clustering
src/chat.py             # Context-aware advisor and built-in fallback
src/state.py            # Shared Streamlit session state
src/report.py           # Markdown model report export
data/                    # Sample datasets and attribution
tests/                   # Data-input and model tests
docs/                    # Architecture guide and manual test plan
requirements.txt        # Python dependencies
```

## 8. Limitations and responsible use

- This educational app is not certified for lending, financial compliance, fairness, privacy, calibration or production security.
- Random splitting is not suitable for future forecasting or grouped/repeated observations without adapted validation.
- Predictor suggestions rely on simple rules; users must check data timing, identifiers, post-outcome information and sensitive attributes.
- The app supports uploads up to **30 MB**, **100,000 rows**, and **200 columns**; large datasets may run slowly.
- Scores from historical data may not generalize under data drift, changes in policy or a new population.
- AI availability depends on a separately configured service. The app does not send raw rows to OpenAI through the implemented advisor, but uploaded data remains in Streamlit server memory during the session.

## Dataset credits

- **Credit-card default presentation dataset:** Yeh, I. C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licensed under CC BY 4.0; credit the source when redistributing. The included `.xls` is the original public dataset.
- **Macroeconomic example:** `statsmodels.datasets.macrodata`, based on U.S. quarterly macroeconomic data distributed with Stata Press; included in the uploaded project.
