# FinSight

FinSight guides financial analysts through a complete machine learning analysis in plain language. **All 11 workflow steps are available**, from uploading a spreadsheet to scoring new cases and downloading a report. It supports classification, regression and clustering. The optional AI agent proposes and explains; tested Python functions calculate; the analyst confirms decisions.

## Run locally

Use Python 3.11. An OpenAI key is optional: the full workflow works manually.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit. To enable the agent, configure `OPENAI_API_KEY` and optionally `OPENAI_MODEL` in Streamlit secrets. Never commit credentials. The default model is defined once in `src/agent.py`.

For Streamlit Community Cloud, select this repository, the branch you want to deploy, `app.py`, and Python 3.11. Configure credentials in the deployment's secrets settings. A public deployment URL has not yet been added here.

## Try the app in 3 minutes

After starting the app, use the small generated sample to try the whole workflow without an API key:

1. **Upload:** choose **Try with sample data** on Home, review the preview, then select **Use this dataset**. The sample has 48 synthetic records and contains no real customers.
2. **Inspect and Explore:** review the preselected recommendations, confirm the review, look at a distribution, then continue to Define problem.
3. **Define problem:** enter “Predict whether a payment will be late.” Open **Change the plan yourself**, choose **Predict a category**, select `payment_status`, and choose `Late` as the outcome to catch. Confirm the problem. With a key, you can instead ask the agent to suggest the plan and review it.
4. **Prepare:** keep the suggested inputs. Choose **Random 80/20 split** for this quick demonstration, create the training split, then confirm preparation. In a real time-ordered analysis, consider the recommended date split instead.
5. **Train & tune:** select only **Logistic regression** for a fast run; the simple baseline is included automatically. Train, then continue to Compare.
6. **Compare:** review the CV scores and recommendation, select a model, and confirm it.
7. **Decide cutoff:** keep the example missed-event and false-alarm costs of **5** and **1**, calculate the training cost comparison, then fix the cutoff.
8. **Final test:** select **Run final test once**. Review the stored result before continuing to predictions.
9. **Predict:** choose **Load a customer from your data**, then **Predict**. Review the prediction and its main factors. The **Many customers** tab also accepts a file of new cases and offers a template and downloadable results.
10. **Report:** continue to Report and select **Download report**. The HTML opens in a browser and can be printed to PDF. The trained model and available batch predictions can also be downloaded.

The synthetic sample's payment outcome was generated independently of its inputs. It demonstrates the software, **not useful financial predictive performance**; a baseline recommendation or weak test result is expected. Use an appropriate real dataset and a clearly defined outcome for substantive analysis. The course datasets are not copied into this repository.

## All 11 workflow steps

| Step | Page | Available behavior |
|---|---|---|
| 1 | Upload | Read a spreadsheet, correct types and confirm the dataset. |
| 2 | Inspect | Review quality findings and accept or change recommended actions. |
| 3 | Explore | View distributions, associations, group comparisons and correlations. |
| 4 | Define problem | Confirm the task, target, event and possible leakage. |
| 5 | Prepare | Choose inputs, reserve the split and define an unfitted pipeline. |
| 6 | Train & tune | Compare models with training-only cross-validation, or fit candidate cluster counts. |
| 7 | Compare & choose | Review CV uncertainty, the recommendation and important factors; choose one model. |
| 8 | Decide cutoff | Fix a binary decision rule using out-of-fold training predictions and business costs. |
| 9 | Final test | Assess the fixed choice once on held-out rows. |
| 10 | Predict new customers | Score one case or a batch with the final refitted model. |
| 11 | Report | Review the analysis, limitations and next steps; download the report and model. |

The sidebar groups these steps into **Data, Model, Decide and Report**. Each step checks its prerequisites. Classification with more than two classes and regression skip the binary cutoff; clustering skips cutoff and supervised Final test, with an explanation.

## Data and preparation

- Upload CSV, TSV, XLS or XLSX files. Text encodings, separators, decimal marks, worksheets, header rows and empty-value markers are configurable. Short title rows can trigger a suggested header row.
- Blank and duplicate headers and empty trailing separators are repaired with notes. Populated cells are not silently discarded to make a broken row fit.
- Currency signs, grouping separators, percentages and common date formats are recognized. Ambiguous decimal or date interpretations require a choice. Small sets of whole numbers prompt a check for category codes.
- Source values remain separate from the confirmed typed table. Ignored columns are excluded from analysis. Inspect recommendations take effect only on confirmation; no missing values are filled there.
- Limits are 200 MB uploaded/expanded workbook, 100,000 rows and 500 columns. Large files may still exceed deployment memory. Parsing is temporarily cached for up to thirty minutes; Upload also caches typed columns and validation.
- Prepare excludes reference codes and sensitive fields by default, flags possible leakage, and asks whether an input would be known at decision time. The user can review the choices. Missing targets are removed before splitting.
- Labeled tasks use an 80/20 split with fixed random state 42, stratified for random classification splits. Time-ordered data recommends an earlier/later date split. Clustering reserves no supervised test sample.
- After reserving a split, exploratory views, agent read tools and SQL use training rows only. The final test is the gateway to held-out outcomes. Predict subsequently refits the fixed model on all labeled records while retaining the independent test result as its performance estimate.

## Models and analytical safeguards

Classification offers a baseline, logistic regression, pruned CART, K-nearest neighbors, random forest and gradient boosting. Regression offers a baseline, linear, ridge, lasso, CART, K-nearest neighbors and random forest. Every candidate includes the prepared preprocessing pipeline: training-median imputation and scaling for numbers, and most-frequent imputation plus one-hot encoding for categories. Nullable pandas values and unseen categories are supported.

Search uses training-only cross-validation with 5 folds by default (3 or 10 can be chosen) and at most eight settings per model. Above 10,000 training rows, tuning uses a reproducible sample. Binary outcomes use ROC AUC, multiple classes use balanced accuracy, and regression uses RMSE. Pruning candidates come from each fold's training-data pruning path; Lasso penalties scale with that fold's target. Preprocessing is fitted inside each fold. Failed models do not stop the remaining searches.

Compare shows mean CV scores and standard errors, recommends the simplest model within one standard error of the best, and provides training-only permutation importance. Correlations and importance describe associations, not causes. Tuning CV and cutoff estimates can be optimistic because settings were selected on the same training data.

**Model and cutoff are fixed before Final test.** The cost rule uses out-of-fold training predictions. Final test fits the chosen pipeline on all training rows and evaluates it on the reserved rows once. The session remembers consumed held-out splits, including after later artifacts are reset. Upstream edits show a warning before later work is discarded; navigation alone preserves decisions.

K-Means tries two through eight groups, with elbow and silhouette charts and group profiles. Grouping is exploratory and does not provide a supervised prediction-performance claim.

## Agent, privacy and reports

Agent requests are explicit, bounded and cached. The agent can explain model results and calculate grouped answers with validated read-only DuckDB SQL. External access, extension loading and Python variable replacement scans are disabled, with a query deadline. No model-written Python is executed.

Only schema and summary evidence is supplied to OpenAI. Aggregate category labels may be included; identifiers and free text are withheld, and groups smaller than five are suppressed from returned query evidence. Row-level SQL results remain local. Use public or anonymized data, and never paste customer records into the chat. Provider failures leave manual controls available. Credentials and local environments are ignored by Git.

Predict supports a single-case form, batch scoring, unknown categories, outcome-free input templates and CSV downloads. The final pipeline is refitted once and reused. Report combines the goal, model selection, decision rule, final results, main factors and limitations. HTML export works without AI; an executive summary is optional. Exported models are Python objects and should only be loaded from trusted sources.

Educational decision support only. FinSight does not automatically approve or deny customers. Deployment, real-world validation and an appropriate financial use case remain the practitioner's responsibility.

## Tests and project layout

```bash
pip install -r requirements-dev.txt
pytest -q
# Optional large-data checks, excluded by default:
pytest -m slow
```

Tests cover parsing and state, agent safeguards, training/test isolation, target-scale invariance, cutoff mathematics, single-use testing, new-case scoring and reports. The 45,000-row tests are marked slow.

```text
app.py                    Streamlit navigation and shared application shell
app_pages/                Home and all eleven workflow pages
src/dataio.py             file reading, inference and validation
src/state.py              durable workflow state and invalidation
src/preprocessing.py      split and preprocessing plans
src/models.py             bounded model registry and scale-aware estimators
src/training.py           cross-validation, model comparison and clustering
src/decision.py            training-only cutoff cost calculations
src/evaluation.py          single-use held-out assessment
src/scoring.py             final refit and new-case predictions
src/report.py              report content and exports
src/results_summary.py     JSON-safe aggregate results for the agent
src/agent.py, src/tools.py  tool-calling assistant and validated calculations
src/ui.py, src/agent_ui.py  shared presentation and assistant controls
sample_data/               synthetic example and provenance
```

`docs/REQUIREMENTS.md` takes precedence over `docs/SPEC.md`; explicit user instructions take precedence over both. Earlier design reviews in `docs/` describe historical releases rather than the current feature inventory.
