# FinSight: Prompt Playbook for Claude Code

Copy these prompts one at a time, in order. Wait until each one is finished and you have checked the app before you send the next.
Replace anything in `[brackets]`.

**Deadlines:** demo on Thu 12/10/2026, submission on Thu 12/17/2026 (app link, GitHub link with a README, and a sample dataset with test instructions).

---

## 0. Setup (one time)

Open Claude Code **inside your cloned repo folder**, not in the course folder. Keep the repo out of iCloud, Dropbox and OneDrive (for example `~/projects/finsight`).

> Clone [https://github.com/...] into ~/projects, create the branch "jl/[my-task]", install the requirements and run the Streamlit app. Then read the whole repo and summarize: the pages in app_pages/, what src/ does, how state is shared between steps, which models exist, and which parts are stubs or broken. Don't change anything yet.

To let Claude reuse your course notebooks, also give the session access to `/Users/jlu/Documents/Uni/KU/BSAN 750 ML` (in the app: add the folder to the session).

## 1. The ground rules (send once; Claude saves it to CLAUDE.md)

> Write a CLAUDE.md for this repo with these rules, then follow them for the rest of the project:
> - FinSight is a Streamlit ML toolbox for **financial analysts with no ML background** (credit risk, loan default, customer segmentation, financial outcome prediction).
> - The workflow is fixed and gated. A step unlocks only when the step before it is done: Upload → Inspect → Explore → Define problem → Prepare → Train & tune → Compare & choose → Final test → Decide cutoff → Predict new customers → Report.
> - Correctness follows BSAN 750: split train/test **before** any preprocessing. All imputing, encoding and scaling sits inside an sklearn Pipeline fitted on the training data only. Tuning uses cross-validation on the training data only. The model is chosen on CV results. The test set is used **once**, for the chosen model. The final model is refit on all labeled data before it scores new cases.
> - Which models are offered depends on the data. A binary or categorical target means classification, a continuous numeric target means regression, and no target means clustering. Grey out any model that does not fit and say why.
> - Every result gets a plain-English "What this means for your decision" box in finance language (applicants, default risk, approvals, losses).
> - No secrets in git. The OpenAI key is read from st.secrets. The app must still work without a key, falling back to rule-based explanations.
> - Before you say something works: run the tests, start the app, click through it in the browser and show me screenshots.

## 2. Models: map them to what we did in class

> Read these course notebooks and use them as the reference for the methods, tuning grids and interpretations in src/modeling.py:
> - Exam1/Lab2_KMeans_KNN.ipynb: KNN (scaled, k tuned by CV) and K-Means (elbow + silhouette)
> - Exam2/Lab4_Logistic_Regression.ipynb: logistic regression, odds ratios, ROC/PR, **cost-based cutoff**, final test assessment
> - Exam3/Lab05_Model_Selection.ipynb: linear regression, stepwise AIC/BIC, Ridge/Lasso with CV over lambda
> - Exam3/HW 5/HW5_Part2-2.ipynb: Ridge/Lasso/Elastic-net logistic regression
> - Exam3/Trees/Lab06_Tree_Based_Models.ipynb: CART pruned with ccp_alpha, Random Forest, Gradient Boosting, feature importance
> - Exam3/HW6/HW6_Part2-2.ipynb: the full model comparison, including a small neural network (use sklearn MLP, not TensorFlow, so it deploys on Streamlit Cloud)
>
> First give me a table: model | problem type | hyperparameters tuned | how it is interpreted | which notebook it comes from. Then compare that table with what src/modeling.py already does and list the gaps. Wait for my OK before you change code.

## 3. Build or fix one step per prompt

Use this template for each step:

> Work on step [N: name] in app_pages/[file].py.
> **The user should be able to:** [...]
> **The analytics must be correct in these ways:** [...]
> **Done when:** [what I can click and see], tests pass, and you've shown me a screenshot with the sample data.

Filled-in examples:

**Train & tune**
> Work on the Train & tune step. The user picks which models to train (only the ones that fit the problem type), and every model has sensible default grids with an "advanced" expander to change them. Use stratified 5-fold CV on the training set for classification and K-fold for regression. Show a progress bar and the CV score ± std for each model. For CART, show the pruning path (ccp_alpha vs CV score). For Lasso, show which variables were dropped. Training must not touch the test set.

**Compare & choose the best**
> Build the Compare step: a leaderboard of all trained models ranked by CV metric (AUC for classification, RMSE for regression), plus overlaid ROC curves and a bar chart. Recommend a model with a reason (best CV score, or a simpler model within 1 std, as we did in class). The user confirms the choice with a button. Only after that does the Final test step unlock, and it evaluates **only** the chosen model on the test set and shows the confusion matrix, AUC, precision and recall.

**Decide cutoff (the finance part)**
> Add a Decide cutoff step for classification. The user enters the cost of a missed default (approving a customer who later defaults) and the cost of a rejected good customer. Compute the expected cost across cutoffs on the training/CV predictions, as in Lab 4 section 9, and suggest the cheapest cutoff. Show the confusion matrix and approval rate at that cutoff, with a sentence like "At this cutoff you approve 72% of applicants and catch 81% of defaulters."

**Predict a new case**
> Build Predict new customers. Two modes: (a) a form that is generated from the training columns, so an analyst can type in one applicant, and (b) a CSV upload for many applicants. Check the columns, refit the chosen pipeline on all labeled data, and output the probability of default, the decision at the chosen cutoff and the top drivers for that customer. Add a CSV download. State that this is decision support, not an automatic loan decision.

## 4. Make it look like a real product

> Make FinSight look like a polished fintech product, not a default Streamlit demo. Add a theme in .streamlit/config.toml (navy/teal finance palette), a progress stepper that shows done/current/locked steps, KPI metric cards, consistent Plotly charts with one color scheme, and empty states that tell the user what to do next. Remove raw dataframes where a chart or summary is clearer. Add a landing page with a "Try with sample data" button. Take screenshots of every page, critique them yourself, fix the worst 5 issues, then show me before/after.

## 5. AI assistant inside the app

> Finish the in-app assistant (src/chat.py). It gets a compact context: dataset summary, current step, problem type, trained models with their scores, chosen model and cutoff. It answers questions grounded in those numbers and never invents metrics. On each results page, add an "Explain this to me" button. Read the key with st.secrets["OPENAI_API_KEY"], and when there is no key, fall back to template explanations. Add .streamlit/secrets.toml to .gitignore.

## 6. Demo use case and sample data

> Set up the demo. Use Exam3/HW6/CustomerData.csv (5,000 customers, target LoanDefault) as the main sample dataset: copy it to sample_data/, drop or flag CustomerID, and check for leakage columns. Also create sample_data/new_applicants.csv (10 rows, no target) for the prediction step. Then run the whole workflow end to end yourself and write docs/demo_script.md: the 8-minute story, what to click, the numbers that appear, and 5 questions the professor might ask (why AUC, why this cutoff, why the test set is used once, what the RF importance means, how CART was pruned) with answers.

## 7. Quality, README, deploy

> Write tests for: the train/test split happening before preprocessing, the test set being used only once, model availability by target type, the prediction step rejecting missing columns, and the cutoff cost math. Run them.

> Write the README for the professor: what FinSight is, who it's for, a screenshot of the workflow, a step-by-step walkthrough with the sample data, the models and when each is used, how to run it locally, the deployed link, the team, and the limitations.

> Prepare for Streamlit Community Cloud: pin requirements.txt, check the app starts from a clean venv, and tell me exactly what to click on share.streamlit.io and where to paste the OpenAI key as a secret.

> Commit with a clear message, push my branch and open a pull request against main describing what changed.

---

## Prompting habits that pay off

- **One step per prompt.** "Build the whole app" gives you a shallow app.
- **State the rule, not just the feature.** "Tune on CV, use the test set once" produces correct analytics. "Add tuning" may not.
- **Point to your notebook.** "As in Lab06 section 4" keeps the methods identical to what the professor taught, and makes them easy for you to defend in the Q&A.
- **Ask for proof.** "Show me a screenshot with the sample data" or "run the tests".
- **Ask why.** "Explain why you chose 5-fold stratified CV." The grade is on *your* familiarity with the workflow.
- **Pull before you start, branch per task, PR to merge**, as in the team workflow guide.
