# FinSight working rules

- Follow docs/SPEC.md. The user's explicit task scope takes precedence. This release covers the skeleton and Upload only; later workflow steps stay placeholders.
- Work on a feature branch, never main. Never commit secrets or private data.
- Use one WorkflowState in st.session_state["wf"]. Guard every workflow page and invalidate all downstream artifacts after upstream edits.
- Keep UI logic in app_pages/ and shared components in src/ui.py. Keep analytics and file reading as testable functions in src/.
- Split data before fitted preprocessing. Tune and select models using training cross-validation. Use the test data once for the chosen model. Choose cutoffs from out-of-fold training predictions. Refit on all labeled data before scoring new cases.
- Infer schemas from values, with analyst confirmation. Never hard-code columns, targets or categories from examples.
- Explain results in plain language. Use Material icons, native Streamlit widgets and a calm banking style.
- Before claiming success, run pytest, start the app, click through the affected pages with generated data and inspect responsive screenshots.
- Report changes, validation, limitations and next steps. Stop for review at the agreed delivery boundary.
