# FinSight working rules

- Follow docs/REQUIREMENTS.md before docs/SPEC.md and check it at every phase end. The user's explicit task scope takes precedence. The current release covers Upload, Inspect, Explore, the agent, Define, Prepare, Train, Compare, Cutoff and Final test; Predict and Report stay placeholders.
- Work on a feature branch, never main. Never commit secrets or private data.
- Use one WorkflowState in st.session_state["wf"]. Guard every workflow page and invalidate all downstream artifacts after upstream edits.
- Store every page's durable settings and draft choices in WorkflowState. Restore transient widgets from that object after navigation. Rendering or restoring a page must never invalidate work; compare values and invalidate only for an actual user change. Render the sidebar from the latest state in the same run.
- Keep raw_df as the source-value record. All later analysis must use wf.analysis_df (the confirmed typed_df). Never guess ambiguous date order or silently coerce invalid values to missing.
- Keep UI logic in app_pages/ and shared components in src/ui.py. Keep analytics and file reading as testable functions in src/.
- Split data before fitted preprocessing. Tune and select models using training cross-validation. Use the test data once for the chosen model. Choose cutoffs from out-of-fold training predictions. Refit on all labeled data before scoring new cases.
- Infer schemas from values, with analyst confirmation. Never hard-code columns, targets or categories from examples.
- Explain results in plain language. Use Material icons, native Streamlit widgets and a calm banking style.
- Before claiming success, run pytest, start the app, click through the affected pages with generated data and inspect responsive screenshots.
- Report changes, validation, limitations and next steps. Stop for review at the agreed delivery boundary.

- FAST MODE is the standing user preference: skip polish, benchmarks, proof apps, review documents, galleries and screenshots. Use one quick browser check per page. Write new tests only for ML correctness, run affected tests while developing, and run the full default suite once before each commit. Mark 45,000-row tests slow and skip them by default.
