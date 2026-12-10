"""Workflow contracts. A rendered placeholder can never complete a step."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    group: str
    icon: str
    description: str
    outcome: str


STEPS = (
    Step("upload", "Upload", "Data", "upload_file", "Bring in a dataset and confirm how its columns should be read.", "A confirmed dataset and column types"),
    Step("inspect", "Inspect", "Data", "fact_check", "Check the quality of your data before you begin an analysis.", "A reviewed data quality checklist"),
    Step("explore", "Explore", "Data", "query_stats", "Discover patterns and relationships that may matter for your decision.", "An initial understanding of the data"),
    Step("define", "Define problem", "Model", "flag", "Choose the question you want your analysis to answer.", "A confirmed outcome to predict, or a grouping objective"),
    Step("prepare", "Prepare", "Model", "tune", "Set aside test data and agree on how to prepare your inputs.", "A split made before any preprocessing"),
    Step("train", "Train & tune", "Model", "model_training", "Find suitable models using repeated checks on the training data.", "Models assessed using cross-validation"),
    Step("compare", "Compare & choose", "Model", "compare_arrows", "Compare validation results and choose one model to take forward.", "One model selected without using the test data"),
    Step("cutoff", "Decide cutoff", "Decide", "balance", "Balance the cost of missed outcomes against unnecessary interventions.", "A decision cutoff based on validation predictions, when applicable"),
    Step("test", "Final test", "Decide", "verified", "Assess your chosen model once on the data held aside.", "A final assessment of the chosen model"),
    Step("predict", "Predict new customers", "Decide", "person_search", "Apply your chosen approach to new cases and review the results.", "Predictions for new cases with decision context"),
    Step("report", "Report", "Report", "description", "Bring your findings, assumptions and limitations into one report.", "A reviewable record of your analysis"),
)
BY_KEY = {step.key: step for step in STEPS}
