"""The sole domain state object; widget keys are only transient UI state."""
from dataclasses import dataclass, field
from typing import Any
from src.workflow import STEPS

RANDOM_STATE = 42


@dataclass
class WorkflowState:
    completed: list[str] = field(default_factory=list)
    raw_df: Any = None
    file_meta: dict = field(default_factory=dict)
    column_types: Any = None
    source: dict | None = None
    accepted_signature: str | None = None
    problem: Any = None
    selected_features: Any = None
    split_indices: Any = None
    preprocessing: Any = None
    trained_results: dict = field(default_factory=dict)
    chosen_model: Any = None
    test_result: Any = None
    cutoff: Any = None
    costs: Any = None
    final_pipeline: Any = None
    predictions: Any = None
    report: Any = None
    chat_history: list = field(default_factory=list)

    def is_complete(self, key):
        return key in self.completed

    def is_unlocked(self, key):
        index = next(i for i, s in enumerate(STEPS) if s.key == key)
        return all(s.key in self.completed for s in STEPS[:index])

    def first_incomplete(self):
        return next((s.key for s in STEPS if s.key not in self.completed), "report")

    def invalidate_from(self, key):
        """Clear this step and all successors; retain only earlier artifacts."""
        index = next(i for i, s in enumerate(STEPS) if s.key == key)
        self.completed = [s.key for s in STEPS[:index] if s.key in self.completed]
        fields = {
            "upload": ["raw_df", "column_types", "accepted_signature", "file_meta"],
            "define": ["problem"],
            "prepare": ["selected_features", "split_indices", "preprocessing"],
            "train": ["trained_results"], "compare": ["chosen_model"],
            "test": ["test_result"], "cutoff": ["cutoff", "costs"],
            "predict": ["final_pipeline", "predictions"], "report": ["report"],
        }
        for step in STEPS[index:]:
            for name in fields.get(step.key, []):
                setattr(self, name, {} if name in ("file_meta", "trained_results") else None)

    def set_source(self, name, data):
        self.invalidate_from("upload")
        self.source = {"name": name, "data": data}
        self.chat_history = []

    def confirm_upload(self, frame, schema, signature, decimal):
        self.invalidate_from("upload")
        self.raw_df = frame.copy(deep=True)
        self.column_types = schema.copy(deep=True)
        self.accepted_signature = signature
        self.file_meta = {"name": self.source["name"], "rows": len(frame), "columns": len(frame.columns), "decimal": decimal}
        self.completed = ["upload"]
