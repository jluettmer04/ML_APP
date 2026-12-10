"""The sole domain state object; widget keys are only transient UI state."""
from dataclasses import dataclass, field, replace
from typing import Any
from src.workflow import STEPS
from src.dataio import ReadOptions, build_typed_frame

RANDOM_STATE = 42


@dataclass
class WorkflowState:
    completed: list[str] = field(default_factory=list)
    raw_df: Any = None
    typed_df: Any = None
    file_meta: dict = field(default_factory=dict)
    column_types: Any = None
    source: dict | None = None
    accepted_signature: str | None = None
    upload_options: ReadOptions = field(default_factory=ReadOptions)
    upload_schema: Any = None
    date_orders: dict = field(default_factory=dict)
    source_revision: int = 0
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
    inspect_decisions: dict = field(default_factory=dict)
    duplicate_decision: str = 'Keep'
    inspect_reviewed: bool = False
    explore_settings: dict = field(default_factory=dict)
    agent_calls: int = 0
    agent_answers: dict = field(default_factory=dict)
    agent_latest: dict = field(default_factory=dict)
    agent_rejected: set = field(default_factory=set)
    agent_accepted: set = field(default_factory=set)
    problem_goal: str = ''
    problem_draft: dict = field(default_factory=dict)
    agent_manual_sql: dict = field(default_factory=dict)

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
        if index == 0:
            self.inspect_decisions = {}
            self.duplicate_decision = 'Keep'
            self.inspect_reviewed = False
            self.agent_latest = {}
            self.agent_answers = {}
            self.agent_rejected = set()
            self.agent_accepted = set()
            self.problem_goal = ''
            self.problem_draft = {}
            self.agent_manual_sql = {}
        if index <= 1:
            self.explore_settings = {}
        if index <= 2:
            self.problem_draft = {}
        fields = {
            "upload": ["raw_df", "typed_df", "column_types", "accepted_signature", "file_meta"],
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
        if self.source == {"name": name, "data": data}:
            return False
        self.invalidate_from("upload")
        self.source = {"name": name, "data": data}
        self.upload_options = ReadOptions()
        self.upload_schema = None
        self.date_orders = {}
        self.source_revision += 1
        self.chat_history = []
        return True

    def update_upload_options(self, **changes):
        """Only explicit, genuinely different user choices invalidate work."""
        updated = replace(self.upload_options, **changes)
        if updated == self.upload_options:
            return False
        self.invalidate_from("upload")
        self.upload_options = updated
        self.upload_schema = None
        self.date_orders = {}
        return True

    def update_upload_schema(self, schema):
        if self.upload_schema is not None and self.upload_schema.equals(schema):
            return False
        self.invalidate_from("upload")
        self.upload_schema = schema.copy(deep=True)
        return True

    def update_date_order(self, column, order):
        if self.date_orders.get(column) == order:
            return False
        self.invalidate_from("upload")
        self.date_orders[column] = order
        return True

    @property
    def analysis_df(self):
        """All later analysis must obtain its data here, never from raw_df."""
        if self.typed_df is None:
            raise ValueError("Confirm a dataset before starting an analysis.")
        from src.eda import reviewed_frame
        return reviewed_frame(self.typed_df, self.inspect_decisions, self.duplicate_decision) if self.inspect_reviewed else self.typed_df

    def decide_inspect(self, key, choice):
        old = self.duplicate_decision if key == 'duplicates' else self.inspect_decisions.get(key, 'Keep')
        if old == choice:
            return
        self.invalidate_from('inspect')
        if key == 'duplicates':
            self.duplicate_decision = choice
        else:
            self.inspect_decisions[key] = choice
        self.inspect_reviewed = False

    def complete(self, key):
        if not self.is_unlocked(key):
            raise ValueError('Complete the previous steps first.')
        if key == 'inspect':
            from src.eda import reviewed_frame
            view = reviewed_frame(self.typed_df, self.inspect_decisions, self.duplicate_decision)
            if view.empty or not len(view.columns):
                raise ValueError('Keep at least one column and one row.')
            self.inspect_reviewed = True
        if key not in self.completed:
            self.completed.append(key)

    def set_goal(self, value):
        if value != self.problem_goal:
            self.invalidate_from('define')
            self.problem_goal = value
            self.problem_draft = {}

    def update_problem_draft(self, **changes):
        updated = {**self.problem_draft, **changes}
        if updated != self.problem_draft:
            self.invalidate_from('define')
            self.problem_draft = updated

    def confirm_problem(self, proposal):
        if not self.is_unlocked('define'):
            raise ValueError('Complete the earlier steps first.')
        from src.problem import validate_problem
        errors = validate_problem(self, proposal)
        if errors:
            raise ValueError(' '.join(errors))
        from src.tools import levels
        proposal={**proposal,'event_value':levels(self,proposal['target']).get(proposal.get('event')) if proposal.get('target') else None}
        if proposal != self.problem:
            self.invalidate_from('define')
            self.problem = dict(proposal)
        self.complete('define')

    def confirm_upload(self, frame, schema, signature, decimal):
        typed = build_typed_frame(frame, schema, decimal, self.date_orders)
        self.invalidate_from("upload")
        self.raw_df = frame.copy(deep=True)
        self.typed_df = typed
        self.upload_schema = schema.copy(deep=True)
        self.column_types = schema.copy(deep=True)
        self.accepted_signature = signature
        self.file_meta = {"name": self.source["name"], "rows": len(frame), "columns": len(frame.columns), "decimal": decimal}
        self.completed = ["upload"]
