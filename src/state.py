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
    number_orders: dict = field(default_factory=dict)
    _upload_cache: dict = field(default_factory=dict)
    _upload_columns: dict = field(default_factory=dict)
    _upload_source_key: Any = None
    _upload_summary: dict = field(default_factory=dict)
    source_revision: int = 0
    problem: Any = None
    selected_features: Any = None
    split_indices: Any = None
    preprocessing: Any = None
    trained_results: dict = field(default_factory=dict)
    train_settings: dict = field(default_factory=dict)
    compare_draft: str | None = None
    cutoff_settings: dict = field(default_factory=dict)
    cutoff_draft: Any = None
    chosen_model: Any = None
    test_result: Any = None
    test_used_keys: set = field(default_factory=set)
    decision_lock: str | None = None
    cutoff_result: Any = None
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
    prepare_draft: dict = field(default_factory=dict)
    prepare_findings: list = field(default_factory=list)
    class_tokens: dict = field(default_factory=dict)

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
            self._upload_cache = {}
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
        if index <= 3: self.prepare_draft = {}
        if index <= 4:
            self.prepare_findings = []
            self.class_tokens = {}
        fields = {
            "upload": ["raw_df", "typed_df", "column_types", "accepted_signature", "file_meta"],
            "define": ["problem"],
            "prepare": ["selected_features", "split_indices", "preprocessing"],
            "train": ["trained_results"], "compare": ["chosen_model", "compare_draft"],
            "test": ["test_result"], "cutoff": ["cutoff", "costs", "decision_lock", "cutoff_result", "cutoff_draft", "cutoff_settings"],
            "predict": ["final_pipeline", "predictions"], "report": ["report"],
        }
        for step in STEPS[index:]:
            for name in fields.get(step.key, []):
                setattr(self, name, {} if name in ("file_meta", "trained_results", "cutoff_settings") else None)

    def set_source(self, name, data):
        if self.source == {"name": name, "data": data}:
            return False
        self.invalidate_from("upload")
        self.source = {"name": name, "data": data}
        self.upload_options = ReadOptions()
        self.upload_schema = None
        self.date_orders = {}
        self.number_orders = {}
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
        self.number_orders = {}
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

    def upload_preview(self, frame):
        from src import dataio
        import pandas as pd
        source_key=(self.source_revision,self.upload_options)
        if self._upload_source_key!=source_key:
            self._upload_source_key=source_key;self._upload_columns={}
            self._upload_summary={'empty':frame.isna().sum().sum()/frame.size,'duplicates':int(frame.duplicated().sum()),'notes':dataio.quality_notes(frame),'ambiguous':[c for c in frame if dataio.decimal_ambiguous(frame[c])]}
        key=(source_key,self.upload_schema.to_json(),tuple(sorted(self.date_orders.items())),tuple(sorted(self.number_orders.items())))
        if self._upload_cache.get('key')!=key:
            errors=[];columns={};questions={}
            if self.upload_schema['Use as'].isin(['Ignore','Identifier']).all(): errors.append('Keep at least one column as Number, Category, Date or Text.')
            for _,row in self.upload_schema.iterrows():
                col=row['Column'];column_key=(row['Use as'],self.date_orders.get(col),self.number_orders.get(col))
                if self._upload_columns.get(col,{}).get('key')!=column_key:
                    schema=pd.DataFrame([row]);raw=frame[[col]]
                    issues=dataio.role_errors(raw,schema,self.upload_options.decimal,self.date_orders,self.number_orders,require_input=False)
                    typed=dataio.build_typed_frame(raw,schema,self.upload_options.decimal,self.date_orders,strict=False,number_orders=self.number_orders,checked_errors=issues)[col]
                    self._upload_columns[col]={'key':column_key,'value':(issues,typed,dataio.category_question(typed))}
                issues,typed,question=self._upload_columns[col]['value'];errors.extend(issues);columns[col]=typed
                if question:questions[col]=question
            self._upload_cache={'key':key,'value':(errors,pd.DataFrame(columns)),'summary':{**self._upload_summary,'questions':questions}}
        return self._upload_cache['value']

    def update_number_order(self,column,mark):
        if self.number_orders.get(column)==mark: return False
        self.invalidate_from('upload');self.number_orders[column]=mark;return True

    @property
    def reviewed_df(self):
        if self.typed_df is None: raise ValueError('Confirm a dataset before starting an analysis.')
        from src.eda import reviewed_frame
        frame=reviewed_frame(self.typed_df,self.inspect_decisions,self.duplicate_decision) if self.inspect_reviewed else self.typed_df
        ignored=self.column_types.loc[self.column_types['Use as']=='Ignore','Column'].tolist()
        return frame.drop(columns=ignored,errors='ignore') if ignored else frame

    @property
    def analysis_df(self):
        """Public analytics boundary: only training rows once a split is reserved."""
        frame=self.reviewed_df
        return frame.iloc[self.split_indices['train']] if self.split_indices is not None else frame

    def seed_inspect_defaults(self):
        if self.inspect_reviewed: return
        from src.eda import audit
        for issue in audit(self.reviewed_df,self.column_types):
            if issue['column'] is None:
                if 'duplicates' not in self.inspect_decisions:
                    self.duplicate_decision=issue['recommendation'];self.inspect_decisions['duplicates']=self.duplicate_decision
            elif issue['column'] not in self.inspect_decisions:
                self.inspect_decisions[issue['column']]=issue['recommendation']

    def decide_inspect(self, key, choice):
        old = self.duplicate_decision if key == 'duplicates' else self.inspect_decisions.get(key, 'Keep')
        if old == choice:
            return
        self.invalidate_from('inspect')
        if key == 'duplicates':
            self.duplicate_decision = choice
            self.inspect_decisions['duplicates'] = choice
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
        typed = build_typed_frame(frame, schema, decimal, self.date_orders, number_orders=self.number_orders)
        self.invalidate_from("upload")
        self.raw_df = frame.copy(deep=True)
        self.typed_df = typed
        self.upload_schema = schema.copy(deep=True)
        self.column_types = schema.copy(deep=True)
        self.accepted_signature = signature
        self.file_meta = {"name": self.source["name"], "rows": len(frame), "columns": len(frame.columns), "decimal": decimal}
        self.completed = ["upload"]

    def create_split(self,strategy='Random',date_column=None):
        if not self.is_unlocked('prepare') or not self.problem: raise ValueError('Confirm the problem first.')
        if self.split_indices is not None:
            expected='Clustering' if self.problem['task']=='Clustering' else strategy
            if self.split_indices['strategy']!=expected or self.split_indices['date_column']!=(date_column if expected=='Date' else None):
                raise ValueError('Explicitly reset preparation before changing a reserved split.')
            return
        from src.preprocessing import make_split,leakage_findings,preparation_recommendations,build_pipeline
        from src.tools import levels
        frame=self.reviewed_df
        tokens={c:levels(self,c) for c in frame}
        split=make_split(frame,self.problem,strategy,date_column,RANDOM_STATE)
        self.split_indices=split
        self.class_tokens=tokens
        self.prepare_findings=leakage_findings(self.analysis_df,self.problem,list(frame))
        choices={r['Column']:r['Use'] for r in preparation_recommendations(self)}
        choices.update(self.prepare_draft.get('choices',{}))
        for flag in self.prepare_findings: choices[flag['column']]=False
        self.prepare_draft.update(choices=choices,strategy=strategy,date_column=date_column)
        features=[c for c,use in choices.items() if use and c in frame and c!=self.problem.get('target')]
        self.preprocessing=build_pipeline(self.analysis_df,features,self.column_types) if features else None

    def confirm_preparation(self,features):
        if not self.is_unlocked('prepare') or self.split_indices is None: raise ValueError('Reserve the split before confirming preparation.')
        if (self.problem or {}).get('target') in features: raise ValueError('The target cannot be an input.')
        from src.preprocessing import build_pipeline
        pipeline=build_pipeline(self.analysis_df,features,self.column_types)
        if self.is_complete('prepare') and features==self.selected_features:return
        # Preserve the reserved split; only later modeling artifacts are invalidated.
        self.invalidate_from('train')
        self.selected_features=list(features);self.preprocessing=pipeline
        self.complete('prepare')

    def reopen_preparation(self):
        """Revise inputs while preserving the already reserved sample membership."""
        if self.split_indices is None: return
        self.invalidate_from('train')
        if 'prepare' in self.completed:self.completed.remove('prepare')
