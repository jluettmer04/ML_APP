"""Read-only agent tools: summary statistics with real category labels, plus local SQL.

Never returned to the model: rows, identifiers, free text, or groups with fewer than five records.
"""
import re
import threading
import numpy as np
import pandas as pd
from src.eda import audit, correlations, numeric_columns

MAX_LABELS = 20
MIN_GROUP = 5
MAX_SENT_ROWS = 50
MAX_PROFILE_COLUMNS = 120

READ_TOOLS = {
    'column_profile': ('Looking at one column', {'column': {'type': 'string'}}),
    'quality_findings': ('Checking data quality', {}),
    'correlations': ('Checking which numbers move together', {}),
    'compare_by_outcome': ('Comparing groups', {'outcome': {'type': 'string'}, 'column': {'type': 'string'}}),
    'preparation_plan': ('Reviewing the input columns', {}),
}
# Supplied with every question, so the model does not spend a call on them.
CONTEXT_TOOLS = {
    'dataset_profile': ('Reading the column summary', {}),
    'workflow_status': ('Checking the workflow step', {}),
}
SQL_TOOL = 'run_query'


def schema(name, description, properties):
    return dict(type='function', name=name, description=description, strict=True,
                parameters=dict(type='object', properties=properties, required=list(properties), additionalProperties=False))


def tool_schemas():
    tools = [schema(name, desc + '. Returns summary statistics only.', props) for name, (desc, props) in READ_TOOLS.items()]
    nullable = {'type': ['string', 'null']}
    tools.append(schema(SQL_TOOL, 'Run one DuckDB SELECT on the table named dataset and show the result to the user. Grouped or total results with at least five records per group are returned to you so you can explain them.', {
        'query': {'type': 'string'}, 'chart': {'type': 'string', 'enum': ['table', 'bar', 'line', 'scatter', 'histogram']}, 'x': nullable, 'y': nullable}))
    return tools


def frame_for(wf):
    return wf.analysis_df if wf.typed_df is not None else None


def roles(wf):
    return dict(zip(wf.column_types.Column, wf.column_types['Use as'])) if wf.column_types is not None else {}


def label_text(value):
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def levels(wf, column):
    """Internal class tokens; the rest of the app stores the chosen event as one of these."""
    f = frame_for(wf)
    if f is None or column not in f or roles(wf).get(column) == 'Identifier': return {}
    if wf.split_indices is not None and column in wf.class_tokens:
        return {k: v for k, v in wf.class_tokens[column].items() if f[column].eq(v).any()}
    counts = f[column].value_counts(dropna=True)
    if len(counts) > 10: return {}
    return {f'class_{i+1}': value for i, value in enumerate(counts.index)}


def event_token(wf, target, value):
    """Translate a label proposed by the model into the app's internal token."""
    mapping = levels(wf, target)
    if value in mapping: return value
    return next((t for t, v in mapping.items() if label_text(v).casefold() == str(value).casefold()), None)


def _shareable(wf, column):
    return roles(wf).get(column) not in ('Identifier', 'Ignore', 'Text')


def label_counts(wf, column):
    f = frame_for(wf)
    if not _shareable(wf, column) or pd.api.types.is_datetime64_any_dtype(f[column]): return []
    counts = f[column].value_counts(dropna=True)
    if not 1 <= len(counts) <= MAX_LABELS: return []
    total = int(counts.sum())
    out = [{'value': label_text(v), 'count': int(n), 'share': round(n / total, 4)} for v, n in counts.items() if n >= MIN_GROUP]
    rare = [int(n) for n in counts if n < MIN_GROUP]
    if rare: out.append({'value': 'rare values', 'count': sum(rare), 'share': round(sum(rare) / total, 4)})
    return out


def _number(value):
    return round(float(value), 4) if pd.notna(value) and np.isfinite(float(value)) else None


def column_profile(wf, column):
    f = frame_for(wf)
    if f is None or column not in f: raise ValueError('Unknown column')
    s = f[column]; role = roles(wf).get(column, 'Text')
    result = {'column': column, 'type': role, 'populated': int(s.notna().sum()), 'missing': int(s.isna().sum()), 'distinct': int(s.nunique())}
    if s.isna().any(): result['missing_share'] = round(float(s.isna().mean()), 4)
    if role in ('Identifier', 'Ignore'): return result
    labels = label_counts(wf, column)
    if labels: result['values'] = labels
    if column in numeric_columns(f) and s.notna().sum() >= MIN_GROUP:
        result.update(mean=_number(s.mean()), median=_number(s.median()), std=_number(s.std()), q25=_number(s.quantile(.25)), q75=_number(s.quantile(.75)))
    from src.dataio import category_question
    question = category_question(s) if role == 'Number' else None
    if question: result['type_question'] = question
    return result


def _compare(wf, f, outcome, column):
    groups = [g['value'] for g in label_counts(wf, outcome) if g['value'] != 'rare values']
    if not groups or not _shareable(wf, column): return {'available': False, 'reason': 'Choose an outcome with a small number of groups and a number or category to compare.'}
    labels = f[outcome].map(label_text, na_action='ignore')
    if column in numeric_columns(f):
        rows = []
        for g in groups:
            s = f.loc[(labels == g).fillna(False).astype(bool), column].dropna()
            if len(s) >= MIN_GROUP: rows.append({'group': g, 'records': len(s), 'mean': _number(s.mean()), 'median': _number(s.median())})
        return {'outcome': outcome, 'column': column, 'groups': rows}
    values = [v['value'] for v in label_counts(wf, column) if v['value'] != 'rare values']
    side = f[column].map(label_text, na_action='ignore'); rows = []
    for v in values:
        inside = labels[(side == v).fillna(False).astype(bool)].dropna()
        if len(inside) >= MIN_GROUP: rows.append({'value': v, 'records': len(inside), 'outcome_shares': {g: round(float((inside == g).mean()), 4) for g in groups}})
    return {'outcome': outcome, 'column': column, 'groups': rows}


def read_tool(wf, name, arguments):
    known = {**READ_TOOLS, **CONTEXT_TOOLS}
    if name not in known: raise ValueError('Unsupported read tool')
    if set(arguments) != set(known[name][1]) or any(not isinstance(v, str) for v in arguments.values()): raise ValueError('Invalid tool arguments')
    f = frame_for(wf)
    if name == 'workflow_status': return {'complete': list(wf.completed), 'next_step': wf.first_incomplete()}
    if f is None: return {'available': False, 'next_step': 'upload'}
    if name == 'preparation_plan':
        from src.preprocessing import preparation_recommendations, ordered_dates
        return {'inputs': preparation_recommendations(wf), 'analyst_choices': wf.prepare_draft.get('choices', {}), 'ordered_date_columns': ordered_dates(f, wf.column_types), 'data_scope': 'training only' if wf.split_indices is not None else 'before split; no automatic leakage measurements yet', 'leakage_findings': wf.prepare_findings if wf.split_indices is not None else []}
    if name == 'dataset_profile':
        columns = list(f)
        result = {'data_scope': 'training rows only' if wf.split_indices is not None else 'all rows', 'rows': len(f), 'column_count': len(columns), 'columns': [column_profile(wf, c) for c in columns[:MAX_PROFILE_COLUMNS]]}
        if len(columns) > MAX_PROFILE_COLUMNS: result['not_listed'] = columns[MAX_PROFILE_COLUMNS:]
        return result
    if name == 'column_profile': return column_profile(wf, arguments['column'])
    if name == 'quality_findings': return {'findings': audit(f, wf.column_types)}
    if name == 'correlations':
        usable = f[[c for c in f if roles(wf).get(c) not in ('Identifier', 'Ignore')]]
        _, pairs = correlations(usable)
        return {'pairs': [{'first': a, 'second': b, 'correlation': round(r, 3)} for a, b, r in pairs[:30]]}
    outcome, column = arguments['outcome'], arguments['column']
    if outcome not in f or column not in f: raise ValueError('Unknown column')
    return _compare(wf, f, outcome, column)


def reject_record_values(wf, question):
    """Block a question only when it contains an exact value from an Identifier column."""
    f = frame_for(wf)
    if f is None: return
    remaining = question.casefold()
    for col in sorted(map(str, f.columns), key=len, reverse=True): remaining = remaining.replace(col.casefold(), ' column ')
    words = {w.strip('.-') for w in re.findall(r'[\w@.+-]+', remaining)}
    # Short whole numbers are usually ages, days or amounts; treat them as an ID only right after an ID word.
    labelled = set(re.findall(r'(?:\bid|\bcustomer|\bclient|\baccount|\brecord|\bcolumn|#)\s*(?:no\.?|number|id|=|:|#)?\s*(\d+)\b', remaining))
    for col in f:
        if roles(wf).get(col) != 'Identifier': continue
        for value in f[col].dropna().unique():
            text = label_text(value).casefold()
            if text.isdigit() and len(text) < 5:
                hit = text in labelled
            else:
                hit = text in words or (len(text) >= 4 and not text.isalnum() and text in remaining)
            if hit: raise ValueError('Remove individual record values from the question before asking the agent.')


ALLOWED_SQL = set('''AND OR XOR NOT CASE IF COALESCE NULLIF CAST TRY_CAST GREATEST LEAST
AVG COUNT COUNT_IF SUM MIN MAX MEDIAN QUANTILE APPROX_QUANTILE PERCENTILE_CONT PERCENTILE_DISC MODE STDDEV STDDEV_SAMP STDDEV_POP
VARIANCE VARIANCE_POP CORR LOGICAL_OR LOGICAL_AND ROUND ABS FLOOR CEIL SIGN SQRT LN LOG EXP POWER MOD WIDTH_BUCKET
RANK DENSE_RANK ROW_NUMBER NTILE LAG LEAD FIRST_VALUE LAST_VALUE PERCENT_RANK CUME_DIST
DATE_TRUNC TIMESTAMP_TRUNC EXTRACT DATE DATEDIFF DATE_DIFF DATE_ADD DATE_SUB YEAR QUARTER MONTH WEEK DAY DAY_OF_WEEK DAYOFWEEK DAY_OF_MONTH DAY_OF_YEAR TIME_TO_STR TS_OR_DS_TO_DATE CURRENT_DATE
LOWER UPPER LENGTH TRIM SUBSTRING LEFT RIGHT REPLACE CONCAT D_PIPE CONTAINS STARTS_WITH ENDS_WITH REGEXP_LIKE SPLIT_PART STR_POSITION EXISTS'''.split())
ALLOWED_ANONYMOUS = {'DATE_PART', 'QUANTILE_CONT', 'QUANTILE_DISC'}


def validate_sql(sql):
    import sqlglot
    from sqlglot import exp
    if not isinstance(sql, str) or len(sql) > 12000: raise ValueError('Query is too large.')
    trees = sqlglot.parse(sql, read='duckdb')
    if len(trees) != 1 or not isinstance(trees[0], exp.Select): raise ValueError('Only a single SELECT is allowed.')
    root = trees[0]
    if root.find(exp.Into) or any(node.args.get('recursive') for node in root.find_all(exp.With)):
        raise ValueError('Recursive and output queries are not allowed.')
    for node in root.walk():
        if isinstance(node, (exp.DDL, exp.DML, exp.Command)): raise ValueError('Only reading is allowed.')
    aliases = {cte.alias for cte in root.find_all(exp.CTE)}
    if 'dataset' in aliases or not any(t.name == 'dataset' for t in root.find_all(exp.Table)):
        raise ValueError('The SELECT must read the in-memory dataset.')
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.name not in {'dataset'} | aliases or table.db or table.catalog:
            raise ValueError('Only the in-memory dataset table may be read.')
    for function in root.find_all(exp.Func):
        name = function.name.upper() if isinstance(function, exp.Anonymous) else function.sql_name().upper()
        if name not in (ALLOWED_ANONYMOUS if isinstance(function, exp.Anonymous) else ALLOWED_SQL):
            raise ValueError(f'The SQL function {name} is not permitted.')
    return root.sql(dialect='duckdb')


def _with_group_size(wf, sql):
    """Return the query plus a group-size column when its result may be explained by the model, else None."""
    import sqlglot
    from sqlglot import exp
    root = sqlglot.parse_one(sql, read='duckdb')
    if any(root.find(kind) for kind in (exp.CTE, exp.Subquery, exp.Window, exp.Join, exp.Distinct, exp.Star)) and not _only_count_star(root):
        return None
    if root.args.get('qualify') or any(n is not root for n in root.find_all(exp.Select)): return None
    blocked = {c.casefold() for c, r in roles(wf).items() if r in ('Identifier', 'Ignore', 'Text')}
    if any(c.name.casefold() in blocked for c in root.find_all(exp.Column)): return None
    group = root.args.get('group')
    keys = {e.sql(dialect='duckdb') for e in group.expressions} if group else set()
    for i, item in enumerate(root.expressions, 1):
        body = item.unalias()
        if body.find(exp.AggFunc): continue
        if not ({body.sql(dialect='duckdb'), item.alias_or_name, f'"{item.alias_or_name}"', str(i)} & keys or (group and group.args.get('all'))): return None
    return root.select(exp.alias_(exp.Count(this=exp.Star()), '__group_size', quoted=True), dialect='duckdb').sql(dialect='duckdb')


def _only_count_star(root):
    from sqlglot import exp
    if any(root.find(kind) for kind in (exp.CTE, exp.Subquery, exp.Window, exp.Join, exp.Distinct)): return False
    return all(isinstance(s.parent, exp.Count) for s in root.find_all(exp.Star))


def run_sql(frame, sql, timeout=5, _validated=False):
    """Run one validated SELECT in a locked, in-memory DuckDB without file or network access."""
    import duckdb
    if not _validated: sql = validate_sql(sql)
    con = duckdb.connect(':memory:', config={'enable_external_access': False, 'autoload_known_extensions': False, 'autoinstall_known_extensions': False, 'python_enable_replacements': False, 'memory_limit': '256MB', 'threads': 2, 'max_temp_directory_size': '0B'})
    timed_out = threading.Event()
    def stop(): timed_out.set(); con.interrupt()
    timer = threading.Timer(timeout, stop)
    try:
        view = frame.copy(deep=False)
        for c in view:
            if isinstance(view[c].dtype, pd.CategoricalDtype): view[c] = view[c].astype(object)
        con.register('dataset', view)
        con.execute('SET lock_configuration = true')
        statements = con.extract_statements(sql)
        if len(statements) != 1 or statements[0].type.name != 'SELECT': raise ValueError('Only SELECT is allowed')
        timer.start()
        cursor = con.execute(sql)
        values = cursor.fetchmany(1001); columns = [c[0] for c in cursor.description]
    except Exception as exc:
        if timed_out.is_set(): raise ValueError('The query exceeded its time limit.') from None
        if isinstance(exc, ValueError): raise
        raise ValueError('The query could not run: ' + type(exc).__name__) from None
    finally:
        timer.cancel(); con.close()
    return pd.DataFrame(values[:1000], columns=columns), len(values) > 1000


def query_for_agent(wf, sql):
    """Run a query; return (table for the user, truncated, JSON-safe summary for the model)."""
    frame = frame_for(wf)
    clean = validate_sql(sql)
    sized = _with_group_size(wf, clean)
    if sized is not None:
        try:
            table, truncated = run_sql(frame, sized, _validated=True)
            small = int((table['__group_size'] < MIN_GROUP).sum())
            visible = table.loc[table['__group_size'] >= MIN_GROUP].rename(columns={'__group_size': 'records_in_group'})
            rows = [[_json_value(v) for v in row] for row in visible.head(MAX_SENT_ROWS).itertuples(index=False)]
            summary = {'columns': list(visible.columns), 'rows': rows, 'rows_not_listed': max(0, len(visible) - MAX_SENT_ROWS), 'small_groups_hidden_from_you': small}
            return table.drop(columns='__group_size'), truncated, summary
        except ValueError:
            pass
    table, truncated = run_sql(frame, clean, _validated=True)
    return table, truncated, {'shown_to_user': True, 'result_rows': len(table), 'note': 'The user sees this table. You cannot see it because it may contain individual records. For numbers you can explain, use one simple SELECT with GROUP BY and aggregates, no subqueries.'}


def _json_value(value):
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)): return None
    if isinstance(value, (bool, np.bool_)): return bool(value)
    if isinstance(value, (int, np.integer)): return int(value)
    try: return round(float(value), 4) if not isinstance(value, str) else value
    except (TypeError, ValueError): return str(value)
