"""Predictions for new cases: refit on all labeled rows, score, and explain each case."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
from src.state import RANDOM_STATE

UNKNOWN = 'Unknown'


def kind(wf):
    if wf.problem['task'] != 'Classification': return wf.problem['task'].lower()
    return 'binary' if wf.trained_results[wf.chosen_model].get('metric') == 'ROC AUC' else 'multiclass'


def label(value):
    if isinstance(value, (float, np.floating)) and float(value).is_integer(): return str(int(value))
    return str(value)


def labeled_rows(wf):
    """Training and test rows together. Allowed only after the single final test."""
    rows = sorted(list(wf.split_indices['train']) + list(wf.split_indices['test']))
    return wf.reviewed_df.iloc[rows]


def prepare_final_model(wf):
    """Same model and settings, refitted on every labeled row. Cached until an earlier step changes."""
    if not wf.is_unlocked('predict') or (wf.test_result or {}).get('failed'): raise ValueError('Finish the final test before predicting new cases.')
    if isinstance(wf.predictions, dict) and wf.predictions.get('model') == wf.chosen_model: return wf.predictions
    record = wf.trained_results[wf.chosen_model]; what = kind(wf); frame = labeled_rows(wf); X = frame[wf.selected_features]
    result = {'model': wf.chosen_model, 'kind': what, 'rows': len(X), 'classes': None, 'interval': None, 'single': None, 'batch': None, 'typical': typical_case(X)}
    if what == 'clustering':
        result['pipeline'] = record['pipeline']   # already fitted on all rows
    else:
        target = frame[wf.problem['target']]; pipeline = clone(record['pipeline'])
        if what == 'regression': y = target.to_numpy(dtype=float)
        elif what == 'binary': y = target.eq(wf.problem['event_value']).fillna(False).to_numpy(dtype=int)
        else:
            y, classes = pd.factorize(target, sort=False); result['classes'] = list(classes)
        result['pipeline'] = pipeline.fit(X, y)
        if what == 'regression':
            folds = min(5, len(y))
            error = y - cross_val_predict(clone(pipeline), X, y, cv=_folds(folds))
            result['interval'] = [float(np.quantile(error, .1)), float(np.quantile(error, .9))]
    wf.final_pipeline = result['pipeline']; wf.predictions = result
    return result


def _folds(n):
    from sklearn.model_selection import KFold
    return KFold(n_splits=n, shuffle=True, random_state=RANDOM_STATE)


def typical_case(X):
    values = {}
    for c in X:
        s = X[c].dropna()
        if s.empty: values[c] = None
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s): values[c] = float(s.median())
        elif pd.api.types.is_datetime64_any_dtype(s): values[c] = s.sort_values().iloc[len(s) // 2]
        else: values[c] = s.value_counts().index[0]
    return values


def case_frame(wf, values):
    """One row with the same column types as the training table."""
    data = {}
    for c in wf.selected_features:
        dtype = wf.reviewed_df[c].dtype; value = values.get(c)
        value = None if value is None or value is pd.NaT else value
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype): data[c] = pd.array([value], dtype='Float64')
        elif pd.api.types.is_datetime64_any_dtype(dtype): data[c] = pd.to_datetime(pd.Series([value])).to_numpy()
        else: data[c] = pd.Series([value], dtype=object)
    return pd.DataFrame(data)


def score(model, X):
    """Probability of the event, predicted value, or group number, depending on the task."""
    pipeline, what = model['pipeline'], model['kind']
    if what == 'binary': return pipeline.predict_proba(X)[:, 1]
    if what == 'regression': return np.asarray(pipeline.predict(X), dtype=float)
    if what == 'clustering': return pipeline.predict(X) + 1
    return pipeline.predict_proba(X)


def band(probability, cutoff):
    if probability >= cutoff: return 'High'
    return 'Close to the cutoff' if probability >= .75 * cutoff else 'Low'


def table(wf, model, X):
    """One result row per case, in plain words."""
    scores = score(model, X); what = model['kind']
    if what == 'binary':
        cutoff = float(wf.cutoff)
        return pd.DataFrame({'Probability': scores, 'Decision': np.where(scores >= cutoff, 'Flag for review', 'No flag'), 'Risk level': [band(p, cutoff) for p in scores]}, index=X.index)
    if what == 'regression':
        low, high = model['interval']
        return pd.DataFrame({'Prediction': scores, 'Likely from': scores + low, 'Likely to': scores + high}, index=X.index)
    if what == 'clustering': return pd.DataFrame({'Group': scores}, index=X.index)
    best = scores.argmax(axis=1)
    return pd.DataFrame({'Prediction': [label(model['classes'][model['pipeline'].classes_[i]]) for i in best], 'Probability': scores.max(axis=1)}, index=X.index)


def drivers(wf, model, X, top=5):
    """Replace one input at a time with its typical value and see how far the prediction moves."""
    what = model['kind']
    if what == 'clustering': return []
    typical = model['typical']; variants = [X]
    for c in X:
        changed = X.copy(); changed[c] = case_frame(wf, {**{k: X[k].iloc[0] if pd.notna(X[k].iloc[0]) else None for k in X}, c: typical[c]})[c].to_numpy() if not pd.api.types.is_numeric_dtype(X[c]) else pd.array([typical[c]], dtype='Float64')
        variants.append(changed)
    scores = score(model, pd.concat(variants, ignore_index=True))
    if what == 'multiclass': scores = scores[:, scores[0].argmax()]
    rows = [{'column': c, 'value': X[c].iloc[0], 'typical': typical[c], 'effect': float(scores[0] - scores[i])} for i, c in enumerate(X, 1)]
    rows = [r for r in rows if abs(r['effect']) > 1e-9]
    return sorted(rows, key=lambda r: abs(r['effect']), reverse=True)[:top]


def read_new_cases(wf, name, data):
    """Return (raw table, typed inputs, notes) or raise ValueError with an actionable message."""
    from src.dataio import read_table, role_errors, build_typed_frame, ReadOptions, UploadError
    from dataclasses import replace
    try: raw, _ = read_table(name, data, replace(wf.upload_options, sheet=None, header_row=None, delimiter='Auto'))
    except UploadError as exc: raise ValueError(str(exc)) from None
    raw = raw.rename(columns={c: str(c).strip() for c in raw})
    missing = [c for c in wf.selected_features if c not in raw]
    if missing: raise ValueError('These columns are missing in your file: ' + ', '.join(missing[:8]) + (f' and {len(missing) - 8} more.' if len(missing) > 8 else '.'))
    notes = []; schema = wf.column_types.set_index('Column'); typed = {}; problems = []; new_groups = 0
    decimal = wf.file_meta.get('decimal', wf.upload_options.decimal)
    extra = [c for c in raw if c not in wf.selected_features and c != (wf.problem or {}).get('target')]
    for c in wf.selected_features:
        role = schema.loc[c, 'Use as']; part = raw[[c]]
        if part[c].notna().sum() == 0:
            typed[c] = pd.array([pd.NA] * len(raw), dtype='Float64') if pd.api.types.is_numeric_dtype(wf.reviewed_df[c].dtype) else pd.Series([None] * len(raw), index=raw.index, dtype=object); continue
        one = pd.DataFrame([{'Column': c, 'Use as': role}])
        issues = role_errors(part, one, decimal, wf.date_orders, wf.number_orders, require_input=False)
        if issues: problems += issues; continue
        typed[c] = build_typed_frame(part, one, decimal, wf.date_orders, number_orders=wf.number_orders, checked_errors=[])[c]
        if role == 'Category':
            known = set(wf.reviewed_df[c].dropna().astype(str)); new_groups += int((~part[c].dropna().astype(str).isin(known)).sum())
    if problems: raise ValueError('Some values could not be read. ' + ' '.join(p.replace('in Column types', 'in your file') for p in problems[:3]))
    if extra: notes.append(f'{len(extra)} extra columns are kept in the table but not used.')
    if new_groups: notes.append(f'{new_groups} values were never seen before. The model treats them as unknown.')
    empty = int(pd.DataFrame(typed, index=raw.index).isna().sum().sum())
    if empty: notes.append(f'{empty} empty cells were filled with typical values, as in training.')
    return raw, pd.DataFrame(typed, index=raw.index)[wf.selected_features], notes


def template(wf, model):
    typical = model['typical']
    return pd.DataFrame([{c: (label(round(v, 4)) if isinstance(v, float) else v) for c, v in typical.items()}]).to_csv(index=False).encode('utf-8-sig')
