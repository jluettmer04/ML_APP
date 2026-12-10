"""The final report: one set of facts, shown on the page and exported as a printable HTML file."""
from datetime import date
from html import escape
import io
import numpy as np
from src.scoring import kind, label

TASKS = {'binary': 'Predict a yes or no outcome', 'multiclass': 'Predict a category', 'regression': 'Predict a number', 'clustering': 'Find similar groups'}
METRICS = {'ROC AUC': 'ROC AUC (0.5 is guessing, 1.0 is perfect)', 'Balanced accuracy': 'Balanced accuracy (higher is better)', 'RMSE': 'Typical error, RMSE (lower is better)'}


def number(value, digits=3):
    if value is None: return 'not available'
    return f'{value:,.0f}' if abs(value) >= 1000 else f'{value:,.{digits}f}'


def business_impact(wf):
    """What the fixed rule means on the test sample, at the costs the user entered."""
    result = wf.test_result or {}
    if 'chosen_cutoff' not in result or not wf.costs: return None
    miss, alarm = wf.costs['missed_event'], wf.costs['false_alarm']
    def read(m):
        (tn, fp), (fn, tp) = m['confusion_matrix']
        return {'caught': tp, 'missed': fn, 'alarms': fp, 'cost': miss * fn + alarm * fp}
    chosen, standard = read(result['chosen_cutoff']), read(result['reference_cutoff'])
    events = chosen['caught'] + chosen['missed']
    return {'rows': result['rows'], 'events': events, 'chosen': chosen, 'standard': standard, 'saving': 1 - chosen['cost'] / standard['cost'] if standard['cost'] else None, 'miss': miss, 'alarm': alarm}


def facts(wf):
    what = kind(wf); result = wf.test_result or {}; problem = wf.problem; record = wf.trained_results[wf.chosen_model]
    split = wf.split_indices; good = {k: r for k, r in wf.trained_results.items() if r['status'] == 'ok'}
    out = {'name': wf.file_meta['name'], 'kind': what, 'goal': wf.problem_goal.strip(), 'target': problem.get('target'), 'event': label(problem['event_value']) if problem.get('event_value') is not None else None,
           'rows': wf.file_meta['rows'], 'columns': wf.file_meta['columns'], 'used': list(wf.selected_features), 'train': len(split['train']), 'test': len(split['test']), 'dropped': split.get('dropped_target', 0), 'split': split['strategy'],
           'model': record['label'], 'metric': record.get('metric'), 'impact': business_impact(wf), 'result': result, 'cutoff': wf.cutoff}
    frame = wf.reviewed_df
    out['left_out'] = [c for c in wf.raw_df if c not in wf.selected_features and c != problem.get('target')]
    out['missing'] = float(frame[out['used']].isna().mean().mean()) if out['used'] else 0.
    if what == 'clustering':
        from src.training import cluster_profiles
        out['groups'] = cluster_profiles(wf, wf.chosen_model); out['silhouette'] = record['silhouette']; out['factors'] = []; out['models'] = []
    else:
        lower = record['metric'] == 'RMSE'
        out['models'] = sorted([{'label': r['label'], 'mean': r['mean'], 'se': r['se'], 'chosen': k == wf.chosen_model} for k, r in good.items()], key=lambda r: r['mean'] if lower else -r['mean'])
        out['factors'] = [r for r in record.get('importance', []) if r['Importance'] > 0][:8]
        from src.training import too_good
        out['too_good'] = too_good(wf, wf.chosen_model)
        base = good.get('baseline', {}).get('mean'); out['beats_baseline'] = None if base is None or wf.chosen_model == 'baseline' else (record['mean'] < base if lower else record['mean'] > base)
    from src.evaluation import all_measures
    out['measures'] = all_measures(result) if result.get('metric') and not result.get('failed') else []
    out['setting'] = None; out['folds'] = record.get('folds', 5)
    if record.get('params'):
        from src.explain import setting_text
        out['setting'] = setting_text(record['params'])
    done = wf.predictions if isinstance(wf.predictions, dict) else {}
    batch = done.get('batch')
    if batch:
        r = batch['results']; out['batch'] = {'rows': len(r), 'flagged': int((r['Decision'] == 'Flag for review').sum()) if 'Decision' in r else None}
    out['ai'] = (wf.report or {}).get('summary') if isinstance(wf.report, dict) else None
    return out


def headline(f):
    """The answer in two or three sentences."""
    if f['kind'] == 'clustering':
        sizes = [g['Rows'] for g in f['groups']]
        return [f"Your {f['rows']:,} records fall into {len(sizes)} groups. The largest has {max(sizes):,} records, the smallest {min(sizes):,}."]
    r = f['result']; lines = []
    if f['impact']:
        i = f['impact']; c, s = i['chosen'], i['standard']
        lines.append(f"The model finds {c['caught']:,} of {i['events']:,} cases where {f['target']} is {f['event']} ({c['caught'] / i['events']:.0%}) among {i['rows']:,} records it had never seen." if i['events'] else 'The test sample contained no cases of the chosen outcome.')
        lines.append(f"In return it raises {c['alarms']:,} false alarms.")
        if i['saving'] and i['saving'] > .005: lines.append(f"At your costs, this rule is {i['saving']:.0%} cheaper than the usual cutoff of 0.5, which finds only {s['caught']:,}." if s['caught'] < c['caught'] else f"At your costs, this rule is {i['saving']:.0%} cheaper than the usual cutoff of 0.5.")
    elif f['kind'] == 'binary': lines.append(f"On {r.get('rows', 0):,} records it had never seen, the model reaches a score of {number(r.get('auc'))}.")
    elif f['kind'] == 'regression': lines.append(f"On {r['rows']:,} records it had never seen, the model is off by {number(r['mae'])} on average and explains {r['r2']:.0%} of the differences in {f['target']}." if (r.get('r2') or 0) > 0 else f"On {r['rows']:,} records it had never seen, the model is off by {number(r['mae'])} on average. It does not explain the differences between these records, so please do not rely on it yet." if r.get('r2') is not None else f"The model is off by {number(r['mae'])} on average.")
    elif f['kind'] == 'multiclass': lines.append(f"On {r['rows']:,} records it had never seen, the model reaches a balanced accuracy of {r['balanced_accuracy']:.0%}.")
    if f.get('beats_baseline') is False: lines.append('It does not beat a simple guess, so it should not be used for decisions yet.')
    if f.get('too_good'): lines.append('This result is almost too good to be true. One of the inputs may already contain the answer.')
    if f['factors']: lines.append('What matters most: ' + ', '.join(r['Column'] for r in f['factors'][:3]) + '.')
    return lines


def limits(f):
    out = ['The model learned from past data. If customers or markets change, it needs to be checked again.', 'The patterns are associations. They do not show that one thing causes another.']
    if f['rows'] < 500: out.insert(0, f"The dataset is small ({f['rows']:,} records), so the results can vary.")
    if f['kind'] != 'clustering': out.append('Please check fairness before using it on people. Leaving out a sensitive column does not remove every indirect effect.')
    if f['kind'] == 'binary': out.append('The cutoff depends on the costs you entered. If they change, the cutoff should change too.')
    out.append('A person should make the final decision.')
    return out


def next_steps(f):
    if f['kind'] == 'clustering': return ['Give each group a name that fits your business.', 'Check with a colleague whether the groups make sense.', 'Repeat the grouping when you have new data.']
    return ['Try the model on new cases and compare it with your own judgment.', 'Track how often it is right, and retrain when quality drops.', 'Agree on who reviews flagged cases.' if f['kind'] == 'binary' else 'Agree on how the predictions will be used.']


def sections(f):
    """(title, list of sentences) used by both the page and the export."""
    out = [('The question', [f['goal'] or 'No goal was written down.', TASKS[f['kind']] + (f": {f['target']}" if f['target'] else '') + (f" = {f['event']}" if f['event'] else '') + '.'])]
    data = [f"{f['name']}: {f['rows']:,} records and {f['columns']:,} columns. {len(f['used'])} columns were used."]
    if f['left_out']: data.append('Left out: ' + ', '.join(f['left_out'][:10]) + (f" and {len(f['left_out']) - 10} more." if len(f['left_out']) > 10 else '.'))
    if f['kind'] != 'clustering': data.append(f"{f['train']:,} records trained the model. {f['test']:,} were kept aside for one fair test" + (', using the latest dates.' if f['split'] == 'Date' else '.'))
    if f['missing'] > 0: data.append(f"{'Less than 0.1%' if f['missing'] < .001 else format(f['missing'], '.1%')} of the values were missing. They were filled with typical values learned from training data only.")
    out.append(('The data', data))
    if f['models']:
        name = METRICS.get(f['metric'], f['metric']); r = f['result']
        out.append(('The model', [f"{f['model']} was chosen from {len(f['models'])} candidates, each checked {f.get('folds', 5)} times on different parts of the training data.", f'Measure: {name}.'] + ([f"Training check {number(r['cv_mean'])}, final test {number(r['score'])}."] if r.get('score') is not None else [])))
        if f.get('setting'): out[-1][1].append(f"Best setting found by tuning: {f['setting']}.")
        if f['kind'] == 'multiclass' and 'f1' in r: out[-1][1].append(f"Accuracy on the test records: {r['accuracy']:.0%}. Average F1 score: {r['f1']:.2f}.")
    if f['cutoff'] is not None and f['impact']:
        c = f['result']['chosen_cutoff']
        out.append(('The decision rule', [f"Cases with a chance of {f['cutoff']:.0%} or more are flagged for review." if f['cutoff'] <= 1 else 'At your costs, flagging nobody is cheapest.', f"A missed case counts {f['impact']['miss']:g}, a false alarm {f['impact']['alarm']:g}.", f"On the test records this rule has an accuracy of {c['accuracy']:.0%}, a precision of {c['precision']:.0%}, a recall of {c['recall']:.0%} and an F1 score of {c['f1']:.2f}."]))
    if f.get('batch'): out.append(('New cases', [f"{f['batch']['rows']:,} new cases were scored" + (f", {f['batch']['flagged']:,} of them flagged." if f['batch']['flagged'] is not None else '.')]))
    return out


# --- export -----------------------------------------------------------------------------------
CSS = '''*{box-sizing:border-box}body{margin:0;background:#F7F9FC;color:#0B1F3A;font:16px/1.55 "Source Sans 3",Arial,sans-serif}main{max-width:820px;margin:0 auto;padding:48px 32px 72px;background:#fff}
.top{font-size:13px;color:#64748B;border-bottom:1px solid #DCE4EC;padding-bottom:12px;display:flex;justify-content:space-between}h1{font-size:34px;line-height:1.15;margin:28px 0 8px;letter-spacing:-.01em}h2{font-size:20px;margin:34px 0 8px}p{margin:6px 0}
.answer{background:#F0F7F6;border-left:4px solid #0F766E;border-radius:8px;padding:18px 22px;margin:22px 0;font-size:18px}.row{display:grid;grid-template-columns:minmax(150px,240px) 1fr 90px;gap:12px;align-items:center;margin:7px 0;font-size:15px}
.name{overflow-wrap:anywhere}.bar{background:#E8EEF3;border-radius:5px;height:16px}.bar i{display:block;height:16px;border-radius:5px;background:#94A3B8}.bar i.on{background:#0F766E}.val{text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-size:15px;margin:10px 0}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #DCE4EC}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}li{margin:5px 0}.foot{margin-top:40px;font-size:13px;color:#64748B;border-top:1px solid #DCE4EC;padding-top:12px}
@media print{body{background:#fff}main{padding:0}h2{break-after:avoid}.answer,.row,table{break-inside:avoid}.bar i,.bar,.answer{-webkit-print-color-adjust:exact;print-color-adjust:exact}}'''


def bars(rows):
    top = max((abs(v) for _, v, _, _ in rows), default=1) or 1
    return ''.join(f'<div class="row"><div class="name">{escape(str(n))}</div><div class="bar"><i class="{"on" if on else ""}" style="width:{max(1, abs(v) / top * 100):.0f}%"></i></div><div class="val">{escape(shown)}</div></div>' for n, v, shown, on in rows)


def to_html(f):
    e = escape; parts = [f'<div class="top"><span>FinSight report</span><span>{date.today():%B %d, %Y}</span></div>', f"<h1>{e(title(f))}</h1>"]
    parts.append('<div class="answer">' + ''.join(f'<p>{e(s)}</p>' for s in headline(f)) + '</div>')
    if f['ai']: parts.append('<h2>Summary</h2><p>' + e(f['ai']) + '</p>')
    for name, lines in sections(f):
        parts.append(f'<h2>{e(name)}</h2>' + ''.join(f'<p>{e(s)}</p>' for s in lines))
        if name == 'The model': parts.append(bars([(m['label'], m['mean'], number(m['mean']), m['chosen']) for m in f['models']]))
        if name == 'The decision rule':
            i = f['impact']; parts.append('<div class="scroll"><table><tr><th>On the test records</th><th class="n">Found</th><th class="n">Missed</th><th class="n">False alarms</th><th class="n">Cost</th></tr>' + ''.join(f'<tr><td>{n}</td><td class="n">{r["caught"]:,}</td><td class="n">{r["missed"]:,}</td><td class="n">{r["alarms"]:,}</td><td class="n">{r["cost"]:,.0f}</td></tr>' for n, r in [('Your rule', i['chosen']), ('Usual cutoff 0.5', i['standard'])]) + '</table></div>')
    if f.get('measures'):
        parts.append('<h2>All measures on the test records</h2><div class="scroll"><table><tr><th>Measure</th><th class="n">Result</th><th>What it means</th></tr>' + ''.join(f'<tr><td>{e(n)}</td><td class="n">{e(v)}</td><td>{e(m)}</td></tr>' for n, v, m in f['measures']) + '</table></div>')
    if f['factors']:
        parts.append('<h2>What matters most</h2><p>How much worse the model gets when this column is scrambled.</p>' + bars([(r['Column'], r['Importance'], number(r['Importance']), True) for r in f['factors']]))
    if f['kind'] == 'clustering':
        keys = list(f['groups'][0])[:7]; parts.append('<h2>The groups</h2><div class="scroll"><table><tr>' + ''.join(f'<th>{e(k)}</th>' for k in keys) + '</tr>' + ''.join('<tr>' + ''.join(f"<td>{e(number(g[k], 2) if isinstance(g[k], float) else str(g[k]))}</td>" for k in keys) + '</tr>' for g in f['groups']) + '</table></div>')
    parts.append('<h2>Limits</h2><ul>' + ''.join(f'<li>{e(s)}</li>' for s in limits(f)) + '</ul><h2>Next steps</h2><ul>' + ''.join(f'<li>{e(s)}</li>' for s in next_steps(f)) + '</ul>')
    parts.append('<div class="foot">Educational decision support. Not for automated credit decisions.</div>')
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FinSight report</title><style>{CSS}</style></head><body><main>{"".join(parts)}</main></body></html>'


def title(f):
    if f['kind'] == 'clustering': return 'Which records are alike?'
    return f"Can we predict {f['target']}?"


def model_bytes(wf):
    import joblib
    buffer = io.BytesIO(); joblib.dump(wf.final_pipeline, buffer, compress=3); return buffer.getvalue()
