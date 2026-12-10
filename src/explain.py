"""Plain-language views of one trained model: how it was tuned and how it decides. Training data only."""
import numpy as np
import pandas as pd

SETTINGS = {'C': 'Strictness (C)', 'alpha': 'Penalty (alpha)', 'alpha_ratio': 'Penalty', 'pruning_quantile': 'Pruning', 'max_depth': 'Tree depth', 'min_samples_leaf': 'Smallest leaf', 'n_estimators': 'Number of trees', 'learning_rate': 'Learning rate', 'n_neighbors': 'Neighbors (k)'}
TUNING = {
    'baseline': 'Nothing to tune. It always makes the same guess and shows what a model has to beat.',
    'logistic': 'C controls how freely the model may use each column. A small C keeps it cautious, which helps against overfitting.',
    'linear': 'Nothing to tune. It fits the straight line with the smallest squared error.',
    'ridge': 'The penalty alpha shrinks all effects. A larger alpha keeps the model more cautious.',
    'lasso': 'The penalty shrinks effects and can set them to zero, so it also selects columns. The penalty is a share of the spread of the outcome.',
    'cart': 'Pruning cuts branches that help little (cost-complexity pruning, ccp_alpha). 0 keeps the full tree, 1 leaves only one node.',
    'knn': 'k is how many similar records vote. A small k follows noise, a large k blurs real differences.',
    'forest': 'Tree depth and the smallest leaf decide how detailed each of the 100 trees may be.',
    'boosting': 'Many small trees correct each other. More trees and a higher learning rate learn faster, but overfit sooner.',
}
DECIDES = {
    'baseline': 'It ignores all columns and always makes the same guess.',
    'knn': 'It looks up the most similar training records and lets them vote. There is no formula to show.',
    'forest': 'It averages 100 different trees, so there is no single rule to show. See What matters most.',
    'boosting': 'It adds up many small trees, so there is no single rule to show. See What matters most.',
}


def setting_text(params):
    parts = []
    for name, value in params.items():
        name = name.removeprefix('model__')
        parts.append(f"{SETTINGS.get(name, name)}: {'no limit' if value is None else f'{value:g}' if isinstance(value, (int, float)) else value}")
    return ', '.join(parts) or 'Nothing to tune'


def tuning_table(wf):
    rows = [{'Model': r['label'], 'Settings tried': r.get('combinations', 1), 'Best setting': setting_text(r.get('params') or {})} for r in wf.trained_results.values() if r['status'] == 'ok' and 'mean' in r]
    return pd.DataFrame(rows)


def _names(pipeline):
    return [n.split('__', 1)[-1] for n in pipeline.named_steps['preprocess'].get_feature_names_out()]


def coefficients(record, limit=12):
    """Effects of a linear or logistic model, strongest first. None when there is no single formula."""
    model = record['pipeline'].named_steps['model']
    coef = getattr(model, 'coef_', None)
    if coef is None: return None
    coef = np.atleast_2d(coef)
    if len(coef) != 1: return None
    table = pd.DataFrame({'Column': _names(record['pipeline']), 'Effect': coef[0].astype(float)})
    table['Direction'] = np.where(table.Effect > 0, 'raises it', np.where(table.Effect < 0, 'lowers it', 'no effect'))
    if record['metric'] == 'ROC AUC': table['Odds ratio'] = np.exp(table.Effect.clip(-20, 20))
    return table.reindex(table.Effect.abs().sort_values(ascending=False).index).head(limit).reset_index(drop=True)


def tree_rules(record, depth=3):
    """The top of a decision tree in words, with thresholds in the units of the data."""
    pipeline = record['pipeline']; model = pipeline.named_steps['model']
    if not hasattr(model, 'tree_'): return None
    tree = model.tree_; names = _names(pipeline); pre = pipeline.named_steps['preprocess']
    numeric = next((t for n, t, _ in pre.transformers_ if n == 'numeric'), None)
    scale = numeric.named_steps['scale'] if numeric is not None else None
    columns = len(scale.mean_) if scale is not None else 0
    def leaf(node):
        value = tree.value[node][0]; rows = f'{int(tree.n_node_samples[node]):,} records'
        if record['metric'] == 'RMSE': return f'predict {value[0]:,.2f} ({rows})'
        if record['metric'] == 'ROC AUC': return f'chance {value[1] / value.sum():.0%} ({rows})' if len(value) > 1 else f'one outcome ({rows})'
        return f"class {int(np.argmax(value)) + 1} ({rows})"
    def question(i, cut):
        if i < columns:
            cut = cut * scale.scale_[i] + scale.mean_[i]; shown = f'{cut:,.0f}' if abs(cut) >= 1000 else f'{cut:,.2f}'
            return f'{names[i]} is {shown} or less', f'{names[i]} is more than {shown}'
        return f'not {names[i]}', names[i]
    lines = []
    def walk(node, level):
        left = tree.children_left[node]
        if left == -1 or level >= depth: return
        for child, words in zip((left, tree.children_right[node]), question(tree.feature[node], tree.threshold[node])):
            end = tree.children_left[child] == -1 or level + 1 >= depth
            lines.append('    ' * level + '- If ' + words + (': ' + leaf(child) if end else ', then'))
            walk(child, level + 1)
    walk(0, 0)
    return lines or ['- Always ' + leaf(0)]
