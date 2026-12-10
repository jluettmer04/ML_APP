"""Source-backed audit and descriptive charts. No fitted transformations."""
import numpy as np
import pandas as pd
import plotly.express as px
from src.dataio import _numeric

COLORS = ['#0F766E', '#0B1F3A', '#B7791F', '#64748B', '#BE5368']


def audit(frame, schema):
    issues = []
    roles = dict(zip(schema.Column, schema['Use as']))
    for col in frame:
        s = frame[col]; values = s.dropna(); n = len(values)
        if roles.get(col)=='Ignore': continue
        if set(values.astype(str).unique()) in ({'0','1'},{'0.0','1.0'}): continue
        if roles.get(col) == 'Identifier':
            issues.append(dict(column=col, kind='Reference code', found=f'{col} is marked as an identifier ({s.nunique():,} distinct values).', why='Reference codes can make a model memorize records instead of learning useful patterns.', recommendation='Exclude'))
        elif n >= 10 and s.nunique() / n > .95 and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            # Unique short codes with a repeated structural pattern, not arbitrary text.
            text = values.astype(str)
            if text.str.match(r'^[A-Za-z]*[-_]?\d+$').all():
                issues.append(dict(column=col, kind='Possible reference code', found=f'{col} has {s.nunique():,} distinct codes in {n:,} populated rows.', why='Almost-unique codes may identify records rather than describe them.', recommendation='Exclude'))
        if s.nunique() <= 1:
            issues.append(dict(column=col, kind='Constant column', found=f'{col} has {s.nunique()} distinct populated values.', why='A column without variation cannot distinguish between observations.', recommendation='Exclude'))
        if s.isna().mean() > .4:
            issues.append(dict(column=col, kind='Many missing values', found=f'{col} is {s.isna().mean():.1%} empty.', why='Limited information may make this column unreliable for analysis.', recommendation='Exclude'))
        if n and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s) and roles.get(col) not in ('Identifier', 'Ignore'):
            texts = values.astype(str)
            if not texts.str.match(r'^0\d+$').any() and _numeric(values).notna().all():
                issues.append(dict(column=col, kind='Numbers stored as text', found=f'All {n:,} populated values in {col} can be read as numbers, but its confirmed type is {roles.get(col, "Text")}.', why='A text type can hide numeric relationships; keep it only if these values are categories or codes.', recommendation='Keep'))
    rank = {'Reference code': 0, 'Possible reference code': 0, 'Constant column': 1, 'Many missing values': 2, 'Numbers stored as text': 4}
    issues.sort(key=lambda x: rank[x['kind']])
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        issues.insert(next((i for i,x in enumerate(issues) if rank[x['kind']] > 3), len(issues)), dict(column=None, kind='Repeated rows', found=f'{duplicates:,} rows exactly repeat an earlier row across all uploaded columns.', why='Repeated records can give some observations too much influence if they are accidental copies.', recommendation='Remove'))
    for issue in issues:
        issue['key'] = 'duplicates' if issue['column'] is None else issue['column']
    return issues


def reviewed_frame(frame, decisions, duplicates='Keep'):
    # Duplicate identity is determined before excluding columns.
    result = frame.loc[~frame.duplicated()] if duplicates == 'Remove' else frame
    return result.drop(columns=[c for c, choice in decisions.items() if choice == 'Exclude' and c in result]).copy()


def numeric_columns(frame):
    return [c for c in frame if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]


def correlations(frame):
    cols = [c for c in numeric_columns(frame) if frame[c].nunique() > 1]
    corr = frame[cols].corr(min_periods=3)
    pairs = [(a,b,float(corr.loc[a,b])) for i,a in enumerate(cols) for b in cols[i+1:] if pd.notna(corr.loc[a,b])]
    pairs.sort(key=lambda p: abs(p[2]), reverse=True)
    strength = {c: max((abs(r) for a,b,r in pairs if c in (a,b)), default=0) for c in cols}
    selected = sorted(cols, key=lambda c: strength[c], reverse=True)[:15]
    return corr.loc[selected, selected], pairs


def chart_columns(frame, schema=None):
    roles=dict(zip(schema.Column,schema["Use as"])) if schema is not None else {}
    return [c for c in frame if roles.get(c) not in ("Identifier","Ignore")]


def findings(frame, schema=None):
    from src.preprocessing import is_year
    frame=frame[chart_columns(frame,schema)]
    if frame.empty or not len(frame.columns):
        return ['No observations or columns remain. Review your Inspect decisions.']
    result = []
    missing = frame.isna().mean(); col = missing.idxmax()
    result.append(f'{col} has the most empty values ({missing[col]:.1%}).' if missing[col] else 'There are no empty cells in the reviewed table.')
    corr, pairs = correlations(frame)
    if pairs:
        a,b,r = pairs[0]; result.append(f'{a} and {b} move together most strongly (correlation {r:.2f}). This alone does not show that one causes the other.')
    cats = [c for c in frame if c not in numeric_columns(frame) and frame[c].notna().any()]
    if cats:
        col = min(cats, key=lambda c: frame[c].nunique())
        counts = frame[col].astype(str).where(frame[col].notna()).value_counts()
        result.append(f'In {col}, the most common populated value is {counts.index[0]} ({counts.iloc[0] / frame[col].notna().sum():.1%} of populated rows).')
    nums = [c for c in numeric_columns(frame) if not is_year(frame, c)] or numeric_columns(frame)
    nums = [c for c in nums if frame[c].nunique() > 10] or nums
    years = [c for c in frame if is_year(frame, c)]
    if years: result.append(f'The records are ordered over time, from {int(frame[years[0]].min())} to {int(frame[years[0]].max())}.')
    if nums:
        col = nums[0]; s = frame[col].dropna()
        if len(s): result.append(f'{col} has a median of {s.median():,.2f}, with values from {s.min():,.2f} to {s.max():,.2f}.')
    if len(result) < 3:
        result.append(f'{sum(frame[c].nunique() <= 1 for c in frame):,} columns have at most one populated value.')
    if len(result)<3: result.append('Category frequencies describe associations; they do not establish causes.')
    return result[:5]


def style(fig):
    fig.update_layout(template='plotly_white', colorway=COLORS, margin=dict(l=20,r=20,t=45,b=60), height=350, font=dict(family='Arial', color='#0B1F3A'), legend_title_text='', paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF')
    fig.update_xaxes(automargin=True); fig.update_yaxes(automargin=True)
    return fig


def one_variable(frame, col):
    if col in numeric_columns(frame):
        fig = px.histogram(frame, x=col, nbins=30, color_discrete_sequence=COLORS)
        fig.update_yaxes(title='Observations')
    else:
        counts = frame[col].astype(str).where(frame[col].notna(), '(Empty)').value_counts().head(20)
        fig = px.bar(x=counts.index, y=counts.values, labels={'x':col,'y':'Observations'}, color_discrete_sequence=COLORS)
    return style(fig)


def two_variables(frame, x, y):
    nums = numeric_columns(frame)
    if x == y:
        return one_variable(frame, x), 'One variable selected twice; showing its distribution.'
    axes = nums + [c for c in frame if pd.api.types.is_datetime64_any_dtype(frame[c])]
    if x in axes and y in axes:
        data = frame[[x,y]].dropna()
        note = f'{len(data):,} populated pairs.'
        if len(data) > 5000:
            data = data.sample(5000, random_state=42); note = 'Showing a reproducible sample of 5,000 populated pairs; statistics use the full reviewed data.'
        return style(px.scatter(data, x=x, y=y, opacity=.45, color_discrete_sequence=COLORS)), note
    if x in nums or y in nums:
        number, category = (x,y) if x in nums else (y,x)
        top = frame[category].value_counts().head(20).index
        data = frame.loc[frame[category].isin(top), [category,number]]
        # Precompute box summaries: large datasets need not be sent to the browser.
        import plotly.graph_objects as go
        fig = go.Figure()
        for label, group in data.groupby(category, observed=True, sort=False):
            s = group[number].dropna()
            if len(s):
                q1,med,q3=s.quantile([.25,.5,.75]); iqr=q3-q1
                fig.add_trace(go.Box(name=str(label), q1=[q1], median=[med], q3=[q3], lowerfence=[s[s>=q1-1.5*iqr].min()], upperfence=[s[s<=q3+1.5*iqr].max()], marker_color=COLORS[0], showlegend=False))
        fig.update_layout(xaxis_title=category,yaxis_title=number)
        return style(fig), 'Box summaries use populated values in the 20 largest groups; whiskers follow the 1.5×IQR rule.'
    data = frame[[x,y]].dropna().astype(str)
    data = data[data[x].isin(data[x].value_counts().head(20).index) & data[y].isin(data[y].value_counts().head(20).index)]
    table = pd.crosstab(data[x], data[y], normalize='index') * 100
    fig = px.imshow(table, labels=dict(x=y,y=x,color='Row share (%)'), color_continuous_scale=['#F3F6F9', COLORS[0]], aspect='auto', zmin=0,zmax=100)
    return style(fig), 'Shares within each row group, using populated values in the 20 largest categories on each axis; associations do not establish causes.'


def compare_outcome(frame,outcome,feature,event=None):
    values=frame[outcome].dropna().unique()
    if len(values)==2 and event is not None:
        data=frame[[outcome,feature]].dropna().copy()
        data['__event_rate__']=(data[outcome]==event).astype(float)
        if feature in numeric_columns(frame) and data[feature].nunique()>10:
            data['__group__']=pd.qcut(data[feature],q=5,duplicates='drop').astype(str)
            label='Equal-frequency ranges of '+feature
        else:
            data['__group__']=data[feature].astype(str);label=feature
        top=data['__group__'].value_counts().head(20).index
        rates=data[data['__group__'].isin(top)].groupby('__group__',observed=True)['__event_rate__'].mean()
        fig=px.bar(x=rates.index,y=rates.values,labels={'x':label,'y':f'Rate of {event}'},color_discrete_sequence=COLORS)
        fig.update_yaxes(tickformat='.0%',range=[0,1])
        return style(fig),'Outcome rate per populated group; at most the largest twenty groups. Numeric inputs use up to five equal-frequency ranges. Association does not establish cause.'
    return two_variables(frame,outcome,feature)
