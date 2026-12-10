import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import ui
from src.agent_ui import text
from src.eda import style, COLORS
from src.scoring import prepare_final_model, case_frame, score, table, drivers, read_new_cases, template, label, band, UNKNOWN

wf = st.session_state.wf
MANY = 60


def field_key(column): return f'case_{wf.accepted_signature}_{column}'


def field(column, frame, typical):
    s = frame[column]; key = field_key(column)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        values = s.dropna().astype(float); whole = bool(len(values)) and bool((values % 1 == 0).all())
        if key not in st.session_state: st.session_state[key] = None if typical is None else float(round(typical) if whole else typical)
        low, high = (values.quantile(.05), values.quantile(.95)) if len(values) else (0, 0)
        show = '{:,.0f}' if whole or abs(high) >= 1000 else '{:,.2f}'
        return st.number_input(column, key=key, step=1.0 if whole else None, format='%.0f' if whole else None, help=f'Most cases: {show.format(low)} to {show.format(high)}. Leave empty if unknown.')
    if pd.api.types.is_datetime64_any_dtype(s):
        if key not in st.session_state: st.session_state[key] = None if typical is None else pd.Timestamp(typical).date()
        return st.date_input(column, key=key)
    options = list(s.value_counts().index[:MANY])
    if key not in st.session_state or (st.session_state[key] is not None and st.session_state[key] not in options): st.session_state[key] = typical if typical in options else None
    return st.selectbox(column, [None] + options, key=key, format_func=lambda v: UNKNOWN if v is None else label(v))


def load_example(frame):
    row = frame.iloc[int(np.random.default_rng().integers(len(frame)))]
    for c in frame:
        value = row[c]; key = field_key(c)
        if pd.isna(value): st.session_state[key] = None
        elif pd.api.types.is_datetime64_any_dtype(frame[c]): st.session_state[key] = pd.Timestamp(value).date()
        else: st.session_state[key] = float(value) if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c]) else value
    wf.predictions['single'] = None


def ordered_features():
    """Most important inputs first, so a long form starts with what matters."""
    try:
        from src.training import importance
        first = [r['Column'] for r in importance(wf, wf.chosen_model) if r['Column'] in wf.selected_features] if wf.problem['task'] != 'Clustering' else []
    except Exception: first = []
    return first + [c for c in wf.selected_features if c not in first]


def event_name(): return label(wf.problem.get('event_value'))


def gauge(probability, cutoff):
    fig = go.Figure(go.Indicator(mode='gauge+number', value=probability * 100, number={'suffix': '%', 'valueformat': '.0f', 'font': {'size': 44, 'color': COLORS[1]}},
        gauge={'axis': {'range': [0, 100], 'ticksuffix': '%'}, 'bar': {'color': COLORS[4] if probability >= cutoff else COLORS[0], 'thickness': .75}, 'bgcolor': '#E8EEF3', 'borderwidth': 0,
               **({'threshold': {'line': {'color': COLORS[1], 'width': 3}, 'thickness': .95, 'value': cutoff * 100}} if cutoff <= 1 else {})}))
    fig.update_layout(height=220, margin=dict(l=30, r=30, t=20, b=10), paper_bgcolor='rgba(0,0,0,0)', font=dict(family='Arial'))
    st.plotly_chart(fig, width='stretch', key='case_gauge', config={'displayModeBar': False})


def say(value):
    if value is None or pd.isna(value): return UNKNOWN.lower()
    if isinstance(value, (int, float, np.number)): return f'{float(value):,.0f}' if float(value).is_integer() or abs(value) >= 1000 else f'{float(value):,.2f}'
    return value.strftime('%Y-%m-%d') if isinstance(value, pd.Timestamp) else label(value)


def driver_chart(rows, model):
    share = model['kind'] != 'regression'
    names = [f"{r['column']}: {say(r['value'])}" for r in rows][::-1]; values = [r['effect'] for r in rows][::-1]
    fig = go.Figure(go.Bar(x=values, y=names, orientation='h', marker_color=[COLORS[4] if v > 0 else COLORS[0] for v in values], text=[f'{v * 100:+.1f} points' if share else f'{v:+,.0f}' if abs(v) >= 100 else f'{v:+,.2f}' for v in values], textposition='auto', hoverinfo='skip'))
    fig = style(fig); fig.update_layout(height=70 + 42 * len(rows), margin=dict(l=20, r=30, t=20, b=20)); fig.update_xaxes(visible=False); fig.add_vline(x=0, line_color='#94A3B8')
    st.plotly_chart(fig, width='stretch', key='case_drivers', config={'displayModeBar': False})


def show_case(model, result):
    X = result['X']; row = table(wf, model, X).iloc[0]; what = model['kind']
    with st.container(border=True, key='agent_proposal'):
        left, right = st.columns([1, 1.25], vertical_alignment='center')
        with left:
            if what == 'binary':
                cutoff = float(wf.cutoff); p = float(row['Probability'])
                gauge(p, cutoff)
                flagged = p >= cutoff
                st.markdown(f"### {':material/flag:' if flagged else ':material/check_circle:'} {row['Decision']}")
                st.caption(f"Chance of {text(wf.problem['target'])} = {text(event_name())}. " + (f'Cases at {cutoff:.0%} or above are flagged.' if cutoff <= 1 else 'Your cost settings flag nobody.'))
            elif what == 'regression':
                st.metric(f"Predicted {wf.problem['target']}", f"{row['Prediction']:,.2f}")
                st.caption(f"About 8 in 10 actual values fall between {row['Likely from']:,.2f} and {row['Likely to']:,.2f}.")
            elif what == 'clustering': st.metric('Most similar to', f"Group {int(row['Group'])}")
            else:
                st.metric(f"Predicted {wf.problem['target']}", row['Prediction']); st.caption(f"The model is {row['Probability']:.0%} sure.")
        with right:
            if what == 'clustering':
                from src.training import cluster_profiles
                profile = next(p for p in cluster_profiles(wf, wf.chosen_model) if p['Group'] == int(row['Group']))
                st.markdown(f"**What this group looks like** · {profile['Rows']:,} records")
                st.dataframe(pd.DataFrame({'Measure': list(profile)[2:], 'Value': [say(v) for v in list(profile.values())[2:]]}), hide_index=True, height=250)
            else:
                st.markdown('**What drives this result**')
                if result['drivers']:
                    driver_chart(result['drivers'], model)
                    st.caption('How much the result changes compared with a typical case. Red raises it, green lowers it. This shows a pattern, not a cause.')
                else: st.caption('This case is close to typical in every input.')
        st.caption('This supports a person in deciding. It is not an automatic approval or rejection.')


def one_case(model, frame):
    names = ordered_features(); first, rest = (names[:9], names[9:]) if len(names) > 12 else (names, [])
    st.button('Load an example from your data', icon=':material/person_search:', on_click=load_example, args=(frame[names],), help='Fills the form with a random row so you can try it.')
    spot = st.container()
    with st.form('case_form', border=False):
        values = {}
        def grid(columns):
            for start in range(0, len(columns), 3):
                for slot, c in zip(st.columns(3), columns[start:start + 3]):
                    with slot: values[c] = field(c, frame, model['typical'].get(c))
        grid(first)
        if rest:
            with st.expander(f'{len(rest)} more inputs, filled with typical values'): grid(rest)
        go_ahead = st.form_submit_button('Predict', type='primary', icon=':material/insights:')
    if go_ahead:
        X = case_frame(wf, values)
        model['single'] = {'X': X, 'drivers': drivers(wf, model, X)}
    if model['single']:
        with spot: show_case(model, model['single'])


def many_cases(model):
    left, right = st.columns([3, 1], vertical_alignment='bottom')
    upload = left.file_uploader('File with new cases', type=['csv', 'xlsx', 'xls', 'tsv'], key='case_file', help='It needs the same columns the model was trained on. The outcome column is not needed.')
    right.download_button('Get a template', template(wf, model), 'finsight_template.csv', 'text/csv', icon=':material/download:', width='stretch')
    if upload is not None:
        identity = (upload.name, upload.size, upload.file_id)
        if not model['batch'] or model['batch']['id'] != identity:
            model['batch'] = None
            try:
                with st.spinner('Scoring your cases…'):
                    raw, X, notes = read_new_cases(wf, upload.name, upload.getvalue()); results = table(wf, model, X)
                    model['batch'] = {'id': identity, 'name': upload.name, 'notes': notes, 'results': results, 'table': pd.concat([results, raw.drop(columns=[c for c in results if c in raw])], axis=1)}
            except ValueError as exc: st.error(str(exc))
    if not model['batch']: return
    done = model['batch']; results = done['results']; what = model['kind']
    if what == 'binary':
        flagged = int((results['Decision'] == 'Flag for review').sum())
        ui.metrics([('Cases scored', f'{len(results):,}'), ('Flagged for review', f'{flagged:,}'), ('Share flagged', f'{flagged / len(results):.0%}'), ('Average chance', f"{results['Probability'].mean():.1%}")])
        shown = done['table'].sort_values('Probability', ascending=False); config = {'Probability': st.column_config.ProgressColumn(min_value=0, max_value=1, format='percent')}
    elif what == 'regression':
        ui.metrics([('Cases scored', f'{len(results):,}'), ('Average prediction', f"{results['Prediction'].mean():,.2f}"), ('Lowest', f"{results['Prediction'].min():,.2f}"), ('Highest', f"{results['Prediction'].max():,.2f}")])
        shown = done['table'].sort_values('Prediction', ascending=False); config = {c: st.column_config.NumberColumn(format='localized') for c in results}
    else:
        counts = results.iloc[:, 0].value_counts(); ui.metrics([('Cases scored', f'{len(results):,}')] + [((f'Group {k}' if what == 'clustering' else label(k)), f'{v:,}') for k, v in counts.head(3).items()])
        shown = done['table']; config = {'Probability': st.column_config.NumberColumn(format='percent')} if what == 'multiclass' else {}
    for note in done['notes']: st.caption(':material/info: ' + note)
    st.dataframe(shown, hide_index=True, width='stretch', height=360, column_config=config)
    st.download_button('Download results', shown.to_csv(index=False).encode('utf-8-sig'), 'finsight_predictions.csv', 'text/csv', icon=':material/download:')


def render():
    if not wf.is_unlocked('predict'): ui.placeholder('predict'); return
    ui.header('Predict new cases' if wf.problem['task'] != 'Clustering' else 'Assign new cases to a group', 'Enter one case or upload a whole list, then predict.', 10)
    if (wf.test_result or {}).get('failed'): st.error('The final test could not be completed, so predictions are not available. Review the earlier steps.'); ui.next_button('predict', disabled=True); return
    try:
        fresh = not (isinstance(wf.predictions, dict) and wf.predictions.get('model') == wf.chosen_model)
        if fresh:
            with st.spinner('Training the final model on all your data…'): model = prepare_final_model(wf)
        else: model = prepare_final_model(wf)
    except ValueError as exc: st.error(str(exc)); ui.next_button('predict', disabled=True); return
    if model['kind'] != 'clustering': st.caption(f":material/verified: {wf.trained_results[wf.chosen_model]['label']}, retrained on all {model['rows']:,} records with a known outcome. Its quality estimate stays the one from the final test.")
    frame = wf.reviewed_df
    single, batch = st.tabs([':material/person: One case', ':material/table_view: Many cases'])
    with single: one_case(model, frame)
    with batch: many_cases(model)
    if ui.next_button('predict', 'Continue to report', kind='primary' if model['single'] or model['batch'] else 'secondary'):
        wf.complete('predict'); st.switch_page(st.session_state.pages['report'])


render()
