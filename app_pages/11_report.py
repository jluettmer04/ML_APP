import pandas as pd
import plotly.express as px
import streamlit as st
from src import ui
from src.agent import ask
from src.agent_ui import text
from src.eda import style, COLORS
from src.report import facts, headline, sections, limits, next_steps, to_html, title, number, model_bytes

wf = st.session_state.wf


def finish(): wf.complete('report')


def render():
    if not wf.is_unlocked('report'): ui.placeholder('report'); return
    f = facts(wf)
    ui.header(title(f), 'Read your results and download the report.', 11)
    with st.container(border=True, key='insight'):
        st.markdown('**The answer**')
        for line in headline(f): st.markdown(text(line))
        if f['ai']: st.divider(); st.markdown(':material/auto_awesome: ' + text(f['ai']))
    if f['impact']:
        c = f['impact']['chosen']; s = f['impact']['standard']
        ui.metrics([('Cases found', f"{c['caught']:,} of {f['impact']['events']:,}"), ('False alarms', f"{c['alarms']:,}"), ('Test score (AUC)', number(f['result'].get('auc'))), ('Cost vs. cutoff 0.5', 'same' if not f['impact']['saving'] else f"{-f['impact']['saving']:+.0%}")])
    elif f['kind'] == 'regression': ui.metrics([('Average error', number(f['result']['mae'])), ('Differences explained', 'not available' if f['result'].get('r2') is None else 'none' if f['result']['r2'] < 0 else f"{f['result']['r2']:.0%}")])
    elif f['kind'] == 'multiclass': ui.metrics([('Balanced accuracy', f"{f['result']['balanced_accuracy']:.0%}")])
    with st.container(horizontal=True):
        batch = (wf.predictions or {}).get('batch') if isinstance(wf.predictions, dict) else None
        if batch: st.download_button('Download predictions', batch['table'].to_csv(index=False).encode('utf-8-sig'), 'finsight_predictions.csv', 'text/csv', icon=':material/table_view:')
        if wf.final_pipeline is not None: st.download_button('Download model', model_bytes(wf), 'finsight_model.joblib', 'application/octet-stream', icon=':material/model_training:', help='For data teams: the trained scikit-learn pipeline.')
        if st.button('Let FinSight write a summary', icon=':material/auto_awesome:'):
            with st.spinner('FinSight is writing…'):
                answer = ask(wf, 'report', 'Write an executive summary in three sentences for a manager: what the model can do on new data, what the decision rule means, and one caution.')
            if answer.get('plan'): wf.report = {'summary': answer['plan']['answer']}; st.rerun()
            else: st.info(answer['notice'])
    left, right = st.columns(2)
    blocks = sections(f)
    for i, (name, lines) in enumerate(blocks):
        with (left if i % 2 == 0 else right).container(border=True):
            st.markdown(f'**{name}**')
            for line in lines: st.markdown(text(line))
    if f.get('measures'):
        st.subheader('All measures on the test records')
        st.dataframe(pd.DataFrame(f['measures'], columns=['Measure', 'Result', 'What it means']), hide_index=True, width='stretch', height=36 * (len(f['measures']) + 1) + 4, column_config={'Measure': st.column_config.TextColumn(width=125), 'Result': st.column_config.TextColumn(width=85), 'What it means': st.column_config.TextColumn(width='large')})
    if f['factors']:
        data = pd.DataFrame(f['factors'])[::-1]
        st.subheader('What matters most')
        fig = style(px.bar(data, x='Importance', y='Column', orientation='h', color_discrete_sequence=COLORS)); fig.update_layout(height=80 + 32 * len(data), margin=dict(l=20, r=30, t=20, b=20)); fig.update_yaxes(title=None); fig.update_xaxes(title='How much worse the model gets without it')
        st.plotly_chart(fig, width='stretch', key='report_factors', config={'displayModeBar': False})
    if f['kind'] == 'clustering':
        st.subheader('The groups'); st.dataframe(pd.DataFrame(f['groups']), hide_index=True, width='stretch')
    a, b = st.columns(2)
    with a:
        st.subheader('Limits')
        for line in limits(f): st.markdown('- ' + text(line))
    with b:
        st.subheader('Next steps')
        for line in next_steps(f): st.markdown('- ' + text(line))
    safe = '_'.join(wf.file_meta['name'].rsplit('.', 1)[0].split())[:40]
    with ui.nav_bar('report'):
        st.download_button('Download report', to_html(f).encode(), f'finsight_report_{safe}.html', 'text/html', type='primary', icon=':material/download:', on_click=finish, help='Opens in any browser. Use Print to save it as a PDF.')


render()
