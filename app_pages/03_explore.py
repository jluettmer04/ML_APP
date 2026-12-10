import pandas as pd
import streamlit as st
import plotly.express as px
from src import ui
from src.agent_ui import column_guide
from src.eda import findings, numeric_columns, correlations, one_variable, two_variables, style, COLORS, chart_columns, compare_outcome
from src.preprocessing import is_year

wf = st.session_state.wf

def save(name, widget):
    value = st.session_state[widget]
    if wf.explore_settings.get(name) != value:
        wf.explore_settings[name] = value

def select(label, name, options):
    key = 'explore_' + name
    value = wf.explore_settings.get(name, options[0])
    if value not in options: value = options[0]
    st.session_state[key] = value
    return st.selectbox(label, options, key=key, format_func=lambda v: 'Choose a column' if v is None else str(v), on_change=save, args=(name, key))

def render():
    if not wf.is_unlocked('explore'):
        ui.placeholder('explore'); return
    frame = wf.analysis_df
    frame = frame[chart_columns(frame,wf.column_types)]
    ui.header('What is in this data?', 'Get to know your data, then continue.', 3)
    column_guide(wf)
    st.caption('A first look at your data. It does not say yet how well a model will predict.')
    if frame.empty or not len(frame.columns):
        st.info('No descriptive columns remain. Review the types in Upload.')
        if ui.next_button('explore'):
            wf.complete('explore');st.switch_page(st.session_state.pages['define'])
        return
    # Start with something worth seeing: a varied number, and time on the horizontal axis if there is one.
    years=[c for c in frame if is_year(frame,c)]
    useful=[c for c in numeric_columns(frame) if c not in years and frame[c].nunique()>10] or list(frame.columns)
    for name,value in (('one',useful[0]),('x',years[0] if years else useful[0]),('y',useful[0] if years else useful[min(1,len(useful)-1)])):wf.explore_settings.setdefault(name,value)
    with st.container(border=True, key='findings_card'):
        st.markdown('**Key findings**')
        st.markdown('\n'.join('- ' + finding for finding in findings(frame,wf.column_types)))
    a,b,c,d,e = st.tabs(['One variable', 'Two variables', 'Compare by outcome', 'Correlations', 'Statistics'])
    with a:
        col = select('Variable', 'one', list(frame.columns))
        st.plotly_chart(one_variable(frame, col), width='stretch', key='one_chart')
        if col in numeric_columns(frame):
            s = frame[col].dropna()
            st.caption(f'{len(s):,} populated · {frame[col].isna().sum():,} empty' + (f' · Mean {s.mean():,.2f} · Median {s.median():,.2f} · Range {s.min():,.2f} to {s.max():,.2f}' if len(s) else ''))
        else: st.caption(f'{frame[col].nunique():,} distinct populated values · {frame[col].isna().sum():,} empty. Chart shows at most 20 largest categories.')
    with b:
        x = select('First variable', 'x', list(frame.columns)); y = select('Second variable', 'y', list(frame.columns))
        fig, note = two_variables(frame,x,y); st.caption(note); st.plotly_chart(fig, width='stretch', key='two_chart')
    with c:
        outcome = select('Choose an outcome to compare', 'outcome', [None] + list(frame.columns))
        if outcome is None:
            st.info('Choose any column to compare groups. No outcome has been selected for you.')
        else:
            others = [col for col in frame if col != outcome]
            if not others: st.info('Keep another column in Inspect to compare it with this outcome.')
            else:
                feature = select('Compare this variable', 'feature', others)
                event=None
                if frame[outcome].nunique()==2:
                    event=select('Event whose rate to show','event',[None]+list(frame[outcome].dropna().unique()))
                    if event is None: st.info('Choose which outcome value counts as the event; its rate will be shown by group.')
                elif outcome in numeric_columns(frame):
                    st.caption('A numeric outcome is shown as values, without inventing outcome groups.')
                if frame[outcome].nunique()!=2 or event is not None:
                    fig, note = compare_outcome(frame, outcome, feature,event); st.caption(note); st.plotly_chart(fig,width='stretch',key='outcome_chart')
    with d:
        corr, pairs = correlations(frame)
        if len(corr) < 2: st.info('At least two varying numeric columns with overlapping values are needed for correlations.')
        else:
            st.caption('At most 15 columns, ranked by their strongest absolute correlation with another numeric column. Pairwise populated observations only; at least three per pair.')
            st.plotly_chart(style(px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale=['#BE5368','#FFFFFF','#0F766E'],aspect='auto',labels=dict(color='Correlation'))),width='stretch',key='correlation_chart')
            flagged = [(x,y,r) for x,y,r in pairs if abs(r) > .8]
            if flagged:
                st.warning(f'{len(flagged):,} pairs have absolute correlation above 0.8. Similar inputs can make regression coefficients unstable; consider retaining one of each related pair. This is association, not causation.')
                st.dataframe(pd.DataFrame(flagged,columns=['First column','Second column','Correlation']),hide_index=True,height=200)
            else: st.caption('No numeric pairs have absolute correlation above 0.8.')
    with e:
        numbers=numeric_columns(frame);groups=[col for col in frame if col not in numbers]
        if numbers:
            st.markdown('**Numbers**')
            stats=frame[numbers].astype(float).describe().T
            st.dataframe(pd.DataFrame({'Column':stats.index,'Filled':stats['count'].astype(int),'Mean':stats['mean'],'Std. deviation':stats['std'],'Minimum':stats['min'],'25%':stats['25%'],'Median':stats['50%'],'75%':stats['75%'],'Maximum':stats['max']}),hide_index=True,width='stretch',column_config={n:st.column_config.NumberColumn(format='%.2f') for n in ('Mean','Std. deviation','Minimum','25%','Median','75%','Maximum')})
        if groups:
            st.markdown('**Categories**')
            st.dataframe(pd.DataFrame([{'Column':col,'Filled':int(frame[col].notna().sum()),'Different values':int(frame[col].nunique()),'Most common':str(frame[col].mode().iloc[0]) if frame[col].notna().any() else '','Share':float(frame[col].value_counts(normalize=True).iloc[0]) if frame[col].notna().any() else 0.} for col in groups]),hide_index=True,width='stretch',column_config={'Share':st.column_config.NumberColumn(format='percent')})
    if ui.next_button('explore'):
        wf.complete('explore'); st.switch_page(st.session_state.pages['define'])
render()
