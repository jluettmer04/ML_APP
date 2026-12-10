"""Reserve held-out rows, review inputs, and define an unfitted pipeline."""
import streamlit as st
import pandas as pd
from src import ui
from src.state import RANDOM_STATE
from src.preprocessing import preparation_recommendations,ordered_dates,column_plan
from src.agent_ui import current,render_answer

wf=st.session_state.wf


def choices_changed():
    choices=dict(wf.prepare_draft.get('choices',{}))
    columns=st.session_state.prepare_editor_columns
    for row,changes in st.session_state.prepare_editor.get('edited_rows',{}).items():
        if 'Use' in changes: choices[columns[int(row)]]=bool(changes['Use'])
    wf.prepare_draft['choices']=choices


def split_changed(field,key):
    wf.prepare_draft[field]=st.session_state[key]


def render():
    if not wf.is_unlocked('prepare'):
        ui.placeholder('prepare');return
    ui.header('Prepare a fair test of your idea','Choose the inputs, reserve a test sample, and review how the model will handle each column.',5)
    if wf.split_indices is not None:
        st.caption('All rows are available for exploratory clustering; no supervised test sample is reserved.' if wf.problem['task']=='Clustering' else 'Training rows only throughout FinSight. Test rows are locked until Final test; source previews and earlier charts also use training rows.')
    answer=current(wf,'prepare')
    if answer:
        with st.expander('Agent explanation and evidence'):render_answer(answer)
    if wf.is_complete('prepare'):
        st.success('Preparation confirmed. The split is stored and the pipeline is defined, but nothing has been fitted.')
        if st.button('Change preparation plan'):
            ui.apply_change('prepare',wf.reopen_preparation,'Changing input choices resets later modeling work. Your reserved training and test rows stay the same.')
        show_summary()
        if st.button('Continue to Train & tune',type='primary',icon=':material/arrow_forward:'):
            st.switch_page(st.session_state.pages['train'])
        return
    frame=wf.analysis_df
    recommended=preparation_recommendations(wf)
    target=(wf.problem or {}).get('target')
    rows=[r for r in recommended if r['Column']!=target]
    choices=wf.prepare_draft.setdefault('choices',{r['Column']:r['Use'] for r in rows})
    reasons=wf.prepare_draft.get('reasons',{})
    st.subheader('Which inputs should the model use?')
    st.caption('Recommendations are preselected. Sensitive attributes are off by default; you may change each choice. Confirm that included values would be known at decision time.')
    table=pd.DataFrame([{**r,'Use':choices.get(r['Column'],r['Use']),'Reason':reasons.get(r['Column'],r['Reason'])} for r in rows])
    st.session_state.prepare_editor_columns=table.Column.tolist() if len(table) else []
    editor_key=(wf.accepted_signature,str(wf.split_indices is not None),str(choices))
    if st.session_state.get('prepare_editor_version')!=editor_key:
        st.session_state.pop('prepare_editor',None);st.session_state.prepare_editor_version=editor_key
    st.data_editor(table,key='prepare_editor',hide_index=True,width='stretch',height=min(330,36*(len(table)+1)+4),disabled=['Column','Reason','Sensitive'],on_change=choices_changed,column_config={'Use':st.column_config.CheckboxColumn('Use',required=True),'Reason':st.column_config.TextColumn(width='large')})
    features=[r['Column'] for r in rows if choices.get(r['Column'],r['Use'])]
    if not features:st.warning('Keep at least one input before continuing.')
    with st.expander('How to interpret these choices'):
        st.write('Reference codes can make a model memorize records. Possible leakage is a question about timing, not proof that an input is wrong. Sensitive fields can affect fairness in credit decisions; review your policy before using them.')
        questions=wf._upload_cache.get('summary',{}).get('questions',{}) if wf.split_indices is None else {}
        if not questions:
            from src.dataio import category_question
            questions={c:q for c in frame if (q:=category_question(frame[c]))}
        for c,q in questions.items():st.info(c+': '+q+' Return to Upload to correct the confirmed type.')
    if wf.split_indices is None:
        st.subheader('Reserve the test sample')
        if wf.problem['task']=='Clustering':
            st.info('Clustering groups similar records without a labeled outcome. There is no supervised test sample to reserve here; all rows remain available for exploratory grouping.')
            strategy='Random';date=None
        else:
            dates=ordered_dates(frame,wf.column_types)
            date_options=[c for c in frame if pd.api.types.is_datetime64_any_dtype(frame[c])]
            if dates:st.info('The records appear ordered by date. We recommend training on earlier records and reserving later records to reflect a future decision.')
            strategy=wf.prepare_draft.get('strategy','Date' if dates else 'Random')
            st.session_state.prepare_strategy=strategy
            strategy=st.selectbox('How should rows be divided?',['Random','Date'],key='prepare_strategy',on_change=split_changed,args=('strategy','prepare_strategy'),format_func=lambda v:'Earlier dates for training, later dates for test' if v=='Date' else 'Random 80/20 split')
            date=wf.prepare_draft.get('date_column',dates[0] if dates else (date_options[0] if date_options else None))
            if strategy=='Date':
                if not date_options:st.warning('No confirmed date column is available. Choose Random or correct a date type in Upload.')
                else:
                    st.session_state.prepare_date=date if date in date_options else date_options[0]
                    date=st.selectbox('Date used for the split',date_options,key='prepare_date',on_change=split_changed,args=('date_column','prepare_date'))
            st.caption(f'80% training · 20% test · Fixed random state {RANDOM_STATE}. Classification uses a stratified random split; a date split preserves time order instead. Rows without a target will be removed before splitting.')
        if st.button('Create training split',type='primary',icon=':material/lock:',disabled=not features or (strategy=='Date' and date is None)):
            try:wf.create_split(strategy,date);st.rerun()
            except ValueError as exc:st.error(str(exc))
    else:
        show_summary(features)
        if st.button('Confirm preparation and continue',type='primary',icon=':material/arrow_forward:',disabled=not features):
            try:
                wf.confirm_preparation(features);st.switch_page(st.session_state.pages['train'])
            except ValueError as exc:st.error(str(exc))


def show_summary(features=None):
    features=wf.selected_features if features is None else features
    split=wf.split_indices
    st.subheader('Your reserved samples')
    ui.split_bar(len(split['train']),len(split['test']))
    if wf.problem['task']=='Clustering':st.caption('No labeled outcome: no supervised test sample is reserved for exploratory clustering.')
    else:
        st.caption(f"Removed {split['dropped_target']:,} rows without a target value before the split. Test values remain locked until Final test.")
        if split['strategy']=='Date':st.caption('Earlier dates train; later dates test. Equal dates stay together, so the actual shares may differ slightly from 80/20.')
        else:st.caption(f'Fixed random state {RANDOM_STATE}; classification keeps outcome shares similar through stratification.')
    st.markdown('**Automatic leakage check · training rows only**')
    if wf.prepare_findings:
        for flag in wf.prepare_findings:
            st.warning(f"{flag['column']}: {flag['reason']}")
            st.caption(f"{flag['measure']}: {flag['value']:.3f} · {flag['rows']:,} populated training rows. Recommended off; you can change the input choice above.")
    elif wf.problem['task']=='Clustering':st.caption('There is no target for a supervised leakage check. Review whether the chosen fields support meaningful groups.')
    else:st.caption('No unusually strong associations were found by these checks. This does not rule out leakage; confirm decision-time availability yourself.')
    st.subheader('What happens to each column')
    st.dataframe(column_plan(wf.analysis_df,features or [],wf.column_types),hide_index=True,width='stretch',height=230)
    st.caption('Pipeline defined, not fitted: fill empty values → encode categories → scale numbers. These steps will learn from each training fold only during model selection. The test sample stays untouched.')
    with st.expander('Advanced preparation details'):
        st.write('Numbers: median imputation, then standard scaling. Categories: most frequent imputation, then one-hot encoding with unseen groups ignored. Rare categories below one percent are grouped, with at most one hundred encoded groups per field. All-empty training fields are retained with a neutral fill. Dates, if explicitly included, use seconds from a fixed origin.')
        st.write('No preprocessing has been fitted here. The stored sklearn Pipeline will be cloned and fitted inside training cross-validation, never on the test rows.')
        if st.button('Change the split settings'):
            ui.apply_change('prepare',lambda:wf.invalidate_from('prepare'))

render()
