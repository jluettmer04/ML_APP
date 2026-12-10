"""Native Streamlit views for modeling. Shared shell remains owned by src.ui."""
import streamlit as st
import pandas as pd
import plotly.express as px
from src import ui
from src.eda import style,COLORS
from src.models import registry
from src.training import train_models,leaderboard,recommend,choose_model,importance,cluster_profiles,training_data,scoreboard,too_good,over_time,measures_table,folds_for,FOLDS,available_measures,chosen_measure,LOWER
from src.decision import cutoff_analysis,confirm_cutoff
from src.evaluation import final_test,test_was_used,all_measures,class_measures
from src.explain import SETTINGS,TUNING,DECIDES,setting_text,tuning_table,coefficients,tree_rules
from src.agent_ui import text
from src.report import number


SCORES={'ROC AUC':'ROC AUC, where 0.5 is guessing and 1.0 is perfect','Balanced accuracy':'balanced accuracy, higher is better','RMSE':'typical error (RMSE), lower is better'}


MEANING={'ROC AUC':'How well the model ranks cases. 0.5 is guessing, 1 is perfect.','Accuracy':'Share of correct answers. Misleading when one outcome is rare.','Precision':'Of the flagged records, how many are really cases. Choose this when false alarms are expensive.','Recall':'Of all real cases, how many are found. Choose this when missing a case is expensive.','F1 score':'Balance between precision and recall.','Log loss':'How wrong the stated chances are. Lower is better.','Balanced accuracy':'Average recall over all categories.','RMSE':'Typical error, large misses count more. Lower is better.','MAE':'Average error in the unit of the outcome. Lower is better.','MSE':'Average squared error. Lower is better.','R²':'Share of the differences the model explains. 1 is perfect.'}


def score_table(wf,best=None,measure=None):
    table=measures_table(wf,best,measure)
    if table.empty:return
    # The same number style everywhere, whatever language the browser uses.
    shown={c:'{:,.0f}' if table[c].abs().max()>=1000 else '{:,.3f}' for c in table.columns[1:]}
    config={c:st.column_config.NumberColumn(help=MEANING.get(c)) for c in shown}
    st.dataframe(table.style.format(shown),hide_index=True,width='stretch',column_config=config)


def measures_view(result):
    rows=all_measures(result)
    if not rows:return
    st.markdown('**All measures on the test records**')
    st.dataframe(pd.DataFrame(rows,columns=['Measure','Result','What it means']),hide_index=True,width='stretch',height=36*(len(rows)+1)+4,column_config={'Measure':st.column_config.TextColumn(width=125),'Result':st.column_config.TextColumn(width=85),'What it means':st.column_config.TextColumn(width='large')})


def elbow_chart(record):
    """Score against the setting, for models with one numeric setting. None for all others."""
    import plotly.graph_objects as go
    steps=record['tuning'];names={n for s in steps for n in s['params']}
    if len(names)!=1 or len(steps)<3:return None
    name=names.pop();values=[s['params'][name] for s in steps]
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in values):return None
    word=name.removeprefix('model__');metric=record['metric'];best=next(s for s in steps if s['best'])
    fig=go.Figure(go.Scatter(x=values,y=[s['mean'] for s in steps],error_y=dict(type='data',array=[s['se'] for s in steps],color='#94A3B8',thickness=1.2,width=4),mode='lines+markers',name='Tried',line=dict(color='#94A3B8',width=2),marker=dict(size=8,color='#94A3B8'),hovertemplate='%{x}: %{y:,.3f}<extra></extra>'))
    fig.add_scatter(x=[best['params'][name]],y=[best['mean']],mode='markers',name='Best',marker=dict(size=13,color=COLORS[0],line=dict(color='white',width=2)),hovertemplate='Best %{x}: %{y:,.3f}<extra></extra>')
    style(fig).update_layout(height=320,margin=dict(l=20,r=30,t=20,b=20),legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0))
    fig.update_xaxes(title=SETTINGS.get(word,word),type='log' if word in ('C','alpha','alpha_ratio') else 'linear',tickvals=values,ticktext=[f'{v:g}' for v in values]);fig.update_yaxes(title=metric+(' · lower is better' if metric in LOWER else ' · higher is better'))
    return fig


def tuning_view(wf,key):
    record=wf.trained_results[key];steps=record.get('tuning') or []
    st.write(TUNING.get(key,'')+' FinSight tried every setting in the same cross-validation and kept the best one.' if len(steps)>1 else TUNING.get(key,''))
    if len(steps)>1:
        metric=record['metric'];table=pd.DataFrame([{'Setting':setting_text(s['params']),'Score':s['mean'],'Error':s['se'],'Choice':'Best' if s['best'] else 'Tried'} for s in steps])
        fig=px.scatter(table,x='Score',y='Setting',error_x='Error',color='Choice',color_discrete_map={'Best':COLORS[0],'Tried':'#94A3B8'},category_orders={'Setting':table.Setting.tolist()})
        fig.update_traces(marker_size=11);style(fig).update_layout(height=110+32*len(table),margin=dict(l=20,r=30,t=20,b=20),legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0))
        fig.update_yaxes(title=None);fig.update_xaxes(title=metric+(' · lower is better' if metric in LOWER else ' · higher is better'))
        curve=elbow_chart(record)
        if curve is not None:st.caption('How the score changes with the setting. Look for the elbow, the point after which the curve is almost flat. A flat curve means that the exact value hardly matters.')
        st.plotly_chart(fig if curve is None else curve,width='stretch',key='tuning_chart',config={'displayModeBar':False})


def decision_view(wf,key):
    record=wf.trained_results[key]
    table=coefficients(record);rules=tree_rules(record)
    if table is not None:
        odds='Odds ratio' in table
        st.write('The model adds up one effect per column.'+(' An odds ratio above 1 raises the chance, below 1 lowers it.' if odds else ''))
        st.dataframe(table,hide_index=True,width='stretch',column_config={'Effect':st.column_config.NumberColumn(format='%.3f'),'Odds ratio':st.column_config.NumberColumn(format='%.2f')})
        st.caption('For a number, the effect is for one standard deviation more. For a category, it is for records in that category. The strongest 12 effects are shown.')
    elif rules:
        st.write('The model asks one question after another. These are its first three levels.')
        st.code('\n'.join(rules),language=None)
        st.caption('The percentage is the share of training records with the outcome.' if record['metric']=='ROC AUC' else 'Learned from training records only.')
    else:st.write(DECIDES.get(key,'This model has no single formula to show. See What matters most.'))


def score_chart(wf,best,measure=None):
    import plotly.graph_objects as go
    table=scoreboard(wf,None,measure)[::-1];name=table.columns[1];label=wf.trained_results[best]['label']
    fig=go.Figure(go.Bar(x=table[name],y=table.Model,orientation='h',error_x=dict(type='data',array=table['Uncertainty (±)'],color=COLORS[1],thickness=1.5,width=4),marker_color=[COLORS[0] if m==label else '#B8C4D0' for m in table.Model],hovertemplate='%{y}: %{x:,.3f}<extra></extra>'))
    style(fig).update_layout(height=90+36*len(table),margin=dict(l=20,r=30,t=20,b=20));fig.update_xaxes(title=name+(' · lower is better' if (measure or name) in LOWER or 'RMSE' in name else ' · higher is better'))
    st.plotly_chart(fig,width='stretch',key='model_cv_chart',config={'displayModeBar':False})


def factor_chart(factors):
    data=pd.DataFrame(factors)[::-1]
    fig=style(px.bar(data,x='Importance',y='Column',orientation='h',color_discrete_sequence=COLORS))
    fig.update_layout(height=80+30*len(data),margin=dict(l=20,r=30,t=20,b=20));fig.update_yaxes(title=None);fig.update_xaxes(title='Importance')
    st.plotly_chart(fig,width='stretch',key='compare_factors',config={'displayModeBar':False})


def regression_result(wf,result):
    import plotly.graph_objects as go
    target=wf.problem['target']
    ui.metrics([('Average error (MAE)',number(result['mae'])),('Typical error (RMSE)',number(result['rmse'])),('Explained (R²)','Undefined' if result['r2'] is None else f"{result['r2']:.2f}")])
    if result['r2'] is not None and result['r2']<=0:st.warning('**R² is below zero:** the predictions miss these records by more than their own average would. This often happens when the test covers a period the model has never seen. Do not rely on this model yet.')
    else:st.markdown(f"On average, the prediction of **{text(target)}** is off by **{number(result['mae'])}**.")
    points=result.get('points')
    if not points:return
    low=min(points['actual']+points['predicted']);high=max(points['actual']+points['predicted'])
    fig=go.Figure()
    fig.add_scatter(x=[low,high],y=[low,high],mode='lines',name='Perfect prediction',line=dict(color='#94A3B8',dash='dash',width=1.5),hoverinfo='skip')
    fig.add_scatter(x=points['actual'],y=points['predicted'],mode='markers',name='Test records',marker=dict(size=8,color=COLORS[0],opacity=.65,line=dict(color='white',width=1)),hovertemplate='Actual: %{x:,.2f}<br>Predicted: %{y:,.2f}<extra></extra>')
    style(fig).update_layout(height=400,margin=dict(l=20,r=30,t=20,b=20),legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0))
    fig.update_xaxes(title='Actual '+target);fig.update_yaxes(title='Predicted '+target)
    fit,errors=st.tabs(['Predicted and actual','Errors'])
    with fit:
        st.plotly_chart(fig,width='stretch',key='test_points',config={'displayModeBar':False})
        st.caption('Each dot is one test record. The closer to the dashed line, the better the prediction.')
    with errors:
        miss=go.Figure();miss.add_hline(y=0,line_dash='dash',line_color='#94A3B8')
        miss.add_scatter(x=points['predicted'],y=[a-p for a,p in zip(points['actual'],points['predicted'])],mode='markers',marker=dict(size=8,color=COLORS[0],opacity=.65,line=dict(color='white',width=1)),hovertemplate='Predicted: %{x:,.2f}<br>Error: %{y:,.2f}<extra></extra>')
        style(miss).update_layout(height=400,margin=dict(l=20,r=30,t=20,b=20),showlegend=False);miss.update_xaxes(title='Predicted '+target);miss.update_yaxes(title='Error (actual minus predicted)')
        st.plotly_chart(miss,width='stretch',key='test_errors',config={'displayModeBar':False})
        st.caption('Dots should spread evenly around the dashed line. A curve or funnel means the model misses a pattern.')
    measures_view(result)


def run_with_progress(wf,keys):
    with st.status('Checking models on training data…',expanded=True) as status:
        bar=st.progress(0.)
        def update(message,done,total):
            st.write(message);bar.progress(min(1.,done/total))
        train_models(wf,keys,update)
        status.update(label='Training checks complete',state='complete',expanded=False)


def render_train():
    wf=st.session_state.wf
    if not wf.is_unlocked('train'):ui.placeholder('train');return
    ui.header('Which models learn useful patterns?','Start the training. FinSight tests several models for you.' if not wf.is_complete('train') else 'Training is done. Continue to compare the results.',6)
    cluster=wf.problem['task']=='Clustering';frozen=test_was_used(wf)
    if frozen:st.info('Final test has been revealed. Training and model selection are now locked for this held-out sample.')
    if cluster:
        st.caption('K-Means tries two through eight groups. The elbow shows remaining within-group variation; silhouette measures how clearly groups separate. These are exploratory checks, not prediction accuracy.')
        keys=[]
    else:
        models=registry(wf.problem['task']);options=[k for k in models if k!='baseline']
        selected=wf.train_settings.get('keys',options)
        selected=[k for k in selected if k in options]
        st.session_state.train_model_keys=selected
        def changed():wf.train_settings['keys']=list(st.session_state.train_model_keys)
        keys=st.multiselect('Models to compare',options,key='train_model_keys',format_func=lambda k:models[k].label,on_change=changed,disabled=frozen)
        _,_,_,metric=training_data(wf)
        st.session_state.train_folds=folds_for(wf)
        def refold():wf.train_settings['folds']=st.session_state.train_folds
        folds=st.selectbox('Cross-validation folds',FOLDS,key='train_folds',on_change=refold,disabled=frozen,format_func=lambda n:f'{n} folds'+(' (recommended)' if n==5 else ' (faster)' if n==3 else ' (slower, steadier)'),help='The training data is cut into this many parts. Each part is used once to check a model that learned from the others. Click Train again after a change.')
        st.caption(f'Each model is checked with {folds}-fold cross-validation and tuned automatically. Score: {SCORES[metric]}. A simple baseline is always included for comparison.'+(' Your records are ordered over time, so every check learns from earlier records and predicts later ones.' if over_time(wf) else ''))
        if len(wf.analysis_df)>10000:st.info('Tuning uses a reproducible 10,000-row training sample. The final fit and cutoff predictions use all training rows.')
    done=wf.is_complete('train');slot=st.container()
    if done and slot.button('Train again',disabled=frozen,icon=':material/model_training:'):start=True
    else:start=False
    body=st.container()
    if done:
        if ui.next_button('train'):st.switch_page(st.session_state.pages['compare'])
    elif ui.next_button('train','Find groups' if cluster else 'Train selected models',disabled=frozen or not (cluster or keys),hint='Choose at least one model.',icon=':material/model_training:'):start=True
    if start:
        try:
            with slot:changed_now=ui.apply_change('train',lambda:run_with_progress(wf,keys))
            if changed_now:st.rerun()
        except ValueError as exc:slot.error(str(exc))
    if wf.trained_results:
        with body:
            trained=sum(r['status']=='ok' for r in wf.trained_results.values())
            if cluster:st.success(f'Done. FinSight tried {trained} different numbers of groups. You see and compare them in the next step.',icon=':material/check_circle:')
            elif trained:
                st.success(f"Done. {trained} models are trained and tuned, including the simple baseline. You see and compare the scores in the next step.",icon=':material/check_circle:')
                st.markdown('**Best setting of each model**')
                st.dataframe(tuning_table(wf),hide_index=True,width='stretch',column_config={'Model':st.column_config.TextColumn(width=140),'Settings tried':st.column_config.NumberColumn(width=90),'Best setting':st.column_config.TextColumn(width='large')})
            for record in wf.trained_results.values():
                if record['status']=='failed':st.warning(record['label']+': '+record['reason'])


def cluster_charts(wf):
    records=[r for r in wf.trained_results.values() if r['status']=='ok' and 'k' in r]
    if not records:return
    table=pd.DataFrame([{k:r[k] for k in ['k','inertia','silhouette']} for r in records])
    a,b=st.columns(2)
    with a:st.plotly_chart(style(px.line(table,x='k',y='inertia',markers=True,labels={'k':'Number of groups','inertia':'Within-group variation'},color_discrete_sequence=COLORS)),width='stretch',key='cluster_elbow')
    with b:st.plotly_chart(style(px.line(table,x='k',y='silhouette',markers=True,labels={'k':'Number of groups','silhouette':'Silhouette (higher is clearer)'},color_discrete_sequence=COLORS)),width='stretch',key='cluster_silhouette')
    st.caption('Silhouette uses at most 2,000 reproducibly sampled rows; K-Means fits all prepared rows.')


def render_compare():
    wf=st.session_state.wf
    if not wf.is_unlocked('compare'):ui.placeholder('compare');return
    ui.header('Which model should we use?','Check the recommendation, then confirm a model.',7)
    good=[k for k,r in wf.trained_results.items() if r['status']=='ok']
    if not good:st.info('Return to Train & tune and complete a model.');ui.next_button('compare',disabled=True,hint='Train a model first.');return
    cluster=wf.problem['task']=='Clustering';frozen=test_was_used(wf)
    suggested=recommend(wf)
    if cluster:
        cluster_charts(wf);st.caption('The suggested group count has the highest measured silhouette; choose the count that also makes useful business groups. Cutoff and supervised Final test will be skipped.')
    else:
        with st.container(border=True,key='insight'):
            st.markdown(f":material/star: **Recommended: {wf.trained_results[suggested]['label']}**")
            if suggested=='baseline':st.write('No model clearly beats a simple guess, so there is no reliable pattern to use yet. Try other inputs in Prepare, or a different question.')
            else:st.write('It is the simplest model that is about as good as the best one. Simple models are easier to explain and usually hold up better on new data.')
        options=available_measures(wf);measure=chosen_measure(wf)
        if len(options)>1:
            st.session_state.compare_measure=measure
            def by():wf.train_settings['measure']=st.session_state.compare_measure;wf.compare_draft=None
            st.selectbox('Compare the models by',options,key='compare_measure',on_change=by,disabled=frozen)
            st.caption(MEANING.get(measure,''))
        score_chart(wf,suggested,measure)
        score_table(wf,suggested,measure)
        if 'Precision' in options:st.caption('Accuracy, precision, recall and F1 use a cutoff of 0.5 here. You set the real cutoff in the next step.')
        with st.expander('How FinSight compares models'):
            st.write(f"Each score is the average of {wf.trained_results[suggested].get('folds',5)} checks on parts" ' of the training data that the model had not learned from. The line on each bar shows the uncertainty (one standard error). FinSight picks the simplest model within one standard error of the best. '+('For '+', '.join(low[:-1])+(' and ' if low[:-1] else '')+low[-1]+', lower is better. For all other scores, higher is better. ' if (low:=[m for m in options if m in LOWER]) else 'For every score, higher is better. ')+'The final test comes later.')
    value=wf.chosen_model if frozen and wf.chosen_model in good else wf.compare_draft if wf.compare_draft in good else wf.chosen_model if wf.chosen_model in good else suggested
    st.session_state.compare_model_key=value
    def changed():wf.compare_draft=st.session_state.compare_model_key
    selected=st.selectbox('Group count' if cluster else 'Model to take forward',good,key='compare_model_key',format_func=lambda k:wf.trained_results[k]['label'],on_change=changed,disabled=frozen)
    if cluster:st.dataframe(pd.DataFrame(cluster_profiles(wf,selected)),hide_index=True,width='stretch')
    else:
        st.subheader('Look inside this model')
        matters,tuned,decides=st.tabs(['What matters most','How it was tuned','How it decides'])
        with tuned:tuning_view(wf,selected)
        with decides:
            try:decision_view(wf,selected)
            except Exception:st.info('The inner workings of this model cannot be shown.')
        try:
            with matters:
                with st.spinner('Checking factors on training rows…'):factors=importance(wf,selected)
                factor_chart(factors)
                st.caption('How much worse the model gets when one column is scrambled (permutation importance, training rows only). This shows a pattern, not a cause.')
            if too_good(wf,selected):st.warning('**Almost too good to be true.** One of these columns may already contain the answer: '+text(', '.join(r['Column'] for r in factors[:3]))+'. If you would not know them yet when you decide, go back to Prepare and leave them out.',icon=':material/warning:')
        except Exception:matters.info('Factor importance could not be calculated for this model. Its validation results remain available.')
    if frozen:
        st.info('The chosen model is fixed because Final test has already been revealed.')
        if ui.next_button('compare'):st.switch_page(st.session_state.pages['cutoff'])
    elif ui.next_button('compare','Use these groups and continue' if cluster else 'Confirm model and continue'):
        try:
            def accept():
                choose_model(wf,selected)
                if cluster:confirm_cutoff(wf);final_test(wf)
            if ui.apply_change('compare',accept):st.switch_page(st.session_state.pages['predict'] if cluster else st.session_state.pages['cutoff'])
        except ValueError as exc:st.error(str(exc))


def render_cutoff():
    wf=st.session_state.wf
    if not wf.is_unlocked('cutoff'):ui.placeholder('cutoff');return
    ui.header('When should a case be flagged?','Say what mistakes cost you, then use the cheapest cutoff.',8)
    _,_,_,metric=training_data(wf);binary=metric=='ROC AUC';frozen=test_was_used(wf)
    if not binary:
        st.info('Groups need no cutoff and no final test, so you can go straight on.' if wf.problem['task']=='Clustering' else 'A cutoff is only needed for yes or no outcomes, so you can go straight to the final test.')
        if ui.next_button('cutoff'):
            try:
                if not wf.is_complete('cutoff'):confirm_cutoff(wf)
                if wf.problem['task']=='Clustering':final_test(wf)
                st.switch_page(st.session_state.pages['predict'] if wf.problem['task']=='Clustering' else st.session_state.pages['test'])
            except ValueError as exc:st.error(str(exc))
        return
    costs=wf.costs or wf.cutoff_settings or {'missed_event':5.,'false_alarm':1.}
    with st.form('cutoff_cost_form'):
        a,b=st.columns(2)
        miss=a.number_input('Cost of a missed case',help='For example a customer who defaults but was not flagged.',min_value=0.,value=float(costs['missed_event']),disabled=frozen)
        alarm=b.number_input('Cost of a false alarm',help='For example a good customer who was flagged for review.',min_value=0.,value=float(costs['false_alarm']),disabled=frozen)
        calculate=st.form_submit_button('Find the cheapest cutoff',type='secondary' if wf.cutoff_draft else 'primary',disabled=frozen)
    if calculate:
        try:
            with st.spinner('Testing every possible cutoff…'):analysis=cutoff_analysis(wf,miss,alarm)
            wf.cutoff_settings={'missed_event':miss,'false_alarm':alarm};wf.cutoff_draft=analysis
        except ValueError as exc:st.error(str(exc))
        except Exception:st.error('Out-of-fold predictions could not complete. Return to Compare and choose another suitable model.')
    analysis=wf.cutoff_draft
    if analysis:
        curve=analysis['curve'];best=analysis['best'];reference=analysis['reference']
        with st.container(border=True,key='insight'):
            if best['Cutoff']>1:st.markdown('**At these costs, flagging nobody is cheapest.**')
            else:st.markdown(f"**Flag a case when its chance is {best['Cutoff']:.0%} or higher.**")
            saving=1-best['Total cost']/reference['Total cost'] if reference['Total cost'] else 0
            st.write(f"That makes mistakes {saving:.0%} cheaper than the usual cutoff of 50%." if saving>.005 else 'That costs about the same as the usual cutoff of 50%.')
        view=curve.iloc[::max(1,len(curve)//500)]
        fig=px.line(view,x='Cutoff',y='Cost per row',labels={'Cost per row':'Average cost per case'},color_discrete_sequence=COLORS)
        fig.add_vline(x=best['Cutoff'],line_color=COLORS[0],annotation_text='Cheapest')
        fig.add_vline(x=.5,line_dash='dash',line_color=COLORS[1],annotation_text='Usual 0.5')
        st.plotly_chart(style(fig),width='stretch',key='cutoff_cost_chart')
        st.dataframe(pd.DataFrame([{'Rule':'Cheapest cutoff',**best},{'Rule':'Usual cutoff 0.5',**reference}]).rename(columns={'Missed events':'Missed cases','Cost per row':'Average cost per case'}),hide_index=True,width='stretch')
        st.caption('Calculated on training rows only. Each chance comes from a model that had not seen that row (out-of-fold predictions).')
    elif wf.cutoff_result:
        st.write(f'Your cutoff is {wf.cutoff:.0%}.')
    else:st.caption('Example: 5 and 1 means that missing a case hurts five times as much as a false alarm.')
    if frozen:
        st.info('The final test is done, so the model and cutoff are locked.')
        if ui.next_button('cutoff'):st.switch_page(st.session_state.pages['test'])
    elif ui.next_button('cutoff','Use this cutoff and continue',disabled=analysis is None,hint='Find the cheapest cutoff first.',icon=':material/lock:'):
        try:
            if ui.apply_change('cutoff',lambda:confirm_cutoff(wf,analysis)):st.switch_page(st.session_state.pages['test'])
        except ValueError as exc:st.error(str(exc))


def test_curves(result):
    """ROC and precision-recall charts, with the fixed cutoff and 0.5 marked on each curve."""
    import plotly.graph_objects as go
    chosen=result['chosen_cutoff'];rules=[('Your cutoff',chosen,'circle',COLORS[1])]
    if abs(chosen['cutoff']-.5)>1e-9:rules.append(('Cutoff 0.5',result['reference_cutoff'],'diamond',COLORS[2]))
    (tn,fp),(fn,tp)=chosen['confusion_matrix'];rate=(tp+fn)/result['rows']
    def chart(points,guess,x,y,place):
        fig=go.Figure()
        fig.add_scatter(x=[0,1],y=guess,mode='lines',name='Guessing',line=dict(color='#94A3B8',dash='dash',width=1.5),hoverinfo='skip')
        fig.add_scatter(x=points['x'],y=points['y'],mode='lines',name='Model',line=dict(color=COLORS[0],width=2),hovertemplate=f'{x}: %{{x:.1%}}<br>{y}: %{{y:.1%}}<extra></extra>')
        for name,rule,symbol,color in rules:
            spot=place(rule)
            if spot:fig.add_scatter(x=[spot[0]],y=[spot[1]],mode='markers',name=name,marker=dict(size=12,symbol=symbol,color=color,line=dict(color='white',width=2)),hovertemplate=f'{name}<br>{x}: %{{x:.1%}}<br>{y}: %{{y:.1%}}<extra></extra>')
        style(fig).update_layout(height=380,margin=dict(l=20,r=30,t=20,b=20),legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0))
        fig.update_xaxes(title=x,range=[-.02,1.02],tickformat='.0%');fig.update_yaxes(title=y,range=[-.02,1.04],tickformat='.0%')
        return fig
    def on_roc(rule):
        (tn,fp),(fn,tp)=rule['confusion_matrix'];return fp/(fp+tn),rule['recall']
    def on_pr(rule):
        (tn,fp),(fn,tp)=rule['confusion_matrix'];return (rule['recall'],rule['precision']) if tp+fp else None
    left,right=st.tabs(['ROC curve','Precision-recall curve'])
    with left:
        st.plotly_chart(chart(result['curves']['roc'],[0,1],'False alarms among all other cases','Cases found (recall)',on_roc),width='stretch',key='test_roc',config={'displayModeBar':False})
        st.caption(f"The closer to the top left, the better. The area under this curve is the AUC: {result['auc']:.3f}. Guessing scores 0.5.")
    with right:
        st.plotly_chart(chart(result['curves']['pr'],[rate,rate],'Cases found (recall)','Flagged cases that are right (precision)',on_pr),width='stretch',key='test_pr',config={'displayModeBar':False})
        st.caption(f"The closer to the top right, the better. Flagging at random would be right {rate:.1%} of the time, which is how common these cases are.")


def accuracy_note(result,costs):
    """Accuracy misleads when one outcome is common, so always show what guessing would reach."""
    (tn,fp),(fn,tp)=result['chosen_cutoff']['confusion_matrix'];guess=max(tn+fp,fn+tp)/result['rows']
    note=f'Always guessing the more common outcome would already be right {guess:.1%} of the time, so accuracy alone says little. '
    if costs and costs['missed_event']!=costs['false_alarm']:note+=f"It also counts every mistake the same, while you said a missed case costs {costs['missed_event']:g} and a false alarm {costs['false_alarm']:g}. That is why the cutoff is based on cost."
    return note


def render_final_test():
    wf=st.session_state.wf
    if not wf.is_unlocked('test'):ui.placeholder('test');return
    ui.header('How good is the model on new data?','Run the test once. It uses records the model has never seen.' if wf.test_result is None else 'Read the result, then continue to predictions.',9)
    if wf.problem['task']=='Clustering':
        st.info('Groups have no right or wrong answer, so there is no final test.')
        if ui.next_button('test'):
            final_test(wf);st.switch_page(st.session_state.pages['predict'])
        return
    if wf.test_result is None:
        st.info('This can be done only once. If you could try again and again, the result would no longer be fair.')
        if test_was_used(wf):st.warning('This held-out sample has already been used. Repeat evaluation is blocked.')
        if ui.next_button('test','Run final test once',disabled=test_was_used(wf),hint='The test was already used.',icon=':material/verified:'):
            try:
                with st.spinner('Testing the model on the locked rows…'):final_test(wf)
                st.rerun()
            except ValueError as exc:st.error(str(exc))
            except Exception:st.error('The chosen pipeline could not fit the training data. The test was not opened if fitting failed.')
        return
    result=wf.test_result
    if result.get('failed'):st.error(result['notice']);ui.next_button('test',disabled=True,hint='The test could not be completed.');return
    weaker=result['comparison'].startswith('The model did worse') or result.get('score') is None
    (st.warning if weaker else st.success)(result['comparison'],icon=':material/trending_down:' if weaker else ':material/check_circle:')
    if too_good(wf,wf.chosen_model):st.warning('This is almost too good to be true. One of the inputs may already contain the answer.',icon=':material/warning:')
    if weaker and wf.split_indices.get('strategy')=='Date':st.info('Your test uses the latest records. Forecasting the future is harder than filling in the past, so some drop is normal.')
    if result.get('notice'):st.info(result['notice'])
    if result['metric']=='ROC AUC':
        chosen=result['chosen_cutoff'];reference=result['reference_cutoff']
        ui.metrics([('Test AUC','Undefined' if result['auc'] is None else f"{result['auc']:.3f}"),('Accuracy',f"{chosen['accuracy']:.1%}"),('F1 score',f"{chosen['f1']:.3f}"),('Cases found (recall)',f"{chosen['recall']:.1%}")])
        st.caption(accuracy_note(result,wf.costs))
        if result.get('curves'):test_curves(result)
        columns={'Accuracy':'accuracy','Precision':'precision','Recall':'recall','F1 score':'f1'}
        table=pd.DataFrame([{'Rule':name,'Cutoff':m['cutoff'],**{title:m[key] for title,key in columns.items()}} for name,m in [('Your cutoff',chosen),('Cutoff 0.5',reference)]])
        st.dataframe(table,hide_index=True,width='stretch',column_config={'Cutoff':st.column_config.NumberColumn(format='%.3f'),'F1 score':st.column_config.NumberColumn(format='%.3f'),**{c:st.column_config.NumberColumn(format='percent') for c in ('Accuracy','Precision','Recall')}})
        from src.scoring import label as plain
        event=plain(wf.problem['event_value']);a,b=st.columns(2)
        for slot,metrics,label in [(a,chosen,'Your cutoff'),(b,reference,'Cutoff 0.5')]:
            with slot:
                st.markdown('**Right and wrong · '+label+'**')
                st.dataframe(pd.DataFrame(metrics['confusion_matrix'],index=[f'Actually not {event}',f'Actually {event}'],columns=['Not flagged','Flagged']),width='stretch')
        measures_view(result)
    elif result['metric']=='RMSE':regression_result(wf,result)
    else:
        ui.metrics([('Test balanced accuracy',f"{result['balanced_accuracy']:.3f}"),('Accuracy',f"{result['accuracy']:.1%}"),('F1 score (average)',f"{result['f1']:.3f}")])
        st.dataframe(pd.DataFrame(result['confusion_matrix'],index=result['class_tokens'],columns=result['class_tokens']),width='stretch')
        st.markdown('**Each category**');st.dataframe(pd.DataFrame(class_measures(result)),hide_index=True,width='stretch',column_config={c:st.column_config.NumberColumn(format='percent') for c in ('Precision','Recall')}|{'F1 score':st.column_config.NumberColumn(format='%.3f')})
        measures_view(result)
    st.caption(f"{result['metric']} during training: {number(result['cv_mean'])} (± {number(result['cv_se'])}). On new data: {number(result['score'])}. About as well means at most 0.05 lower, or an RMSE at most 15% higher.")
    if ui.next_button('test','Continue to predictions'):st.switch_page(st.session_state.pages['predict'])


def render_decision_route(default):
    # Support both the current positional router and a later explicit filename mapping.
    from urllib.parse import urlsplit
    route=urlsplit(st.context.url or '').path.rstrip('/').rsplit('/',1)[-1]
    route=route if route in ('cutoff','test') else default
    (render_cutoff if route=='cutoff' else render_final_test)()
