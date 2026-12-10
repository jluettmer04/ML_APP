"""Native Streamlit views for modeling. Shared shell remains owned by src.ui."""
import streamlit as st
import pandas as pd
import plotly.express as px
from src import ui
from src.eda import style,COLORS
from src.models import registry
from src.training import train_models,leaderboard,recommend,choose_model,importance,cluster_profiles,training_data,scoreboard,too_good,over_time
from src.decision import cutoff_analysis,confirm_cutoff
from src.evaluation import final_test,test_was_used
from src.agent_ui import text
from src.report import number


SCORES={'ROC AUC':'ROC AUC, where 0.5 is guessing and 1.0 is perfect','Balanced accuracy':'balanced accuracy, higher is better','RMSE':'typical error (RMSE), lower is better'}


def score_table(wf,best=None):
    table=scoreboard(wf,best)
    if table.empty:return
    big=table.iloc[:,1].abs().max()>=1000
    if big:table=table.round(0)
    st.dataframe(table,hide_index=True,width='stretch',column_config={c:st.column_config.NumberColumn(format='localized' if big else '%.3f') for c in table.columns[1:]})


def score_chart(wf,best):
    import plotly.graph_objects as go
    table=scoreboard(wf)[::-1];name=table.columns[1];label=wf.trained_results[best]['label']
    fig=go.Figure(go.Bar(x=table[name],y=table.Model,orientation='h',error_x=dict(type='data',array=table['Uncertainty (±)'],color=COLORS[1],thickness=1.5,width=4),marker_color=[COLORS[0] if m==label else '#B8C4D0' for m in table.Model],hovertemplate='%{y}: %{x:,.3f}<extra></extra>'))
    style(fig).update_layout(height=90+36*len(table),margin=dict(l=20,r=30,t=20,b=20));fig.update_xaxes(title=name+(' · lower is better' if 'RMSE' in name else ' · higher is better'))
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
    if result['r2'] is not None and result['r2']<=0:st.warning('Always guessing the average would have been at least as good. Do not rely on this model yet.')
    else:st.markdown(f"On average, the prediction of **{text(target)}** is off by **{number(result['mae'])}**.")
    points=result.get('points')
    if not points:return
    low=min(points['actual']+points['predicted']);high=max(points['actual']+points['predicted'])
    fig=go.Figure()
    fig.add_scatter(x=[low,high],y=[low,high],mode='lines',name='Perfect prediction',line=dict(color='#94A3B8',dash='dash',width=1.5),hoverinfo='skip')
    fig.add_scatter(x=points['actual'],y=points['predicted'],mode='markers',name='Test records',marker=dict(size=8,color=COLORS[0],opacity=.65,line=dict(color='white',width=1)),hovertemplate='Actual: %{x:,.2f}<br>Predicted: %{y:,.2f}<extra></extra>')
    style(fig).update_layout(height=400,margin=dict(l=20,r=30,t=20,b=20),legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0))
    fig.update_xaxes(title='Actual '+target);fig.update_yaxes(title='Predicted '+target)
    st.markdown('**Predicted and actual values**');st.plotly_chart(fig,width='stretch',key='test_points',config={'displayModeBar':False})
    st.caption('Each dot is one test record. The closer to the dashed line, the better the prediction.')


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
    ui.header('Which models learn useful patterns?','Start the training. FinSight tests several models for you.' if not wf.is_complete('train') else 'Look at the scores, then continue.',6)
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
        st.caption(f'Each model is checked with five-fold cross-validation and tuned automatically. Score: {SCORES[metric]}. A simple baseline is always included for comparison.'+(' Your records are ordered over time, so every check learns from earlier records and predicts later ones.' if over_time(wf) else ''))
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
            if cluster:cluster_charts(wf)
            else:score_table(wf)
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
        score_chart(wf,suggested)
        score_table(wf,suggested)
        with st.expander('How FinSight compares models'):
            st.write('Each score is the average of five checks on parts of the training data that the model had not learned from. The line on each bar shows the uncertainty (one standard error). FinSight picks the simplest model within one standard error of the best. RMSE is better when lower; the other scores are better when higher. The final test comes later.')
    value=wf.chosen_model if frozen and wf.chosen_model in good else wf.compare_draft if wf.compare_draft in good else wf.chosen_model if wf.chosen_model in good else suggested
    st.session_state.compare_model_key=value
    def changed():wf.compare_draft=st.session_state.compare_model_key
    selected=st.selectbox('Group count' if cluster else 'Model to take forward',good,key='compare_model_key',format_func=lambda k:wf.trained_results[k]['label'],on_change=changed,disabled=frozen)
    if cluster:st.dataframe(pd.DataFrame(cluster_profiles(wf,selected)),hide_index=True,width='stretch')
    else:
        st.subheader('What matters most to this model')
        try:
            with st.spinner('Checking factors on training rows…'):factors=importance(wf,selected)
            factor_chart(factors)
            st.caption('How much worse the model gets when one column is scrambled (permutation importance, training rows only). This shows a pattern, not a cause.')
            if too_good(wf,selected):st.warning('**Almost too good to be true.** One of these columns may already contain the answer: '+text(', '.join(r['Column'] for r in factors[:3]))+'. If you would not know them yet when you decide, go back to Prepare and leave them out.',icon=':material/warning:')
        except Exception:st.info('Factor importance could not be calculated for this model. Its validation results remain available.')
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
    elif result['metric']=='RMSE':regression_result(wf,result)
    else:
        ui.metrics([('Test balanced accuracy',f"{result['balanced_accuracy']:.3f}"),('Accuracy',f"{result['accuracy']:.1%}"),('F1 score (average)',f"{result['f1']:.3f}")])
        st.dataframe(pd.DataFrame(result['confusion_matrix'],index=result['class_tokens'],columns=result['class_tokens']),width='stretch')
    st.caption(f"{result['metric']} during training: {number(result['cv_mean'])} (± {number(result['cv_se'])}). On new data: {number(result['score'])}. About as well means at most 0.05 lower, or an RMSE at most 15% higher.")
    if ui.next_button('test','Continue to predictions'):st.switch_page(st.session_state.pages['predict'])


def render_decision_route(default):
    # Support both the current positional router and a later explicit filename mapping.
    from urllib.parse import urlsplit
    route=urlsplit(st.context.url or '').path.rstrip('/').rsplit('/',1)[-1]
    route=route if route in ('cutoff','test') else default
    (render_cutoff if route=='cutoff' else render_final_test)()
