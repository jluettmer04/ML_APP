"""Native Streamlit views for modeling. Shared shell remains owned by src.ui."""
import streamlit as st
import pandas as pd
import plotly.express as px
from src import ui
from src.eda import style,COLORS
from src.models import registry
from src.training import train_models,leaderboard,recommend,choose_model,importance,cluster_profiles,training_data
from src.decision import cutoff_analysis,confirm_cutoff
from src.evaluation import final_test,test_was_used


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
    ui.header('Which models learn useful patterns?','Compare simple and flexible models using training data, while the final test stays locked.',6)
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
        st.caption(f'Five folds · {metric} · At most eight settings per model · A simple baseline is always included. Preprocessing is fitted separately inside each fold.')
        if len(wf.analysis_df)>10000:st.info('Tuning uses a reproducible 10,000-row training sample. The final fit and cutoff predictions use all training rows.')
    label='Find customer groups' if cluster else 'Train selected models'
    if st.button(label,type='secondary' if wf.is_complete('train') else 'primary',disabled=frozen,icon=':material/model_training:'):
        try:
            if ui.apply_change('train',lambda:run_with_progress(wf,keys)):st.rerun()
        except ValueError as exc:st.error(str(exc))
    if wf.trained_results:
        if cluster:cluster_charts(wf)
        else:st.dataframe(leaderboard(wf).drop(columns=['Key']),hide_index=True,width='stretch')
        for record in wf.trained_results.values():
            if record['status']=='failed':st.warning(record['label']+': '+record['reason'])
    if wf.is_complete('train') and st.button('Continue to Compare',type='primary',icon=':material/arrow_forward:'):
        st.switch_page(st.session_state.pages['compare'])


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
    ui.header('Choose the model to take forward','Review training validation evidence, then fix one model before deciding its rule and opening the test.',7)
    good=[k for k,r in wf.trained_results.items() if r['status']=='ok']
    if not good:st.info('Return to Train & tune and complete a model.');return
    cluster=wf.problem['task']=='Clustering';frozen=test_was_used(wf)
    suggested=recommend(wf)
    if cluster:
        cluster_charts(wf);st.caption('The suggested group count has the highest measured silhouette; choose the count that also makes useful business groups. Cutoff and supervised Final test will be skipped.')
    else:
        table=leaderboard(wf);st.dataframe(table.drop(columns=['Key']),hide_index=True,width='stretch')
        chart=table[table.Status=='ok']
        st.plotly_chart(style(px.bar(chart,x='Model',y='CV mean',error_y='Standard error',labels={'CV mean':'Mean training CV '+str(chart.Metric.iloc[0])},color_discrete_sequence=COLORS)),width='stretch',key='model_cv_chart')
        st.info(f"Recommended: {wf.trained_results[suggested]['label']}. It is the simplest model whose mean is within one standard error of the best model; prefer less complexity when validation results are similar.")
        st.caption('Simplicity order: baseline, linear/logistic models, penalized linear models, a single tree, then ensembles. Error bars show standard error across five folds. RMSE is better when lower; the other scores are better when higher. These are tuning CV estimates, not a final independent performance claim.')
    value=wf.chosen_model if frozen and wf.chosen_model in good else wf.compare_draft if wf.compare_draft in good else wf.chosen_model if wf.chosen_model in good else suggested
    st.session_state.compare_model_key=value
    def changed():wf.compare_draft=st.session_state.compare_model_key
    selected=st.selectbox('Group count' if cluster else 'Model to take forward',good,key='compare_model_key',format_func=lambda k:wf.trained_results[k]['label'],on_change=changed,disabled=frozen)
    if cluster:st.dataframe(pd.DataFrame(cluster_profiles(wf,selected)),hide_index=True,width='stretch')
    else:
        st.subheader('Ten most important factors')
        try:
            with st.spinner('Checking factors on training rows…'):factors=importance(wf,selected)
            st.dataframe(pd.DataFrame(factors),hide_index=True,width='stretch')
            st.caption('Training-only permutation importance: the score loss when a whole input column is shuffled. At most 2,000 training rows and three shuffles are used. This can be optimistic on fitted data, describes association, and does not show cause or direction. Negative values are possible.')
        except Exception:st.info('Factor importance could not be calculated for this model. Its validation results remain available.')
    if frozen:
        st.info('The chosen model is fixed because Final test has already been revealed.')
        if st.button('View fixed decision rule',type='primary'):st.switch_page(st.session_state.pages['cutoff'])
    elif st.button('Use these groups and continue' if cluster else 'Confirm model and continue',type='primary',icon=':material/arrow_forward:'):
        try:
            def accept():
                choose_model(wf,selected)
                if cluster:confirm_cutoff(wf);final_test(wf)
            if ui.apply_change('compare',accept):st.switch_page(st.session_state.pages['predict'] if cluster else st.session_state.pages['cutoff'])
        except ValueError as exc:st.error(str(exc))


def render_cutoff():
    wf=st.session_state.wf
    if not wf.is_unlocked('cutoff'):ui.placeholder('cutoff');return
    ui.header('Which decision rule balances the costs?','Fix the event cutoff from out-of-fold training predictions before seeing any final test result.',8)
    _,_,_,metric=training_data(wf);binary=metric=='ROC AUC';frozen=test_was_used(wf)
    if not binary:
        st.info('Clustering has no labeled outcome, so cutoff and supervised Final test are skipped.' if wf.problem['task']=='Clustering' else 'This is not a yes/no outcome. There is no event probability cutoff to choose; the selected model will be tested directly.')
        if st.button('Continue',type='primary'):
            try:
                if not wf.is_complete('cutoff'):confirm_cutoff(wf)
                if wf.problem['task']=='Clustering':final_test(wf)
                st.switch_page(st.session_state.pages['predict'] if wf.problem['task']=='Clustering' else st.session_state.pages['test'])
            except ValueError as exc:st.error(str(exc))
        return
    costs=wf.costs or wf.cutoff_settings or {'missed_event':5.,'false_alarm':1.}
    with st.form('cutoff_cost_form'):
        a,b=st.columns(2)
        miss=a.number_input('Cost of a missed event',min_value=0.,value=float(costs['missed_event']),disabled=frozen)
        alarm=b.number_input('Cost of a false alarm',min_value=0.,value=float(costs['false_alarm']),disabled=frozen)
        calculate=st.form_submit_button('Calculate training cost comparison',disabled=frozen)
    if calculate:
        try:
            with st.spinner('Generating out-of-fold training predictions…'):analysis=cutoff_analysis(wf,miss,alarm)
            wf.cutoff_settings={'missed_event':miss,'false_alarm':alarm};wf.cutoff_draft=analysis
        except ValueError as exc:st.error(str(exc))
        except Exception:st.error('Out-of-fold predictions could not complete. Return to Compare and choose another suitable model.')
    analysis=wf.cutoff_draft
    if analysis:
        curve=analysis['curve'];best=analysis['best'];reference=analysis['reference']
        view=curve.iloc[::max(1,len(curve)//500)]
        fig=px.line(view,x='Cutoff',y='Cost per row',color_discrete_sequence=COLORS)
        fig.add_vline(x=best['Cutoff'],line_color=COLORS[0],annotation_text='Lowest training cost')
        fig.add_vline(x=.5,line_dash='dash',line_color=COLORS[1],annotation_text='Reference 0.5')
        st.plotly_chart(style(fig),width='stretch',key='cutoff_cost_chart')
        st.dataframe(pd.DataFrame([{'Rule':'Lowest OOF cost',**best},{'Rule':'Reference 0.5',**reference}]),hide_index=True,width='stretch')
        st.write(f"At cutoff {best['Cutoff']:.4f}, the estimated cost per training record is {best['Cost per row']:.3f}, compared with {reference['Cost per row']:.3f} at 0.5, using your stated error costs.")
        st.caption('Each probability comes from a fold that did not fit that record. Hyperparameters were already tuned on training data, so this estimate can be optimistic. Ties favor the cutoff closest to 0.5. A cutoff just above 1 means flag nobody.')
    elif wf.cutoff_result:
        st.write('Fixed cutoff:',wf.cutoff);st.json(wf.cutoff_result)
    else:st.info('Enter the error costs, then calculate the comparison. No test data is used here.')
    if frozen:
        st.info('Final test has already been revealed; the model and cutoff are locked.')
        if st.button('View Final test',type='primary'):st.switch_page(st.session_state.pages['test'])
    elif st.button('Fix this cutoff and continue',type='primary',disabled=analysis is None,icon=':material/lock:'):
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
        style(fig).update_layout(height=380,margin=dict(l=10,r=10,t=10,b=10),legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0))
        fig.update_xaxes(title=x,range=[-.02,1.02],tickformat='.0%');fig.update_yaxes(title=y,range=[-.02,1.04],tickformat='.0%')
        return fig
    def on_roc(rule):
        (tn,fp),(fn,tp)=rule['confusion_matrix'];return fp/(fp+tn),rule['recall']
    def on_pr(rule):
        (tn,fp),(fn,tp)=rule['confusion_matrix'];return (rule['recall'],rule['precision']) if tp+fp else None
    left,right=st.columns(2)
    with left:
        st.markdown('**ROC curve**')
        st.plotly_chart(chart(result['curves']['roc'],[0,1],'False alarms among all other cases','Cases found (recall)',on_roc),width='stretch',key='test_roc',config={'displayModeBar':False})
        st.caption(f"The closer to the top left, the better. The area under this curve is the AUC: {result['auc']:.3f}. Guessing scores 0.5.")
    with right:
        st.markdown('**Precision-recall curve**')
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
    ui.header('How well did the fixed choice hold up?','Run one independent assessment after the model and decision rule have been fixed.',9)
    if wf.problem['task']=='Clustering':
        st.info('Clustering has no supervised holdout test; the group profiles and silhouette results are the available exploratory evidence.')
        if st.button('Continue',type='primary'):
            final_test(wf);st.switch_page(st.session_state.pages['predict'])
        return
    if wf.test_result is None:
        st.info('This fits the fixed pipeline on all training rows, then opens the reserved test rows once. Use this result to report performance, never to change the model or cutoff.')
        if test_was_used(wf):st.warning('This held-out sample has already been used. Repeat evaluation is blocked.')
        if st.button('Run final test once',type='primary',disabled=test_was_used(wf),icon=':material/verified:'):
            try:
                with st.spinner('Fitting training data and assessing the reserved rows…'):final_test(wf)
                st.rerun()
            except ValueError as exc:st.error(str(exc))
            except Exception:st.error('The chosen pipeline could not fit the training data. The test was not opened if fitting failed.')
        return
    result=wf.test_result
    if result.get('failed'):st.error(result['notice']);return
    st.success('Final test completed. The result is stored; this button cannot run again for the same held-out sample.')
    if result.get('notice'):st.info(result['notice'])
    if result['metric']=='ROC AUC':
        chosen=result['chosen_cutoff'];reference=result['reference_cutoff']
        ui.metrics([('Test AUC','Undefined' if result['auc'] is None else f"{result['auc']:.3f}"),('Accuracy',f"{chosen['accuracy']:.1%}"),('F1 score',f"{chosen['f1']:.3f}"),('Cases found (recall)',f"{chosen['recall']:.1%}")])
        st.caption(accuracy_note(result,wf.costs))
        if result.get('curves'):test_curves(result)
        columns={'Accuracy':'accuracy','Precision':'precision','Recall':'recall','F1 score':'f1'}
        table=pd.DataFrame([{'Rule':name,'Cutoff':m['cutoff'],**{title:m[key] for title,key in columns.items()}} for name,m in [('Your cutoff',chosen),('Cutoff 0.5',reference)]])
        st.dataframe(table,hide_index=True,width='stretch',column_config={'Cutoff':st.column_config.NumberColumn(format='%.3f'),'F1 score':st.column_config.NumberColumn(format='%.3f'),**{c:st.column_config.NumberColumn(format='percent') for c in ('Accuracy','Precision','Recall')}})
        a,b=st.columns(2)
        for slot,metrics,label in [(a,chosen,'Your cutoff'),(b,reference,'Cutoff 0.5')]:
            with slot:
                st.markdown('**'+label+' · test confusion matrix**')
                st.dataframe(pd.DataFrame(metrics['confusion_matrix'],index=['Actual other','Actual event'],columns=['Predicted other','Predicted event']),width='stretch')
    elif result['metric']=='RMSE':ui.metrics([('Test RMSE',f"{result['rmse']:,.3f}"),('Test MAE',f"{result['mae']:,.3f}"),('Test R²','Undefined' if result['r2'] is None else f"{result['r2']:.3f}")])
    else:
        ui.metrics([('Test balanced accuracy',f"{result['balanced_accuracy']:.3f}"),('Accuracy',f"{result['accuracy']:.1%}"),('F1 score (average)',f"{result['f1']:.3f}")])
        st.dataframe(pd.DataFrame(result['confusion_matrix'],index=result['class_tokens'],columns=result['class_tokens']),width='stretch')
    st.caption(f"Training CV {result['metric']}: {result['cv_mean']:.3f} ± {result['cv_se']:.3f} standard error. Test: {'undefined' if result['score'] is None else format(result['score'],'.3f')}.")
    st.write(result['comparison'])
    st.caption('Comparison tolerance: no more than a 0.05 drop for AUC/balanced accuracy, or a 15% increase in RMSE. These are descriptive flags, not a statistical equivalence test.')
    if st.button('Continue to predictions',type='primary',icon=':material/arrow_forward:'):st.switch_page(st.session_state.pages['predict'])


def render_decision_route(default):
    # Support both the current positional router and a later explicit filename mapping.
    from urllib.parse import urlsplit
    route=urlsplit(st.context.url or '').path.rstrip('/').rsplit('/',1)[-1]
    route=route if route in ('cutoff','test') else default
    (render_cutoff if route=='cutoff' else render_final_test)()
