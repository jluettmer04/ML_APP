"""Business-cost decisions from out-of-fold training probabilities only."""
import numpy as np
import pandas as pd


def cost_curve(y,probability,miss_cost=5.,alarm_cost=1.):
    y=np.asarray(y,dtype=int);p=np.asarray(probability,dtype=float)
    if y.ndim!=1 or p.ndim!=1 or len(y)!=len(p) or not len(y) or not np.isin(y,[0,1]).all():raise ValueError('Provide matching binary labels and probabilities.')
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Probabilities must be finite and between zero and one.')
    if not np.isfinite([miss_cost,alarm_cost]).all() or min(miss_cost,alarm_cost)<0:raise ValueError('Costs must be finite and nonnegative.')
    order=np.argsort(p,kind='stable');sortedp=p[order];sortedy=y[order]
    # Every distinct decision boundary, including flagging nobody, plus the 0.5 reference.
    thresholds=np.unique(np.r_[0.,.5,1.,sortedp,np.nextafter(sortedp,np.inf)])
    count=np.searchsorted(sortedp,thresholds,side='left')
    cumulative=np.r_[0,np.cumsum(sortedy)]
    fn=cumulative[count];fp=(len(y)-count)-(cumulative[-1]-fn)
    return pd.DataFrame({'Cutoff':thresholds,'False alarms':fp,'Missed events':fn,'Total cost':alarm_cost*fp+miss_cost*fn,'Cost per row':(alarm_cost*fp+miss_cost*fn)/len(y)})


def minimum_cost(curve):
    tied=curve[np.isclose(curve['Total cost'],curve['Total cost'].min(),rtol=0,atol=1e-10)]
    index=(tied['Cutoff']-.5).abs().idxmin()
    return {k:float(v) if k in ('Cutoff','Total cost','Cost per row') else int(v) for k,v in curve.loc[index].items()}


def cutoff_analysis(wf,miss_cost=5.,alarm_cost=1.):
    from src.training import oof_probabilities
    if not wf.is_unlocked('cutoff'):raise ValueError('Choose a model before deciding the cutoff.')
    y,p=oof_probabilities(wf)
    curve=cost_curve(y,p,miss_cost,alarm_cost)
    best=minimum_cost(curve);reference=curve.loc[curve.Cutoff==.5].iloc[0].to_dict()
    return {'best':best,'reference':reference,'curve':curve,'rows':len(y),'miss_cost':float(miss_cost),'alarm_cost':float(alarm_cost)}


def confirm_cutoff(wf,analysis=None):
    from src.evaluation import test_was_used,decision_signature
    from src.training import training_data
    if not wf.is_unlocked('cutoff') or wf.chosen_model is None:raise ValueError('Choose a model before fixing the decision rule.')
    if test_was_used(wf):raise ValueError('The decision rule is locked after Final test.')
    binary=wf.problem['task']=='Classification' and training_data(wf)[3]=='ROC AUC'
    if binary:
        if analysis is None:raise ValueError('Calculate the out-of-fold cost comparison first.')
        # Recalculate from the stored OOF outputs; never trust a client-edited cutoff or cost table.
        checked=cutoff_analysis(wf,analysis['miss_cost'],analysis['alarm_cost'])
        cutoff=checked['best']['Cutoff'];costs={'missed_event':checked['miss_cost'],'false_alarm':checked['alarm_cost']}
        summary={'source':'out_of_fold_training','rows':checked['rows'],'best':checked['best'],'reference':checked['reference']}
    else:cutoff=None;costs=None;summary={'skipped':True,'reason':'No binary outcome; there is no event probability cutoff.'}
    if wf.cutoff!=cutoff or wf.costs!=costs or not wf.is_complete('cutoff'):
        wf.invalidate_from('cutoff');wf.cutoff=cutoff;wf.costs=costs;wf.cutoff_result=summary
        if binary:
            wf.cutoff_draft=checked;wf.cutoff_settings=costs.copy()
    wf.decision_lock=decision_signature(wf)
    wf.complete('cutoff')
