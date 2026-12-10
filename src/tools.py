"""Read-only agent registry, privacy-safe summaries, and isolated local SQL."""
import json
import multiprocessing as mp
import re
import queue
import pandas as pd
import numpy as np
from src.eda import audit, correlations, numeric_columns

READ_TOOLS = {
    'dataset_profile': ('Checking dataset structure', {}),
    'column_profile': ('Checking a column', {'column': {'type': 'string'}}),
    'quality_findings': ('Checking missing values and quality', {}),
    'correlations': ('Checking associations', {}),
    'compare_by_outcome': ('Comparing anonymous outcome groups', {'outcome': {'type': 'string'}, 'column': {'type': 'string'}}),
    'preparation_plan': ('Reviewing input choices and training-only checks', {}),
    'workflow_status': ('Checking completed steps', {}),
}


def schema(name, description, properties):
    return dict(type='function', name=name, description=description, strict=True,
                parameters=dict(type='object', properties=properties, required=list(properties), additionalProperties=False))


def tool_schemas():
    return [schema(name, desc + '. Returns summary statistics only; category values are anonymous tokens.', props) for name,(desc,props) in READ_TOOLS.items()]


def frame_for(wf):
    return wf.analysis_df if wf.typed_df is not None else None


def roles(wf):
    return dict(zip(wf.column_types.Column, wf.column_types['Use as'])) if wf.column_types is not None else {}


def levels(wf, column):
    f=frame_for(wf)
    if f is None or column not in f or roles(wf).get(column) == 'Identifier': return {}
    if wf.split_indices is not None and column in wf.class_tokens:
        return {k:v for k,v in wf.class_tokens[column].items() if f[column].eq(v).any()}
    counts=f[column].value_counts(dropna=True)
    if len(counts)>10: return {}
    return {f'class_{i+1}': value for i,value in enumerate(counts.index)}


def column_profile(wf, column):
    f=frame_for(wf)
    if f is None or column not in f: raise ValueError('Unknown column')
    s=f[column]; role=roles(wf).get(column,'Text')
    result={'column':column,'type':role,'populated':int(s.notna().sum()),'missing':int(s.isna().sum()),'distinct':int(s.nunique())}
    if role=='Identifier' or role=='Ignore': return result
    from src.dataio import category_question
    question=category_question(s) if role=='Number' else None
    if question: result['type_question']=question
    if column in numeric_columns(f):
        for name,value in [('mean',s.mean()),('median',s.median()),('std',s.std())]:
            result[name]=float(value) if pd.notna(value) and np.isfinite(value) else None
    result['classes']=[{'token':token,'count':int((s==value).sum())} for token,value in levels(wf,column).items()]
    return result


def read_tool(wf, name, arguments):
    if name not in READ_TOOLS: raise ValueError('Unsupported read tool')
    expected=READ_TOOLS[name][1]
    if set(arguments)!=set(expected) or any(not isinstance(v,str) for v in arguments.values()): raise ValueError('Invalid tool arguments')
    f=frame_for(wf)
    if name=='workflow_status': return {'complete':list(wf.completed),'next_step':wf.first_incomplete()}
    if f is None: return {'available':False,'next_step':'upload'}
    if name=='preparation_plan':
        from src.preprocessing import preparation_recommendations,ordered_dates
        return {'inputs':preparation_recommendations(wf),'analyst_choices':wf.prepare_draft.get('choices',{}),'ordered_date_columns':ordered_dates(f,wf.column_types),'data_scope':'training only' if wf.split_indices is not None else 'before split; no automatic leakage measurements yet','leakage_findings':wf.prepare_findings if wf.split_indices is not None else []}
    if name=='dataset_profile': return {'data_scope':'training only' if wf.split_indices is not None else 'before split','rows':len(f),'columns':[column_profile(wf,c) for c in f], 'category_values':'Anonymous tokens; the analyst must confirm the event locally.'}
    if name=='column_profile': return column_profile(wf,arguments['column'])
    if name=='quality_findings':
        return {'findings':audit(f,wf.column_types)}
    if name=='correlations':
        _,pairs=correlations(f)
        return {'pairs':[{'first':a,'second':b,'correlation':r} for a,b,r in pairs[:50]]}
    outcome,column=arguments['outcome'],arguments['column']
    if outcome not in f or column not in f: raise ValueError('Unknown column')
    mapping=levels(wf,outcome)
    if not mapping: return {'available':False,'reason':'Choose a non-identifier outcome with a small number of groups.'}
    output=[]
    for token,value in mapping.items():
        s=f.loc[f[outcome]==value,column]
        row={'group':token,'rows':len(s),'missing':int(s.isna().sum())}
        if column in numeric_columns(f) and roles(wf).get(column)!='Identifier':
            row['mean']=float(s.mean()) if s.notna().any() else None
        output.append(row)
    return {'outcome':outcome,'column':column,'groups':output}


def reject_record_values(wf, question):
    """Do not forward questions containing known identifiers or high-cardinality text values."""
    f=frame_for(wf)
    if f is None: return
    remaining=question
    for col in sorted(f.columns,key=len,reverse=True): remaining=remaining.replace(col,' COLUMN ')
    words=set(re.findall(r'[\w@.+-]+',remaining.casefold()))
    for col in f:
        s=f[col].dropna()
        if roles(wf).get(col)=='Identifier' or (not pd.api.types.is_numeric_dtype(s) and s.nunique()>10):
            for value in s.unique():
                text=str(value).casefold()
                if text in words or (len(text)>=4 and re.search(r'(?<!\w)'+re.escape(text)+r'(?!\w)',remaining.casefold())):
                    raise ValueError('Remove individual record values from the question before asking the agent.')


def validate_sql(sql):
    import sqlglot
    from sqlglot import exp
    if not isinstance(sql,str) or len(sql)>12000: raise ValueError('Query is too large.')
    trees=sqlglot.parse(sql,read='duckdb')
    if len(trees)!=1 or not isinstance(trees[0],exp.Select): raise ValueError('Only a single SELECT is allowed.')
    root=trees[0]
    if root.find(exp.Into) or any(node.args.get('recursive') for node in root.find_all(exp.With)):
        raise ValueError('Recursive and output queries are not allowed.')
    for node in root.walk():
        if isinstance(node,(exp.DDL,exp.DML,exp.Command)): raise ValueError('Only reading is allowed.')
    aliases={cte.alias for cte in root.find_all(exp.CTE)}
    if 'dataset' in aliases or not any(t.name=='dataset' for t in root.find_all(exp.Table)):
        raise ValueError('The SELECT must read the in-memory dataset.')
    for table in root.find_all(exp.Table):
        if not isinstance(table.this,exp.Identifier) or table.name not in {'dataset'}|aliases or table.db or table.catalog:
            raise ValueError('Only the in-memory dataset table may be read.')
    allowed={'AVG','COUNT','SUM','MIN','MAX','ROUND','ABS','CAST','TRY_CAST','COALESCE','FLOOR','CEIL','STDDEV','STDDEV_SAMP','VARIANCE','DATE_TRUNC','EXTRACT','NULLIF','LOWER','UPPER','LENGTH'}
    for function in root.find_all(exp.Func):
        if function.sql_name().upper() not in allowed: raise ValueError('This SQL function is not permitted.')
    return root.sql(dialect='duckdb')


def _sql_worker(frame, sql, output):
    import duckdb
    try:
        con=duckdb.connect(':memory:',config={'enable_external_access':False,'autoload_known_extensions':False,'autoinstall_known_extensions':False,'python_enable_replacements':False,'memory_limit':'128MB','threads':1,'max_temp_directory_size':'0B'})
        con.register('dataset',frame)
        con.execute('SET lock_configuration = true')
        statements=con.extract_statements(sql)
        if len(statements)!=1 or statements[0].type.name!='SELECT': raise ValueError('Only SELECT is allowed')
        cursor=con.execute(sql)
        values=cursor.fetchmany(1001)
        output.put({'columns':[c[0] for c in cursor.description],'rows':values[:1000],'truncated':len(values)>1000})
        con.close()
    except Exception:
        output.put({'error':'The query could not run within the allowed in-memory SQL capabilities.'})


def run_sql(frame, sql, timeout=5):
    sql=validate_sql(sql)
    ctx=mp.get_context('spawn'); output=ctx.Queue(); worker=ctx.Process(target=_sql_worker,args=(frame.copy(deep=True),sql,output),daemon=True)
    worker.start()
    try:
        try: result=output.get(timeout=timeout)
        except queue.Empty: raise ValueError('The query exceeded its time limit.')
        if 'error' in result: raise ValueError(result['error'])
        return pd.DataFrame(result['rows'],columns=result['columns']),result['truncated']
    finally:
        if worker.is_alive(): worker.terminate()
        worker.join(timeout=1); output.close()
