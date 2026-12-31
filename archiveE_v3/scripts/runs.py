import pandas as pd,numpy as np,json
from protocols import *
dd=d.copy();dd['ts']=pd.to_datetime(dd.timestamp,utc=True)
u=dd.groupby('uuid').agg(ts=('ts','min'),cl=('class','first'),ses=('recording_session','first')).sort_values('ts')
run=((u.cl!=u.cl.shift())|(u.ses!=u.ses.shift())).cumsum();u['run']=run
print('runs',u.run.nunique());print(u.groupby('run').size().describe())
gap=u.ts.diff().dt.total_seconds().fillna(0);print(gap.describe())
# runs by time gap >10min too
u['run2']=(((u.cl!=u.cl.shift())|(u.ses!=u.ses.shift()))|(gap>600)).cumsum();print('runs2',u.run2.nunique())
dd=dd.merge(u[['run','run2']],left_on='uuid',right_index=True)
res={'n_runs':int(u.run.nunique()),'n_runs_gap':int(u.run2.nunique()),'runs_per_class':u.groupby('cl').run.nunique().to_dict(),'median_run_len':float(u.groupby('run').size().median())}
for fs in ['F15','F14','F12']:
  for mo in ['RF','Stack']:
    pr=np.empty(len(dd),dtype=object);X=dd[FS[fs]].values;t=dd['class'].values
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,t,dd.run):
        pr[te]=MOD[mo]().fit(X[tr],t[tr]).predict(X[te])
    res[f'{fs}|{mo}']=dict(acc=float(np.mean(pr==t)),bacc=float(balanced_accuracy_score(t,pr)),recall={c:float(np.mean(pr[t==c]==c)) for c in CL});print(fs,mo,res[f'{fs}|{mo}'],flush=True)
dd[['filename','run','run2']].to_csv('res/runs.csv',index=False)
json.dump(res,open('res/runs.json','w'),indent=1)
