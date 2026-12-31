import pandas as pd,numpy as np,re,os
D='/tmp/claude-0/data/'
m=pd.read_csv(D+'gunshot-audio-all-metadata.csv');m.columns=[c.strip() for c in m.columns]
f=pd.read_csv('res/features_raw.csv')
f['filename']=f.path.str.replace(r'^.*/','',regex=True).str.replace('.wav','',regex=False)
# metadata filename has no chan token? check
print(set(m.filename)==set(f.filename))
f=f.drop(columns=['uuid','channel'])
d=f.merge(m,on='filename',how='left');assert d.label.notna().all()
d['channel']=d.filename.str.extract(r'_chan(\d)_v')[0].astype(float)
CL={'9mm':'Pistol','38cal':'Revolver','AR15':'Rifle','12gauge':'Shotgun'}
d['class']=d.label.map(CL)
d['channel_type']=np.where(d.channel.isna(),'single','chan')
d.loc[d.path.str.contains('_mean_'),'channel_type']='mean'
d['clip_duration_s']=d.n_samples/d.sr
d['session']=d.recording_session
d['device_class']=np.where(d.device_manufacturer=='Raspberry Pi','Raspberry Pi edge node','Smartphone')
d['timestamp']=pd.to_datetime(d.timestamp,utc=True,format='ISO8601')
d['gunshot_location_in_seconds']=d.gunshot_location_in_seconds.astype(str)
d.to_csv('res/dataset_full.csv',index=False);print(d.shape);print(d.channel_type.value_counts().to_dict())
print(d.groupby('uuid').channel_type.apply(lambda s:tuple(sorted(set(s)))).value_counts().head())
print(pd.crosstab(d.device_class,d['class']));print(pd.crosstab(d.session,d.device_class))
print(d.groupby('class').clip_duration_s.describe())
print(d.groupby('uuid').size().describe())
