import pandas as pd,json,numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
d=pd.read_csv('res/dataset_full.csv');r=pd.read_csv('res/runs.csv');d=d.merge(r[['filename','run']].rename(columns={'run':'firing_block'}),on='filename')
d['device_name']=d.device_name.str.strip()
F15=["spectral_centroid","bandwidth","rolloff","mfcc1","mfcc2","mfcc3","mfcc4","mfcc5","mfcc6","signal_duration","attack_time","decay_time","peak_amplitude","signal_energy","zero_crossing_rate"]
d['obs_id']=range(1,len(d)+1)
d['firearm_model']=d.firearm.map({'Ruger 556':'Ruger AR-556','Smith & Wesson':'Smith & Wesson .38','Glock 17':'Glock 17','Remington 870':'Remington 870'})
d['caliber_clean']=d.label.map({'9mm':'9 mm','38cal':'.38','AR15':'.223 / 5.56','12gauge':'12 gauge'})
cols=['obs_id','filename','uuid','channel_type','channel','clip','class','firearm_model','caliber_clean','session','firing_block','timestamp','device_name','device_class','device_manufacturer','device_model','microphone','latitude','longitude','num_gunshots','sr','n_samples','clip_duration_s']+F15+['rms']
D=d[cols].copy();D['timestamp']=D.timestamp.astype(str).str[:19]
D=D.rename(columns={'class':'firearm_class','session':'recording_session','sr':'sampling_rate_hz','channel':'channel_index','clip':'clip_index','rms':'rms_amplitude'})
D.to_csv('res/gunshot_features_dataset.csv',index=False)
# recording-level
agg={f:'mean' for f in F15};g=D.groupby('uuid').agg(firearm_class=('firearm_class','first'),firearm_model=('firearm_model','first'),recording_session=('recording_session','first'),firing_block=('firing_block','first'),device_name=('device_name','first'),microphone=('microphone','first'),n_files=('obs_id','size'),num_gunshots_max=('num_gunshots','max'),**{f:(f,'mean') for f in F15}).reset_index()
# dictionary
dic=[('obs_id','Row identifier (1..2148)'),('filename','Archive file name without .wav (<uuid>[_chanN|_mean]_vK)'),('uuid','Original recording event; use as the GROUP in cross-validation'),('channel_type','single = one-channel file; chan = one channel of the 7-channel array; mean = channel-mean file'),('channel_index','Array channel 0-6 (blank otherwise)'),('clip_index','Clip number K within the recording (v0..v8)'),('firearm_class','Class label: Pistol (Glock 17), Revolver (S&W .38), Rifle (Ruger AR-556), Shotgun (Remington 870)'),('firearm_model','The single firearm used for the class'),('caliber_clean','Caliber / gauge'),('recording_session','1 = 15 Nov 2021, 2 = 22 Nov 2021'),('firing_block','Contiguous time block in which one firearm was fired in one session (9 blocks); derived by the authors of this study'),('timestamp','Recording start (local time, as in the archive metadata)'),('device_name','Recording device (P1..P21 edge nodes, Galaxy phones)'),('device_class','Raspberry Pi edge node vs Smartphone'),('device_manufacturer','From metadata'),('device_model','From metadata'),('microphone','From metadata'),('latitude','Device latitude (deg)'),('longitude','Device longitude (deg)'),('num_gunshots','Number of gunshots annotated in the clip'),('sampling_rate_hz','Sampling rate (all 44100)'),('n_samples','Samples in the file'),('clip_duration_s','Clip length in seconds (1.4-13.1 s; varies by file)'),
('spectral_centroid','Hz'),('bandwidth','Hz'),('rolloff','Hz, 85% energy'),('mfcc1..mfcc6','First six MFCCs (mel filterbank, DCT)'),('signal_duration','ms; equals clip length (r = 1.000) in this archive, so it is a clip-length artifact. Excluded from the 14-feature set'),('attack_time','ms, start to peak'),('decay_time','ms, peak to 1/e of the envelope'),('peak_amplitude','Peak of DC-removed float waveform; depends on device gain'),('signal_energy','Sum of squares; depends on device gain and clip length'),('zero_crossing_rate','Fraction'),('rms_amplitude','Root mean square amplitude')]
S=lambda k:json.load(open(f'res/{k}.json'))
P=S('protocols');R=S('runs');PR=S('probes');FA=S('final_an')
def nm(k):
    pr,fs,mo=k.split('|');return pr,fs,mo
pr_rows=[[*nm(k),v['n'],round(100*v['acc'],1),f"{100*v['acc_ci'][0]:.1f}-{100*v['acc_ci'][1]:.1f}",round(100*v['bacc'],1),f"{100*v['bacc_ci'][0]:.1f}-{100*v['bacc_ci'][1]:.1f}"]+[round(100*v['recall'][c],1) for c in ['Pistol','Revolver','Rifle','Shotgun']] for k,v in P.items()]
for k,v in R.items():
    if '|' in k: a,b=k.split('|');pr_rows.append(['firing_block',a,b,2148,round(100*v['acc'],1),'',round(100*v['bacc'],1),'']+[round(100*v['recall'][c],1) for c in ['Pistol','Revolver','Rifle','Shotgun']])
wb=Workbook();H=PatternFill('solid',fgColor='1F3864');
def sheet(name,df,widths=None,first=False):
    ws=wb.active if first else wb.create_sheet(name);ws.title=name
    ws.append(list(df.columns))
    for row in df.itertuples(index=False): ws.append([None if (isinstance(x,float) and np.isnan(x)) else (x.item() if hasattr(x,'item') else x) for x in row])
    for c in ws[1]: c.font=Font(bold=True,color='FFFFFF');c.fill=H;c.alignment=Alignment(wrap_text=True,vertical='center')
    ws.freeze_panes='B2' if len(df.columns)>8 else 'A2';ws.auto_filter.ref=ws.dimensions
    for i,c in enumerate(df.columns,1): ws.column_dimensions[get_column_letter(i)].width=min(max(10,len(str(c))+2),30)
    return ws
ws=wb.active;ws.title='README'
lines=['Edge-collected gunshot feature dataset (derived from Kabealo & Wyatt, Zenodo 10.5281/zenodo.7004819, V1.0.1)','',
'Content: 15 handcrafted acoustic features (same definitions as in the companion Kaggle study) extracted from all 2,148 WAV files, joined with the archive metadata.',
'2,148 files = 549 original recordings (uuid) x channel/clip variants; 4 firearms (one per class); 2 sessions; 26 devices; 9 microphones.',
'IMPORTANT: use uuid as the cross-validation group. Files of one uuid are different channels/clips of the same shots.',
'IMPORTANT: each firearm was fired in one contiguous block per session (9 blocks), so class is confounded with time and conditions (see sheet FiringBlocks).',
'IMPORTANT: signal_duration equals clip length and should be excluded; peak_amplitude and signal_energy depend on device gain.',
'The archive contains one firearm per class, so firearm model and firearm type cannot be separated; two-stage (type then model) and leave-one-model-out protocols are not applicable.',
'The metadata files received separately (shot_001_deviceA.wav ...) were 4-row sample templates and were not used; the metadata used is the file inside the archive.','',
'Sheets: Data (file level, 2148 rows) | Recordings (uuid level, 549 rows, feature means) | Dictionary | Summary | FiringBlocks | Protocols | Probes','Audio files are not included (1.5 GB); download from Zenodo.']
for l in lines: ws.append([l])
ws.column_dimensions['A'].width=140;ws['A1'].font=Font(bold=True,size=12)
sheet('Data',D);sheet('Recordings',g)
sheet('Dictionary',pd.DataFrame(dic,columns=['column','description']),first=False).column_dimensions['B'].width=110
sm=[];
for nmc,col in [('firearm_class','firearm_class'),('recording_session','recording_session'),('device_class','device_class'),('microphone','microphone'),('device_name','device_name')]:
    t=D.groupby(col).agg(files=('obs_id','size'),recordings=('uuid','nunique')).reset_index();t.insert(0,'variable',nmc);t=t.rename(columns={col:'level'});sm.append(t)
Sm=pd.concat(sm);Sm['level']=Sm.level.astype(str);sheet('Summary',Sm)
ct=pd.crosstab(D.firearm_class,D.recording_session).reset_index();sheet('Summary_class_x_session',ct)
fb=D.groupby('firing_block').agg(firearm_class=('firearm_class','first'),session=('recording_session','first'),start=('timestamp','min'),files=('obs_id','size'),recordings=('uuid','nunique'),devices=('device_name','nunique')).reset_index();sheet('FiringBlocks',fb)
sheet('Protocols',pd.DataFrame(pr_rows,columns=['protocol','features','model','n_test','acc_%','acc_95CI','bal_acc_%','bal_acc_95CI','recall_Pistol','recall_Revolver','recall_Rifle','recall_Shotgun']))
pb=[[k,json.dumps(v) if isinstance(v,(dict,list)) else v] for k,v in PR.items() if k!='single_feature_acc']+[['single_feature_grouped_acc',json.dumps({a:round(b,3) for a,b in PR['single_feature_acc'].items()})]]
sheet('Probes',pd.DataFrame(pb,columns=['probe','result']))
wb.save('res/gunshot_edge_dataset_features.xlsx');print(D.shape,g.shape,fb)
