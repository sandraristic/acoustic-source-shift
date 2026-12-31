import pandas as pd,json,numpy as np,os
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
d=pd.read_csv('res/gunshot_features_dataset.csv');d['device_name']=d.device_name.str.strip()
d['ts']=pd.to_datetime(d.timestamp)
u=d.groupby('uuid').ts.min().sort_values()
for g in (2,5,30): d[f'event_{g}s']=d.uuid.map((u.diff().dt.total_seconds().fillna(0)>g).cumsum()+1)
d['event_id']=d['event_5s']
d['firing_block']=d.firing_block if 'firing_block' in d else None
blk=pd.read_csv('res/runs.csv')[['filename','run']].rename(columns={'run':'firing_block'});d=d.drop(columns=[c for c in ['firing_block'] if c in d]).merge(blk,on='filename')
d=d.drop(columns=['ts'])
d.to_csv('res/gunshot_features_dataset_v2.csv',index=False)
meta=d[['filename','uuid','event_id','firearm_class','recording_session','firing_block','device_name','device_class','microphone','channel_type']]
sf=pd.read_csv('res/shot_features.csv').merge(meta,on='filename',how='left');bg=pd.read_csv('res/background_features.csv').merge(meta,on='filename',how='left')
sf.to_csv('res/shot_features_annotated.csv',index=False);bg.to_csv('res/background_features_annotated.csv',index=False)
F14=["spectral_centroid","bandwidth","rolloff","mfcc1","mfcc2","mfcc3","mfcc4","mfcc5","mfcc6","attack_time","decay_time","peak_amplitude","signal_energy","zero_crossing_rate"]
rec=sf.groupby('uuid').agg(firearm_class=('firearm_class','first'),event_id=('event_id','first'),recording_session=('recording_session','first'),firing_block=('firing_block','first'),device_name=('device_name','first'),microphone=('microphone','first'),n_shots=('shot_idx','size'),**{f:(f,'mean') for f in F14}).reset_index()
R={}
for f in ['v2_rf','v2_bg','v2_MelRF','v2_MelSVM','v2_CNN','v2_CNN_s1','v2_CNN_s2','v2_stack']:
    p=f'res/{f}.json'
    if os.path.exists(p):
        for k,v in json.load(open(p)).items():
            for lv,x in v.items():
                R[(f,k,lv)]=x
rows=[]
for (f,k,lv),x in R.items():
    rr=x.get('recall',[None]*4);rows.append([f.replace('v2_',''),k,lv,x['n'],round(100*x['acc'],1),round(100*x['bacc'],1),'' if 'bacc_ci' not in x else f"{100*x['bacc_ci'][0]:.1f}-{100*x['bacc_ci'][1]:.1f}"]+[None if z is None else round(100*z,1) for z in rr])
prot=pd.DataFrame(rows,columns=['result_file','setting|protocol|model','level','n_units','acc_%','bal_acc_%','bal_acc_95CI (event bootstrap)','recall_Pistol','recall_Revolver','recall_Rifle','recall_Shotgun'])
pairs=pd.DataFrame([[k,round(v[0],1),round(v[1],1),round(v[2],1)] for k,v in json.load(open('res/v2_pairs.json')).items()],columns=['comparison','diff_bal_acc_points','ci_low','ci_high'])
diag=pd.DataFrame([[k,json.dumps({a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()})] for k,v in json.load(open('res/v2_diag.json')).items()],columns=['diagnostic','result'])
bd=json.load(open('res/v2_blockdiag.json'));blkdf=pd.DataFrame([{**{k:v for k,v in a.items() if k!='pred_dist'},'pred_dist_P_R_Ri_S':' / '.join(f'{100*z:.0f}' for z in a['pred_dist'])} for a in bd['shot']])
wb=Workbook();ws=wb.active;ws.title='README'
for l in ['Edge-collected gunshot dataset, derived tables (Kabealo & Wyatt, Zenodo 10.5281/zenodo.7004819, V1.0.1). Version 2 (event-level grouping, per-shot features).','',
'Data: file level, 2,148 rows (whole-clip features). Shots: one row per annotated gunshot, 14 features in a window [-50 ms, +500 ms] around the onset with per-file peak normalization (6,202 rows). Background: pre-shot segment features (2,049 files). Recordings: per-recording means of the per-shot features (uuid level).',
'GROUPING: use event_id (recordings whose start times are < 5 s apart, i.e. the same gunshot captured by several devices) as the group in cross-validation; uuid alone leaks shots across devices. event_2s / event_30s are sensitivity versions.',
'firing_block: our post-hoc derivation (maximal time-ordered runs of recordings with the same class and session); each block contains one firearm; it is label-dependent.',
'signal_duration equals clip length in whole-clip data and is excluded from F14 (omitted in shot/background tables).',
'One firearm per class in this archive, so firearm model and type cannot be separated; two-stage and leave-one-model-out protocols are not applicable.',
'Audio is not included (1.5 GB), download from Zenodo. The two small metadata CSVs sent separately with the upload were templates and were not used.','',
'Sheets: Data | Shots | Background | Recordings | Protocols | Pairs | Diagnostics | BlockFolds | Dictionary']: ws.append([l])
ws.column_dimensions['A'].width=150;ws['A1'].font=Font(bold=True,size=12)
H=PatternFill('solid',fgColor='1F3864')
def sheet(name,df):
    w=wb.create_sheet(name);w.append(list(df.columns))
    for row in df.itertuples(index=False): w.append([None if (isinstance(x,float) and np.isnan(x)) else (x.item() if hasattr(x,'item') else x) for x in row])
    for c in w[1]: c.font=Font(bold=True,color='FFFFFF');c.fill=H;c.alignment=Alignment(wrap_text=True,vertical='center')
    w.freeze_panes='B2';w.auto_filter.ref=w.dimensions
    for i,c in enumerate(df.columns,1): w.column_dimensions[get_column_letter(i)].width=min(max(10,len(str(c))+2),32)
sheet('Data',d);sheet('Shots',sf);sheet('Background',bg);sheet('Recordings',rec);sheet('Protocols',prot);sheet('Pairs',pairs);sheet('Diagnostics',diag);sheet('BlockFolds',blkdf)
dic=pd.DataFrame([('uuid','Recording id'),('event_id','Shot event (5 s merge) across devices; the CV group'),('firing_block','Derived block 1..9'),('shot_idx / onset_s','Annotated shot index and onset time in the clip'),('bg_len_s','Length of the pre-shot background segment'),('F14 columns','spectral_centroid, bandwidth, rolloff, mfcc1-6, attack_time, decay_time, peak_amplitude (per-file normalized in Shots), signal_energy, zero_crossing_rate')],columns=['column','description']);sheet('Dictionary',dic)
wb.save('res/gunshot_edge_dataset_features_v2.xlsx');print(d.shape,sf.shape,bg.shape,rec.shape,prot.shape)
