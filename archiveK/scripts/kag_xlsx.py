import pandas as pd,json,numpy as np,os
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
km=pd.read_csv('res/kag_meta.csv')
km['duplicate_of_earlier_clip']=km.md5.duplicated();km['in_archiveE']=km.coll=='K'
km['used_in_analysis']=(~km.duplicate_of_earlier_clip)&(km.coll!='K')
km['collection']=km.coll.map({'D':'D (distance/orientation)','S':'S (SA_xxxA_Sxx)','O':'O (numbered)','K':'E* (UUID, in Archive E)'})
FE=['spectral_centroid','bandwidth','rolloff','mfcc1','mfcc2','mfcc3','mfcc4','mfcc5','mfcc6','attack_time','decay_time','peak_amplitude','signal_energy','zero_crossing_rate']
import json as _j
_nd=_j.load(open('res/neardup.json'));_k=km[(~km.md5.duplicated())&(km.coll!='K')].reset_index(drop=True)
_mem=set();_dr=set(_nd['drop'])
for a,b,c in _nd['pairs']: _mem.update([a,b])
km['near_duplicate_pair_xcorr_gt_0.95']=km.file.isin(set(_k.file.iloc[sorted(_mem)]))
km['dropped_in_near_dup_sensitivity']=km.file.isin(set(_k.file.iloc[sorted(_dr)]))
clips=km[['file','model','cls','collection','dist','orient','uuid','md5','duplicate_of_earlier_clip','in_archiveE','used_in_analysis','near_duplicate_pair_xcorr_gt_0.95','dropped_in_near_dup_sensitivity']+FE].rename(columns={'cls':'class','dist':'distance_m'})
clips.to_csv('res/kaggle_clips_v4.csv',index=False)
R=[]
for w in ('RF','MelRF','MelSVM','CNN'):
    p=f'res/kag2_{w}.json'
    if os.path.exists(p):
        for pr,o in json.load(open(p)).items():
            for k,v in o.items():
                if isinstance(v,dict) and 'acc' in v:
                    ci=v.get('bacc_ci');ac=v.get('auc_ci');au=v.get('auc')
                    R.append([w,pr,k,v.get('n'),round(100*v['acc'],1),None if 'bacc' not in v else round(100*v['bacc'],1),'' if not ci else f'{100*ci[0]:.1f}-{100*ci[1]:.1f}',None if (au is None or au!=au) else round(au,3),'' if not ac else f'{ac[0]:.3f}-{ac[1]:.3f}'])
res=pd.DataFrame(R,columns=['model','protocol','subset_or_label_set','n','acc_%','bal_acc_%','bal_acc_95CI','macro_OvR_AUC','AUC_95CI'])
RE=[]
for w in ('RF','MelRF','MelSVM','CNN'):
    p=f'res/E_auc_{w}.json'
    if os.path.exists(p):
        for pr,v in json.load(open(p)).items():
            RE.append([w,pr,v['n'],round(100*v['acc'],1),round(100*v['bacc'],1),round(v['auc'],3),'' if not v.get('auc_ci') else f"{v['auc_ci'][0]:.3f}-{v['auc_ci'][1]:.3f}"]+[None if x!=x else round(x,3) for x in v.get('auc_cls',[])])
eres=pd.DataFrame(RE,columns=['model','protocol','n_recordings','acc_%','bal_acc_%','macro_OvR_AUC','AUC_95CI','AUC_Pistol','AUC_Revolver','AUC_Rifle','AUC_Shotgun'][:max(len(r) for r in RE)])
src=pd.DataFrame([[k,round(100*v['acc'],1),round(100*v['bacc'],1),None if 'auc' not in v else round(v['auc'],3),v['n']] for k,v in json.load(open('res/kag_src2.json')).items()],columns=['task|folds','acc_%','bal_acc_%','macro_OvR_AUC','n'])
acc=pd.crosstab(clips[clips.used_in_analysis]['class'],clips[clips.used_in_analysis].collection).reset_index()
wb=Workbook();ws=wb.active;ws.title='README'
for l in ['Two-archive gunshot classification study, derived tables.','',
'Clips: all 1,100 clips of the 44 mapped models of the Kaggle "Firearms Audio Dataset - 58 Gun Types" (zackyzac), with 14 features re-extracted from the raw WAVs (per-clip peak normalisation).',
'collection is inferred from file names (not official metadata). duplicate_of_earlier_clip: identical waveform (md5 of int16 samples) to an earlier clip (165 clips). in_archiveE: UUID-named files that also occur in the edge-collected Zenodo archive (97 clips, excluded).',
'near_duplicate_pair_xcorr_gt_0.95: clip belongs to a same-model pair of the 838 analysed clips whose maximum normalised cross-correlation exceeds 0.95 (screening only; not removed). used_in_analysis = not duplicate and not in Archive E (838 clips, 41 models).',
'Results: balanced accuracy and accuracy of every Kaggle/cross-archive experiment. k5 = five classes, k4/b4 = four classes (rifle = assault + sniper). AUC = macro one-vs-rest ROC AUC from predicted probabilities (pooled over folds; undefined for single-class test sets). Results_ArchiveE: recording-level results for the edge-collected archive. SourceProbe: source vs class identification.',
'The edge-collected archive tables are in the earlier workbook gunshot_edge_dataset_features_v3.xlsx (6,202 shots, 2,148 files).']: ws.append([l])
ws.column_dimensions['A'].width=150;ws['A1'].font=Font(bold=True,size=12)
H=PatternFill('solid',fgColor='1F3864')
def sheet(n,df):
    w=wb.create_sheet(n);w.append(list(df.columns))
    for r in df.itertuples(index=False): w.append([None if (isinstance(x,float) and np.isnan(x)) else (x.item() if hasattr(x,'item') else x) for x in r])
    for c in w[1]: c.font=Font(bold=True,color='FFFFFF');c.fill=H;c.alignment=Alignment(wrap_text=True)
    w.freeze_panes='B2';w.auto_filter.ref=w.dimensions
    for i,c in enumerate(df.columns,1): w.column_dimensions[get_column_letter(i)].width=min(max(12,len(str(c))+2),34)
sheet('Clips',clips);sheet('Composition',acc);sheet('Results_ArchiveK',res);sheet('Results_ArchiveE',eres);sheet('SourceProbe',src)
wb.save('res/gunshot_two_archive_dataset_v4.xlsx');print(clips.shape,res.shape,clips.used_in_analysis.sum())
