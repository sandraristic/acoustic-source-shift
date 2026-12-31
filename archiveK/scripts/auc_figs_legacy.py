import json,os,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
import sys;sys.path.insert(0,'/home/claude/work3');from auclib import *
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans'})
J=lambda f:json.load(open(f)) if os.path.exists(f) else {}
E=J('res/E_auc_RF.json');K=J('res/kag2_RF.json')
# --- Fig A: bacc and AUC side by side, handcrafted RF, 4 classes
items=[('E random',E['random']['bacc'],E['random']['auc']),('E event',E['ev5']['bacc'],E['ev5']['auc']),('E device',E['dev_purged']['bacc'],E['dev_purged']['auc']),('E block',E['block']['bacc'],E['block']['auc']),
('K random',K['random']['k4']['bacc'],K['random']['k4']['auc']),('K LOMO',K['lomo']['k4']['bacc'],K['lomo']['k4']['auc']),('K LOCO',K['loco']['k4']['bacc'],K['loco']['k4']['auc']),
('K→E',K['k2b']['b4']['bacc'],K['k2b']['b4']['auc']),('E→K',K['b2k']['k4']['bacc'],K['b2k']['k4']['auc']),('LOSO',K['loso']['pooled']['bacc'],K['loso']['pooled']['auc'])]
lab=[i[0] for i in items];x=np.arange(len(items))
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),sharex=True)
ax[0].bar(x,[100*i[1] for i in items],color=['#2b6cb0']*4+['#c05621']*3+['#4a5568']*3,width=.7);ax[0].axhline(25,color='k',ls='--',lw=.8);ax[0].set_ylim(0,100);ax[0].set_ylabel('Balanced accuracy (%)')
ax[1].bar(x,[i[2] for i in items],color=['#2b6cb0']*4+['#c05621']*3+['#4a5568']*3,width=.7);ax[1].axhline(.5,color='k',ls='--',lw=.8);ax[1].set_ylim(0,1);ax[1].set_ylabel('Macro one-vs-rest AUC')
for a,f in zip(ax,('{:.0f}','{:.2f}')):
    vals=[100*i[1] for i in items] if a is ax[0] else [i[2] for i in items]
    for k,v in enumerate(vals): a.text(k,v+(1.5 if a is ax[0] else .015),f.format(v),ha='center',fontsize=7)
    a.set_xticks(x);a.set_xticklabels(lab,rotation=60,ha='right',fontsize=7)
    for s in ('top','right'): a.spines[s].set_visible(False)
plt.tight_layout();plt.savefig('fig/fig_auc_ladder.png',dpi=220);plt.close()
# --- Fig B: macro ROC curves (OvR averaged), selected protocols
def roc(y,P,nc):
    g=np.linspace(0,1,201);T=[]
    for c in range(nc):
        yy=(y==c).astype(int)
        if yy.sum()==0 or yy.sum()==len(yy): continue
        o=np.argsort(-P[:,c]);yy=yy[o];tp=np.cumsum(yy)/yy.sum();fp=np.cumsum(1-yy)/(len(yy)-yy.sum());T.append(np.interp(g,np.r_[0,fp],np.r_[0,tp]))
    return g,np.mean(T,0)
import pandas as pd
sys.path.insert(0,'/home/claude/work2');os.chdir('/home/claude/work2')
from protocols2 import d,CL,agg
sf=pd.read_csv('res/shot_features.csv');meta=d[['filename','uuid','y']];S=sf.merge(meta,on='filename',how='left')
os.chdir('/home/claude/work3')
fig,ax=plt.subplots(1,2,figsize=(7.4,3.2))
for p,lbl,c,ls in (('ev5','E: event-grouped','#2b6cb0','-'),('dev_purged','E: device held out','#2b6cb0','--'),('block','E: block held out','#2b6cb0',':')):
    P=np.load(f'/home/claude/work2/res/v2p_rf_shot_{p}_RF.npy');g=agg(S,P,'uuid');y=g.y.values.astype(int);gx,t=roc(y,g[CL].values,4);ax[0].plot(gx,t,label=lbl,color=c,ls=ls)
ax[0].plot([0,1],[0,1],'k--',lw=.7);ax[0].set_title('Archive E (recording level)',fontsize=9);ax[0].legend(frameon=False,fontsize=7,loc='lower right')
km=pd.read_csv('res/kag_meta.csv');keep=(~km.md5.duplicated())&(km.coll!='K');kall=km[keep].reset_index(drop=True)
m4={'Assault Rifle':2,'Sniper Rifle':2,'Pistol':0,'Revolver':1,'Shotgun':3};y4=kall.cls.map(m4).values
for p,lbl,c,ls in (('random','K: random','#c05621','-'),('lomo','K: leave-one-model-out','#c05621','--'),('loco','K: leave-one-collection-out','#c05621',':')):
    Q=np.load(f'res/kagP_RF_{p}.npy',allow_pickle=True).item()['P'];P4=np.stack([Q[:,1],Q[:,2],Q[:,0]+Q[:,4],Q[:,3]],1);gx,t=roc(y4,P4,4);ax[1].plot(gx,t,label=lbl,color=c,ls=ls)
ax[1].plot([0,1],[0,1],'k--',lw=.7);ax[1].set_title('Archive K (clip level)',fontsize=9);ax[1].legend(frameon=False,fontsize=7,loc='lower right')
for a in ax: a.set_xlabel('False-positive rate');a.set_ylabel('True-positive rate');a.set_xlim(0,1);a.set_ylim(0,1)
plt.tight_layout();plt.savefig('fig/fig_roc.png',dpi=220);plt.close();print('ok')
