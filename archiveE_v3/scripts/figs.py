import pandas as pd,numpy as np,json,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9})
R=json.load(open('res/protocols.json'));d=pd.read_csv('res/dataset_full.csv')
INK='#222';GR='#888';B='#0072B2';O='#D55E00'
rows=[('Random 5-fold (files)','random5|F14|RF'),('Recording-grouped 5-fold','grouped5|F14|RF'),('Leave-one-device-out','LODO|F14|RF'),('Leave-one-microphone-out','LOMicO|F14|RF'),('Session 1 → 2','S1to2|F14|RF'),('Session 2 → 1','S2to1|F14|RF')]
fig,ax=plt.subplots(figsize=(6.4,3.2))
for i,(n,k) in enumerate(rows):
    v=R[k];ba=v['bacc'];lo,hi=v['bacc_ci']
    ax.barh(i,100*ba,color=B,height=.55);ax.errorbar(100*ba,i,xerr=[[100*(ba-lo)],[100*(hi-ba)]],color=INK,capsize=3,lw=1)
    ax.text(100*hi+1.2,i,f"{100*ba:.1f}",va='center',color=INK,fontsize=8)
rb=json.load(open('res/runs.json'))['F14|RF']['bacc']
ax.barh(len(rows),100*rb,color=O,height=.55);ax.text(100*rb+1.2,len(rows),f"{100*rb:.1f}",va='center',fontsize=8)
ax.axvline(25,color=GR,ls='--',lw=1);ax.text(25.5,-.75,'chance 25%',color=GR,fontsize=7.5)
ax.set_yticks(range(len(rows)+1));ax.set_yticklabels([n for n,_ in rows]+['Leave-one-firing-block-out']);ax.invert_yaxis()
ax.set_xlim(0,100);ax.set_xlabel('Balanced accuracy, %')
for s in('top','right'):ax.spines[s].set_visible(False)
plt.tight_layout();plt.savefig('fig/fig_protocols.png',dpi=300)
# timeline
d['ts']=pd.to_datetime(d.timestamp,utc=True);u=d.groupby('uuid').agg(ts=('ts','min'),c=('class','first'),s=('session','first')).reset_index()
cm={'Pistol':'#0072B2','Revolver':'#E69F00','Rifle':'#009E73','Shotgun':'#CC79A7'}
fig,axs=plt.subplots(1,2,figsize=(6.6,2.6),gridspec_kw={'width_ratios':[1,1]})
for a,s in zip(axs,(1,2)):
    x=u[u.s==s];t0=x.ts.min()
    for c,col in cm.items():
        z=x[x.c==c];a.scatter((z.ts-t0).dt.total_seconds()/60,[list(cm).index(c)]*len(z),s=9,color=col,marker='|',linewidths=1.2)
    a.set_yticks(range(4));a.set_yticklabels(list(cm) if s==1 else []);a.invert_yaxis();a.set_title(f'Session {s} ({t0:%d %b %Y})',fontsize=9);a.set_xlabel('Minutes since first recording')
    for sp in('top','right'):a.spines[sp].set_visible(False)
plt.tight_layout();plt.savefig('fig/fig_blocks.png',dpi=300)
