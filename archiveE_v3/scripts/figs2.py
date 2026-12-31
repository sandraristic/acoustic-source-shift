import json,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9})
R=json.load(open('res/v2_rf.json'))
rows=[('P1 Random','random'),('P2 Recording-grouped','uuid'),('P3 Event-grouped','ev5'),('P4 Leave-one-device-out','dev_purged'),('P5 Leave-one-microphone-out','mic_purged'),('P6a Session 1 → 2','s1to2'),('P6b Session 2 → 1','s2to1'),('P7 Leave-one-block-out','block')]
fig,ax=plt.subplots(figsize=(6.4,3.6))
for i,(n,p) in enumerate(rows):
    v=R[f'shot|{p}|RF']['uuid'];b=100*v['bacc'];c='#D55E00' if p=='block' else ('#8C8C8C' if p in('s1to2','s2to1') else '#0072B2')
    ax.barh(i,b,color=c,height=.55)
    if 'bacc_ci' in v:
        lo,hi=100*v['bacc_ci'][0],100*v['bacc_ci'][1];ax.errorbar(b,i,xerr=[[b-lo],[hi-b]],color='#222',capsize=3,lw=1);x=hi+1.2
    else: x=b+1.2
    ax.text(x,i,f'{b:.1f}',va='center',fontsize=8)
    ax.plot(100*R[f'clip|{p}|RF']['uuid']['bacc'],i,marker='D',color='white',mec='#222',ms=5,zorder=5)
ax.axvline(25,color='#888',ls='--',lw=1);ax.text(25.5,-.7,'chance 25%',color='#666',fontsize=7.5)
ax.plot([],[],marker='D',color='white',mec='#222',ls='',label='whole-clip features');ax.legend(loc='lower right',frameon=False,fontsize=8)
ax.set_yticks(range(len(rows)));ax.set_yticklabels([n for n,_ in rows]);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('Balanced accuracy, % (recording level)')
for s in('top','right'):ax.spines[s].set_visible(False)
plt.tight_layout();plt.savefig('fig/fig_protocols2.png',dpi=300)
