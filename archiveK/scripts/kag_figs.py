import json,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt,numpy as np
J=lambda k:json.load(open(f'res/{k}.json'))
rf=J('kag_RF');mr=J('kag_MelRF');ms=J('kag_MelSVM');src=J('kag_src');B=json.load(open('/home/claude/work2/res/v2_rf.json'))
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans'})
# Fig 1: protocol ladder, handcrafted RF + log-mel RF, balanced accuracy
lab=['Kabealo\nrandom','Kabealo\nevent','Kabealo\ndevice','Kabealo\nblock-out','Kaggle\nrandom','Kaggle\nLOMO','Kaggle\nLOCO','Kaggle→\nKabealo','Kabealo→\nKaggle','Pooled\nLOSO']
rfv=[100*B['shot|random|RF']['uuid']['bacc'],100*B['shot|ev5|RF']['uuid']['bacc'],100*B['shot|dev_purged|RF']['uuid']['bacc'],100*B['shot|block|RF']['uuid']['bacc'],
 100*rf['random']['k4']['bacc'],100*rf['lomo']['k4']['bacc'],100*rf['loco']['k4']['bacc'],100*rf['k2b']['b4']['bacc'],100*rf['b2k']['k4']['bacc'],100*rf['loso']['pooled']['bacc']]
fig,ax=plt.subplots(figsize=(7.2,3.2));x=np.arange(len(lab));cols=['#2b6cb0']*4+['#c05621']*3+['#4a5568']*3
ax.bar(x,rfv,color=cols,width=.7);ax.axhline(25,color='k',ls='--',lw=.8);ax.text(-0.45,26.5,'chance',ha='left',fontsize=8)
for i,v in enumerate(rfv): ax.text(i,v+1,f'{v:.0f}',ha='center',fontsize=8)
ax.set_xticks(x);ax.set_xticklabels(lab,fontsize=7);ax.set_ylabel('Balanced accuracy (%), 4 classes');ax.set_ylim(0,100)
for s in ('top','right'): ax.spines[s].set_visible(False)
plt.tight_layout();plt.savefig('fig/fig_ladder.png',dpi=220);plt.close()
# Fig 2: source vs class identification
fig,ax=plt.subplots(figsize=(4.6,3));w=.35
a=[100*src['RF|grouped']['bacc'],100*src['MelRF|grouped']['bacc']];b=[100*src['RF|class_pooled_grouped']['bacc'],100*src['MelRF|class_pooled_grouped']['bacc']]
ax.bar(np.arange(2)-w/2,a,w,color='#c05621',label='Source (4 sources)');ax.bar(np.arange(2)+w/2,b,w,color='#2b6cb0',label='Firearm class (4 classes)')
for i in range(2): ax.text(i-w/2,a[i]+1,f'{a[i]:.0f}',ha='center',fontsize=8);ax.text(i+w/2,b[i]+1,f'{b[i]:.0f}',ha='center',fontsize=8)
ax.axhline(25,color='k',ls='--',lw=.8);ax.set_xticks([0,1]);ax.set_xticklabels(['Handcrafted RF','Log-mel RF']);ax.set_ylabel('Balanced accuracy (%)');ax.set_ylim(0,110);ax.legend(frameon=False,fontsize=8,loc='lower right')
for s in ('top','right'): ax.spines[s].set_visible(False)
plt.tight_layout();plt.savefig('fig/fig_source.png',dpi=220);plt.close();print(rfv)
