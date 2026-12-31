"""Block diagram of the evaluation protocol (Fig. 1 of the manuscript). Run from archiveK/scripts; needs matplotlib and a serif font (Times New Roman or Liberation Serif)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family']='Liberation Serif'
fig,ax=plt.subplots(figsize=(6.3,7.0),dpi=300)
ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
INK='#222222'
def box(x,y,w,h,title,body,fill='#FFFFFF',tfs=8.2,bfs=7.4):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=fill,ec=INK,lw=0.8))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=tfs,fontweight='bold',color=INK)
    if body: ax.text(x+w/2,y+h-5.4,body,ha='center',va='top',fontsize=bfs,color=INK,linespacing=1.25)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,lw=0.9,color=INK,shrinkA=0,shrinkB=0))
G1,G2,G3='#F2F2F2','#E3E3E3','#D2D2D2'
# row 1 archives
box(1,89,48,10,'Archive E (edge-collected)','2,148 files, 549 recordings, 73 events\n4 firearms, several devices and microphones',G1)
box(51,89,48,10,'Archive K (Kaggle, 58 gun types)','1,100 clips of 44 gun models\ncollections D, S, O inferred from file names',G1)
arrow(25,89,25,84.4); arrow(75,89,75,84.4)
# row 2 audit
box(1,73.5,98,11,'1. Data audit from raw audio','remove 165 exact duplicates and 97 files shared with Archive E; near-duplicate screening\n→ 838 independent clips from 41 gun models (Archive K)',G2)
arrow(50,73.5,50,69)
# row 3 features
box(1,59,98,10,'2. Re-extracted representations','14 handcrafted features  |  128 log-mel summaries (mean, standard deviation per band)  |  64 × 42 log-mel matrix',G2)
arrow(50,59,50,54.5)
# row 4 ladder
ax.text(50,53.4,'3. Ladder of hold-out protocols (same features, models and metrics for both archives)',ha='center',va='top',fontsize=8.2,fontweight='bold',color=INK)
bw=31.3
box(1,34,bw,16.5,'Within Archive E','random\n→ event-grouped\n→ device / microphone held out\n→ firing block held out',G3,tfs=8,bfs=7.3)
box(34.35,34,bw,16.5,'Within Archive K','random\n→ leave-one-model-out\n→ leave-one-collection-out\n→ distance held out',G3,tfs=8,bfs=7.3)
box(67.7,34,bw-0.0,16.5,'Across archives','E → K and K → E transfer\nleave-one-source-out\n(four sources, common\nfour-class label set)',G3,tfs=8,bfs=7.3)
arrow(16.6,34,16.6,29.4); arrow(50,34,50,29.4); arrow(83.3,34,83.3,29.4)
# row 5 models
box(1,19.5,98,9.5,'4. Models on identical folds (no tuning on test folds)','handcrafted Random Forest  |  log-mel Random Forest  |  log-mel SVM  |  small CNN',G2)
arrow(25,19.5,25,15); arrow(75,19.5,75,15)
# row 6
box(1,5,48,10,'5. Metrics and uncertainty','balanced accuracy, macro one-vs-rest AUC,\ncluster-bootstrap intervals (events, gun models)',G1)
box(51,5,48,10,'6. Source-identification probe','source versus firearm class from the same\nfeatures, with grouped folds',G1)
arrow(25,5,25,2.6); arrow(75,5,75,2.6)
ax.plot([25,75],[2.6,2.6],color=INK,lw=0.9)
arrow(50,2.6,50,0.9)
ax.text(50,0.2,'Output: held-out result reported next to the random result, clip accounting table, released features and code',ha='center',va='top',fontsize=7.4,style='italic',color=INK)
fig.subplots_adjust(left=0.01,right=0.99,top=0.995,bottom=0.025)
fig.savefig('../figures/fig_protocol_flow.png',dpi=300,facecolor='white')
