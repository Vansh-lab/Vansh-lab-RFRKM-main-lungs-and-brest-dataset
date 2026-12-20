import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':100})
BL,RD,GR,OR,PU,GY='#2b6cb0','#c0392b','#2e8b57','#d98c1f','#7a5ea8','#8a8f98'
D='data/'; F='figs/'
S=pd.read_csv(D+'Lung_summary.csv')
BB=['resnet50','efficientnet_b0','densenet121']; BN={'resnet50':'ResNet-50','efficientnet_b0':'EfficientNet-B0','densenet121':'DenseNet-121'}
MODELS=['RFRKM-final','SVM-RBF','SVM-linear','LogReg','RandomForest','KNN','Ridge','RVFL']
def save(fig,name): fig.savefig(F+name,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)
def box(ax,x,y,w,h,txt,fc='#e8f0fa',ec='#2b6cb0',fs=8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.015',fc=fc,ec=ec,lw=1.1))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',wrap=True)
def arrow(ax,x1,y1,x2,y2,c='#333'): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,lw=1.2,color=c))

DFN=dict(acc=99.58,sens=99.5975,spec=99.5460,f1=99.6835,mcc=99.0606,tn=877,fp=4,fn=7,tp=1732)
DM=pd.read_csv("distill/lung_distill_metrics.csv")
C4=DM[(DM.model=='cnn4')&(DM.loss=='paper')]; TE=DM[DM.model.str.startswith('teacher')]
M4=dict(acc=C4.accuracy.mean(),sens=C4.sensitivity.mean(),spec=C4.specificity.mean(),f1=C4.f1.mean(),mcc=C4.mcc.mean()*100)
# ---- f08 grouped accuracy
fig,axs=plt.subplots(1,3,figsize=(7.2,2.2),sharey=True)
cols=[RD,BL,'#5aa9e6',GR,OR,'#c76aa8','#222',GY]
for ax,bb in zip(axs,BB):
    d=S[S.backbone==bb].set_index('model').loc[MODELS]
    err=100-d.accuracy_mean.values; sd=d.accuracy_std.values
    ax.bar(range(8),err,yerr=sd,color=cols,capsize=2,error_kw=dict(lw=0.8))
    for i,e in enumerate(err): ax.text(i,e+sd[i]+0.012,f'{e:.2f}',ha='center',fontsize=6.2)
    ax.bar(9.5,100-C4.accuracy.mean(),yerr=C4.accuracy.std(),color='#d98c1f',capsize=2,error_kw=dict(lw=0.8)); ax.text(9.5,100-C4.accuracy.mean()+C4.accuracy.std()+0.012,f'{100-C4.accuracy.mean():.2f}',ha='center',fontsize=6.2)
    ax.bar(8.4,100-DFN['acc'],color='#888',hatch='////',edgecolor='white'); ax.text(8.4,100-DFN['acc']+0.012,f"{100-DFN['acc']:.2f}",ha='center',fontsize=6.2)
    ax.set_xticks(list(range(8))+[8.4,9.5]); ax.set_xticklabels(['RFRKM','SVM-R','SVM-L','LogR','RF','KNN','Ridge','RVFL','DFN*','DFN-4'],rotation=55,fontsize=6.8,ha='right'); ax.set_title(BN[bb],fontsize=8.5)
axs[0].set_ylabel('test error (100 − accuracy, %)')
fig.tight_layout(); save(fig,'f08.png')

# ---- f09 metric profile
fig,axs=plt.subplots(1,4,figsize=(7.2,2.2))
met=[('recall','Sensitivity'),('specificity','Specificity'),('f1','F1-score'),('mcc','MCC×100')]
for ax,(m,t) in zip(axs,met):
    for k,(mod,c) in enumerate([('RFRKM-final',RD),('SVM-RBF',BL)]):
        v=[S[(S.backbone==b)&(S.model==mod)][m+'_mean'].values[0]*(100 if m=='mcc' else 1) for b in BB]
        ax.bar(np.arange(3)+k*0.38-0.19,v,0.36,color=c,label=mod)
    ax.axhline(DFN[{'recall':'sens','specificity':'spec','f1':'f1','mcc':'mcc'}[m]],color='#555',ls='--',lw=1.1,label='Distill-FusionNet* (printed)')
    ax.axhline(M4[{'recall':'sens','specificity':'spec','f1':'f1','mcc':'mcc'}[m]],color='#d98c1f',ls=':',lw=1.4,label='DFN CNN4 (ours, re-trained)')
    ax.set_ylim(98.4 if m=='mcc' else 99.2,100.12); ax.set_xticks(range(3)); ax.set_xticklabels(['R50','EffB0','D121'],fontsize=7.5); ax.set_title(t,fontsize=8.5)
h_,l_=axs[3].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=4,frameon=False,fontsize=6.5); axs[0].set_ylabel('%')
fig.tight_layout(rect=(0,0.07,1,1)); save(fig,'f09.png')

# ---- f11 confusion matrices (chosen variant per seed, DenseNet-121)
ch=pd.read_csv(D+'Lung_rfrkm_choice.csv'); dn=pd.read_csv(D+'Lung_frozen_densenet121.csv')
fig,axs=plt.subplots(1,5,figsize=(7.4,2.3))
for ax,run in zip(axs,['split42','split70','split165','OURS','DFN']):
    if run=='OURS':
        _r=C4[C4.seed==42].iloc[0]; tn,fp,fn,tp=int(_r.tn),int(_r.fp),int(_r.fn),int(_r.tp); pk='ours'
    elif run=='DFN':
        tn,fp,fn,tp=DFN['tn'],DFN['fp'],DFN['fn'],DFN['tp']; pk='printed'
    else:
        pk=ch[(ch.backbone=='densenet121')&(ch.run==run)].picked.values[0]
        r=dn[(dn.run==run)&(dn.model==pk)].iloc[0]; tn,fp,fn,tp=int(r.tn),int(r.fp),int(r.fn),int(r.tp)
    M=np.array([[tn,fp],[fn,tp]]); ax.imshow(M,cmap='Blues',vmax=M.max()*1.3)
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{M[i,j]}',ha='center',va='center',fontsize=10,color='white' if M[i,j]>1000 else 'k')
    ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_xticklabels(['non-c.','cancerous'],fontsize=7); ax.set_yticklabels(['non-c.','cancerous'],fontsize=7,rotation=90,va='center')
    ax.set_xlabel('predicted',fontsize=7.5)
    ax.set_title(('Distill-FusionNet*\n(printed, 2,620 images)' if run=='DFN' else ('DFN CNN4 (ours)\nseed 42, 5,239 images' if run=='OURS' else f'seed {run[5:]} ({pk})'))+f'\nacc {100*(tn+tp)/M.sum():.2f}%, errors {fp+fn}',fontsize=6.3)
axs[0].set_ylabel('true',fontsize=7.5)
fig.tight_layout(); save(fig,'f11.png')

# ---- f13 efficiency
fig,axs=plt.subplots(1,2,figsize=(7.2,2.4))
d=S[S.backbone=='densenet121'].set_index('model').loc[MODELS]
for m in MODELS:
    axs[0].scatter(d.loc[m,'train_time_mean'],d.loc[m,'accuracy_mean'],s=60 if m=='RFRKM-final' else 28,color=RD if m=='RFRKM-final' else BL)
    axs[0].annotate(m,(d.loc[m,'train_time_mean'],d.loc[m,'accuracy_mean']),fontsize=6.5,xytext=(3,3),textcoords='offset points')
axs[0].set_xscale('log'); axs[0].set_xlabel('fit time (s, log scale, 6,111 training images)'); axs[0].set_ylabel('test accuracy (%)'); axs[0].set_title('DenseNet-121 features',fontsize=8.5)
for m in MODELS:
    axs[1].scatter(d.loc[m,'infer_time_mean']/5239*1000,d.loc[m,'accuracy_mean'],s=60 if m=='RFRKM-final' else 28,color=RD if m=='RFRKM-final' else BL)
    axs[1].annotate(m,(d.loc[m,'infer_time_mean']/5239*1000,d.loc[m,'accuracy_mean']),fontsize=6.5,xytext=(3,3),textcoords='offset points')
for a_ in axs: a_.axhline(M4['acc'],color='#d98c1f',ls=':',lw=1.4); a_.axhline(DFN['acc'],color='#555',ls='--',lw=1.1); a_.text(a_.get_xlim()[0],DFN['acc']+0.01,' Distill-FusionNet* (printed; time not reported)',fontsize=6,color='#555')
axs[1].set_xscale('log'); axs[1].set_xlabel('test time per image (ms, log scale)'); axs[1].set_title('DenseNet-121 features',fontsize=8.5)
fig.tight_layout(); save(fig,'f13.png')

# ---- f14 clean subset
C=pd.read_csv(D+'Lung_clean_summary.csv'); 
fig,axs=plt.subplots(1,3,figsize=(7.2,2.1),sharey=True)
for ax,bb in zip(axs,BB):
    c=C[C.backbone==bb].set_index('model')
    mm=['RFRKM-final','SVM-RBF','SVM-linear','KNN']
    mm=[m for m in mm if m in c.index]
    x=np.arange(len(mm)); ax.bar(x-0.19,c.loc[mm,'acc_full_mean'],0.36,color=BL,label='full test'); ax.bar(x+0.19,c.loc[mm,'acc_clean_mean'],0.36,color=GR,label='clean subset')
    ax.set_xticks(x); ax.set_xticklabels(mm,rotation=30,ha='right',fontsize=6.8); ax.set_title(BN[bb],fontsize=8.5); ax.axhline(DFN['acc'],color='#555',ls='--',lw=1.1); ax.axhline(M4['acc'],color='#d98c1f',ls=':',lw=1.4); ax.set_ylim(99.3,100.06)
axs[0].set_ylabel('accuracy (%)'); axs[0].legend(frameon=False,fontsize=6.5,loc='upper left',ncol=2)
fig.tight_layout(); save(fig,'f14.png')
