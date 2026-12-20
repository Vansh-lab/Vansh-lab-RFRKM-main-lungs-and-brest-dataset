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

# ---- f01 overview
fig,ax=plt.subplots(figsize=(7.2,2.7)); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
w=0.145; gap=0.026; xs=[0.005+i*(w+gap) for i in range(6)]
labels=[('Four public sets\n17,461 images\nCT and histology','#e8f0fa'),('Binary labels\ncancerous /\nnon-cancerous','#e8f0fa'),('Stratified split\n35/35/30 %\nseeds 42, 70, 165','#fff6d6'),('Frozen ImageNet\nbackbone\n(no training)','#fde7e4'),('RFRKM head\nkernel K, solve\nβ in closed form','#fde7e4'),('Score s(x)\ncancerous vs\nnon-cancerous','#e3f4e8')]
for x,(t,c) in zip(xs,labels): box(ax,x,0.45,w,0.40,t,fc=c,fs=6.8)
for a_,b_ in zip(xs[:-1],xs[1:]): arrow(ax,a_+w,0.65,b_,0.65)
ax.text(0.5,0.96,'Study pipeline',ha='center',fontsize=9.5,fontweight='bold')
box(ax,xs[2],0.04,w+0.01,0.27,'validation part:\nchoose σ, C, c₁',fc='#f3ecfa',ec=PU,fs=6.8); arrow(ax,xs[2]+w/2,0.45,xs[2]+w/2,0.31,PU)
box(ax,xs[3]+0.02,0.04,w+0.04,0.27,'8 baseline heads on\nthe same features',fc='#f3ecfa',ec=PU,fs=6.8); arrow(ax,xs[3]+w/2,0.45,xs[3]+w/2+0.02,0.31,PU)
box(ax,xs[4]+0.06,0.04,0.29,0.27,'test part, used once:\nacc., F1, MCC, AUC, CIs,\nrank tests, duplicates',fc='#e3f4e8',ec=GR,fs=6.8); arrow(ax,xs[5]+w/2,0.45,xs[5]+w/2,0.31,GR)
save(fig,'f01.png')

# ---- f02 dataset composition
src=['LC25000\n(histo.)','IQ-\nOTHNCCD\n(CT)','Maleki\net al.\n(CT)','Chest\nCT-Scan\n(CT)']
canc=[10000,561,238,785]; non=[5000,536,126,215]
fig,ax=plt.subplots(figsize=(3.45,2.5)); x=np.arange(4)
ax.bar(x,canc,color=RD,label='cancerous'); ax.bar(x,non,bottom=canc,color=BL,label='non-cancerous')
for i in range(4): ax.text(i,canc[i]+non[i]+250,f'{canc[i]+non[i]:,}',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(src,fontsize=6.5); ax.set_ylabel('images'); ax.legend(frameon=False,fontsize=7.5); ax.set_ylim(0,17000)
save(fig,'f02.png')

# ---- f04 architecture
fig,ax=plt.subplots(figsize=(7.2,2.2)); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
items=[('Image\n224×224×3','#e8f0fa'),('Frozen backbone\nx ∈ ℝᵈ','#fde7e4'),('Standardise\n(train mean, std)','#fff6d6'),('Kernel matrix\nK=RBF+XXᵀ','#fff6d6'),('Solve once\nβ=(K/C+c₁I)⁻¹Y','#fde7e4'),('Score\ns=f₁−f₀','#e3f4e8')]
w=0.145; gap=0.026; xs=[0.005+i*(w+gap) for i in range(6)]
for x,(t,c) in zip(xs,items): box(ax,x,0.38,w,0.36,t,fc=c,fs=6.8)
for i in range(5): arrow(ax,xs[i]+w,0.56,xs[i+1],0.56)
ax.text(0.5,0.92,'RFRKM on frozen deep features',ha='center',fontsize=9.5,fontweight='bold')
ax.text(0.5,0.14,'Only β is learned. The backbone is not updated and no gradient step is taken.\nσ, C and c₁ are chosen on the validation part.',ha='center',fontsize=7.5,style='italic')
save(fig,'f04.png')

DFN=dict(acc=99.58,sens=99.5975,spec=99.5460,f1=99.6835,mcc=99.0606,tn=877,fp=4,fn=7,tp=1732)
# ---- f08 grouped accuracy
fig,axs=plt.subplots(1,3,figsize=(7.2,2.2),sharey=True)
cols=[RD,BL,'#5aa9e6',GR,OR,'#c76aa8','#222',GY]
for ax,bb in zip(axs,BB):
    d=S[S.backbone==bb].set_index('model').loc[MODELS]
    err=100-d.accuracy_mean.values; sd=d.accuracy_std.values
    ax.bar(range(8),err,yerr=sd,color=cols,capsize=2,error_kw=dict(lw=0.8))
    for i,e in enumerate(err): ax.text(i,e+sd[i]+0.012,f'{e:.2f}',ha='center',fontsize=6.2)
    ax.bar(8.4,100-DFN['acc'],color='#888',hatch='////',edgecolor='white'); ax.text(8.4,100-DFN['acc']+0.012,f"{100-DFN['acc']:.2f}",ha='center',fontsize=6.2)
    ax.set_xticks(list(range(8))+[8.4]); ax.set_xticklabels(['RFRKM','SVM-R','SVM-L','LogR','RF','KNN','Ridge','RVFL','Distill-\nFusionNet*'],rotation=55,fontsize=6.8,ha='right'); ax.set_title(BN[bb],fontsize=8.5)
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
    ax.set_ylim(98.9 if m=='mcc' else 99.4,100.12); ax.set_xticks(range(3)); ax.set_xticklabels(['R50','EffB0','D121'],fontsize=7.5); ax.set_title(t,fontsize=8.5)
h_,l_=axs[3].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=3,frameon=False,fontsize=7); axs[0].set_ylabel('%')
fig.tight_layout(rect=(0,0.07,1,1)); save(fig,'f09.png')

# ---- f10 CD diagram
rk=pd.read_csv(D+'stats_lung_cd.csv'); cd=float(rk.CD_alpha05.iloc[0])
rk=rk.sort_values('avg_rank'); 
fig,ax=plt.subplots(figsize=(6.0,2.0)); ax.set_xlim(0.7,8.3); ax.set_ylim(0,1); ax.axis('off')
ax.plot([1,8],[0.8,0.8],'k',lw=1)
for r in range(1,9): ax.plot([r,r],[0.8,0.84],'k',lw=1); ax.text(r,0.9,str(r),ha='center',fontsize=8)
ax.plot([1,1+cd],[0.97,0.97],'k',lw=3); ax.text(1+cd/2,1.03,f'CD = {cd:.2f}',ha='center',fontsize=7.5)
names=list(rk.model); vals=list(rk.avg_rank)
# left side best 4, right side others
left=range(0,4); right=range(4,8)
for j,i in enumerate(left):
    y=0.62-0.13*j; ax.plot([vals[i],vals[i]],[0.8,y],lw=0.9,color=RD if names[i]=='RFRKM-final' else '#444'); ax.plot([0.75,vals[i]],[y,y],lw=0.9,color=RD if names[i]=='RFRKM-final' else '#444')
    ax.text(0.73,y+0.01,f'{names[i]} ({vals[i]:.2f})',ha='right',fontsize=7.5,color=RD if names[i]=='RFRKM-final' else 'k',fontweight='bold' if names[i]=='RFRKM-final' else 'normal')
for j,i in enumerate(right):
    y=0.62-0.13*j; ax.plot([vals[i],vals[i]],[0.8,y],lw=0.9,color='#444'); ax.plot([vals[i],8.27],[y,y],lw=0.9,color='#444')
    ax.text(8.3,y+0.01,f'({vals[i]:.2f}) {names[i]}',ha='left',fontsize=7.5)
ax.invert_xaxis() if False else None
save(fig,'f10.png')

# ---- f11 confusion matrices (chosen variant per seed, DenseNet-121)
ch=pd.read_csv(D+'Lung_rfrkm_choice.csv'); dn=pd.read_csv(D+'Lung_frozen_densenet121.csv')
fig,axs=plt.subplots(1,4,figsize=(7.2,2.3))
for ax,run in zip(axs,['split42','split70','split165','DFN']):
    if run=='DFN':
        tn,fp,fn,tp=DFN['tn'],DFN['fp'],DFN['fn'],DFN['tp']; pk='printed'
    else:
        pk=ch[(ch.backbone=='densenet121')&(ch.run==run)].picked.values[0]
        r=dn[(dn.run==run)&(dn.model==pk)].iloc[0]; tn,fp,fn,tp=int(r.tn),int(r.fp),int(r.fn),int(r.tp)
    M=np.array([[tn,fp],[fn,tp]]); ax.imshow(M,cmap='Blues',vmax=M.max()*1.3)
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{M[i,j]}',ha='center',va='center',fontsize=10,color='white' if M[i,j]>1000 else 'k')
    ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_xticklabels(['non-c.','cancerous'],fontsize=7); ax.set_yticklabels(['non-c.','cancerous'],fontsize=7,rotation=90,va='center')
    ax.set_xlabel('predicted',fontsize=7.5)
    ax.set_title(('Distill-FusionNet*\n(printed, 2,620 images)' if run=='DFN' else f'seed {run[5:]} ({pk})')+f'\nacc {100*(tn+tp)/M.sum():.2f}%, errors {fp+fn}',fontsize=7)
axs[0].set_ylabel('true',fontsize=7.5)
fig.tight_layout(); save(fig,'f11.png')

# ---- f12 sensitivity (val acc vs sigma, coloured by lambda=C*c1)
T=pd.read_csv(D+'tuning_Lung_frozen_densenet121.csv'); T=T[T.model.isin(['RFRKM','RFRKM-scaled'])]
P=T.params.apply(json.loads).apply(pd.Series); T=pd.concat([T.reset_index(drop=True),P.reset_index(drop=True)],axis=1); T['lam']=np.log10(T.C*T.c1)
fig,axs=plt.subplots(1,2,figsize=(7.2,2.5))
for ax,mod in zip(axs,['RFRKM','RFRKM-scaled']):
    t=T[T.model==mod]; sc=ax.scatter(np.log2(t.sig),100*t.val_acc,c=t.lam,cmap='viridis',s=16,edgecolor='none')
    ax.set_xlabel('log₂ σ'); ax.set_title(mod+' (DenseNet-121, three seeds pooled)',fontsize=8); ax.set_ylim(max(95,100*t.val_acc.min()-0.2),100.05)
axs[0].set_ylabel('validation accuracy (%)'); cb=fig.colorbar(sc,ax=axs,fraction=0.025); cb.set_label('log₁₀(C·c₁)',fontsize=7.5)
save(fig,'f12.png')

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
for a_ in axs: a_.axhline(DFN['acc'],color='#555',ls='--',lw=1.1); a_.text(a_.get_xlim()[0],DFN['acc']+0.01,' Distill-FusionNet* (printed; time not reported)',fontsize=6,color='#555')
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
    ax.set_xticks(x); ax.set_xticklabels(mm,rotation=30,ha='right',fontsize=6.8); ax.set_title(BN[bb],fontsize=8.5); ax.axhline(DFN['acc'],color='#555',ls='--',lw=1.1); ax.set_ylim(99.5,100.06)
axs[0].set_ylabel('accuracy (%)'); axs[0].legend(frameon=False,fontsize=6.5,loc='upper left',ncol=2)
fig.tight_layout(); save(fig,'f14.png')

# ---- f16 reported vs ours
rep=[('VGG16 (fine-tuned)',92.21),('DenseNet121 (fine-tuned)',98.95),('ResNet50 (fine-tuned)',99.08),('Distill-FusionNet student (paper)',99.58),('EfficientNet-B0 (fine-tuned)',99.71),('EfficientNet-B2 (fine-tuned)',99.75)]
ours=[('RFRKM-final, ResNet-50',99.86),('RFRKM-final, EfficientNet-B0',99.88),('RFRKM-final, DenseNet-121',99.91)]
fig,ax=plt.subplots(figsize=(7.2,2.9))
lab=[r[0] for r in rep]+['']+[o[0] for o in ours]; val=[r[1] for r in rep]+[np.nan]+[o[1] for o in ours]
col=[PU]*len(rep)+['w']+[RD]*3
for i,(l,v,c) in enumerate(zip(lab,val,col)):
    if v==v: ax.barh(i,v,color=c,height=0.65); ax.text(v+0.05,i,f'{v:.2f}',va='center',fontsize=7.5)
ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab,fontsize=7.5); ax.set_xlim(91.5,100.5); ax.invert_yaxis(); ax.set_xlabel('test accuracy (%); axis starts at 91.5')
ax.set_title('Printed Distill-FusionNet numbers (their split) vs RFRKM-final (our split): not like-for-like',fontsize=8.2)
save(fig,'f16.png')

# ---- f17 head diagram
fig,ax=plt.subplots(figsize=(7.2,3.0)); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.text(0.01,0.93,'Distill-FusionNet (Tomal et al.)',fontsize=8.8,fontweight='bold',color=PU)
for x,t,w in [(0.01,'Image',0.08),(0.12,'EfficientNet-B0\nteacher (trained,\nfrozen during KD)',0.2),(0.36,'soft targets\np_t = softmax(z_t/T)\nT = 2',0.2),(0.60,'CNN-4 student\n105,344 params,\nloss αL_soft+(1−α)L_hard',0.24),(0.88,'Class\n+ Grad-\nCAM++',0.11)]:
    box(ax,x,0.58,w,0.28,t,fc='#f3ecfa',ec=PU,fs=7)
for a,b in [(0.09,0.12),(0.32,0.36),(0.56,0.60),(0.84,0.88)]: arrow(ax,a,0.72,b,0.72,PU)
ax.text(0.01,0.42,'RFRKM (this study)',fontsize=8.8,fontweight='bold',color=RD)
for x,t,w in [(0.01,'Image',0.08),(0.12,'Frozen ImageNet\nbackbone\n(not trained)',0.2),(0.36,'Kernel K\nRBF + linear',0.2),(0.60,'β = (K/C + c₁I)⁻¹Y\none linear solve',0.24),(0.88,'Class\nscore',0.11)]:
    box(ax,x,0.08,w,0.28,t,fc='#fde7e4',ec=RD,fs=7)
for a,b in [(0.09,0.12),(0.32,0.36),(0.56,0.60),(0.84,0.88)]: arrow(ax,a,0.22,b,0.22,RD)
save(fig,'f17.png')
print('ok')
