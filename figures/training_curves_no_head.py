import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd, sys
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
import os; D=os.path.join(os.path.dirname(__file__),'..','results','training_histories')+os.sep
for m,n in [('DenseNet121',5),('VGG19',6),('ResNet50',7)]:
    h=pd.read_csv(D+f'{m}_NoUncertainty_FIXED_history.csv'); e=h.epoch+1; b=int(h.val_loss.idxmin())+1
    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    for a,(tr,va,yl,tt) in zip(ax,[('train_loss','val_loss','Loss','(a) Loss'),('train_f1','val_f1','F1-score (threshold 0.5)','(b) F1-score')]):
        a.plot(e,h[tr],'-o',ms=4,color='#1f77b4',label='Training'); a.plot(e,h[va],'-s',ms=4,color='#d62728',label='Validation')
        a.axvline(b,ls='--',color='grey',lw=1); a.set_xlabel('Epoch'); a.set_ylabel(yl); a.set_title(tt,loc='left',fontweight='bold')
        a.set_xticks(list(e)); a.grid(alpha=0.3); a.spines[['top','right']].set_visible(False)
    ax[0].annotate(f'Lowest validation loss\n(epoch {b})',xy=(b,h.val_loss.min()),xytext=(b+0.3,h.val_loss.min()+0.2),fontsize=8.5,color='#444',arrowprops=dict(arrowstyle='-',color='grey',lw=0.8))
    ax[1].legend(frameon=False,loc='upper left')
    fig.tight_layout(); fig.savefig(f'Figure{n}_r2.png',dpi=300,facecolor='white'); plt.close(fig)
    print(m,n,b,len(h),round(h.val_loss.min(),3),round(h.val_loss.iloc[-1],3),round(h.train_loss.iloc[0],3),round(h.train_loss.iloc[-1],3),round(h.val_f1.min(),3),round(h.val_f1.max(),3))
