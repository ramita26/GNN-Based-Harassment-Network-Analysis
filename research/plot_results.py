from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument('--results',default='research/combined_results')
a=ap.parse_args()
root=Path(a.results); d=pd.read_csv(root/'summary.csv')
order=['Dummy','Logistic Regression','Random Forest','GCN','GAT','GraphSAGE','Directed GCN']
d=d.set_index('model').loc[order].reset_index()
names=['Majority','Logistic\nregression','Random\nforest','GCN','GAT','GraphSAGE','Directed\nGCN']
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,metric,title in zip(axs,['macro_f1','average_precision'],['Macro F1','Average precision']):
    y=d[metric+'_mean']*100; err=d[metric+'_std'].fillna(0)*100
    ax.bar(np.arange(len(d)),y,yerr=err,capsize=3,
           color=['#a8adb4','#84949a','#84949a','#277a70','#678eb6','#678eb6','#678eb6'],
           edgecolor='#38424a',linewidth=.5)
    ax.set_xticks(np.arange(len(d)),names,fontsize=9,rotation=28,ha='right')
    ax.set_ylabel('Score (%)');ax.set_title(title,fontweight='bold')
    ax.set_ylim(0,100 if metric=='macro_f1' else 60)
    ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    for i,(v,e) in enumerate(zip(y,err)):
        ax.text(i,v+e+1.5,f'{v:.1f}',ha='center',fontsize=8)
fig.suptitle('Hateful-account classification: repeated transductive evaluation',fontweight='bold')
fig.savefig(root/'model_comparison.png',dpi=300,bbox_inches='tight')
fig.savefig(root/'model_comparison.svg',bbox_inches='tight')
plt.close(fig)
