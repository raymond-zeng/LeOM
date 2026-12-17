"""Publication figure from the compact Phase 3 audit and earlier rate tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    dest = Path('results/phase3')
    data = json.loads((dest/'audit.json').read_text())
    if data['missing']:
        raise ValueError('All arms required')
    rates, contrasts = data['arms'], data['contrasts']
    with Path('results/phase1/stage1/rates.csv').open() as f:
        old = {r['label']:float(r['success_pct']) for r in csv.DictReader(f)}
    ink, muted, teal, orange = '#172C43', '#53677a', '#007b70', '#bd521a'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#bfccd4','text.color':ink,'axes.labelcolor':muted,
                         'xtick.color':muted,'ytick.color':muted,'axes.titlecolor':ink,
                         'pdf.fonttype':42})
    fig, ax = plt.subplots(2,2,figsize=(13,8))
    fig.subplots_adjust(left=.077,right=.97,bottom=.125,top=.83,wspace=.60,hspace=.56)
    fig.text(.077,.945,'PushT   /   Calibration helps at depth five. Wider one-hop search still loses ground.',
             fontsize=16,fontweight='bold')
    fig.text(.077,.903,'1,000 paired starts per evaluation   •   Flow M8, radius 12   •   One training seed',color=muted)
    def title(a,s):
        a.set_title(s,loc='left',fontsize=12,pad=12,fontweight='bold')
        a.set_axisbelow(True)
    a=ax[0,0]
    title(a,'A    Nominal success by width and depth')
    a.grid(axis='y',alpha=.23)
    for name,base,label,color,offset in [('raw',old['M8 matched'],'Raw single',muted,-15),
                                        ('full',rates['full_k5']['success_pct'],'Calibrated single',teal,8)]:
        y=[rates[f'{name}_s{s}']['success_pct'] for s in (8,64,768)]
        a.plot(range(3),y,'o-',lw=2,color=color,label=label)
        a.plot(3.4,base,'D',color=color)
        for x,v in [(2,y[2]),(3.4,base)]:
            a.annotate(f'{v:.1f}',(x,v),xytext=(0,offset if x>2 else (-15 if name=='full' else 8)),
                       textcoords='offset points',ha='center',color=color)
    a.set(xticks=[0,1,2,3.4],xticklabels=['8','64','768','768'],ylim=(65,79.5),
          ylabel='Task success (%)',xlim=(-.25,3.8))
    a.axvline(2.7,ls=':',color=muted)
    a.text(1,78.3,'Depth 1',ha='center')
    a.text(3.27,78.3,'Depth 5',ha='center')
    a.legend(frameon=False,loc='lower left',fontsize=9)
    def forest(a,rows,lim,label):
        a.axvline(0,color=muted,ls='--',lw=1)
        a.grid(axis='x',alpha=.2)
        for i,(_,key) in enumerate(rows):
            r=contrasts[key]
            lo,hi=r['ci_pp']
            x=r['delta_pp']
            a.plot([lo,hi],[i,i],lw=2,color=muted)
            a.scatter(x,i,s=45,color=teal if x>=0 else orange,zorder=3)
            a.text(1.02,i,f'{x:+.1f}',va='center',transform=a.get_yaxis_transform())
        a.set(yticks=range(len(rows)),yticklabels=[v[0] for v in rows],
              xlim=lim,ylim=(len(rows)-.5,-.5),xlabel=label)
    title(ax[0,1],'B    Change from aligned depth five')
    forest(ax[0,1],[(label,arm+' - k5') for label,arm in [
        ('8 continuations','ens_768x8'),('96 candidates','ens_96x1'),
        ('Within-horizon shuffle','ens_shuffle_k'),('Global shuffle','ens_shuffle'),
        ('Monte Carlo noise','ens_mc_noise'),('Depth 1, horizon ≤4','ens_cap4')]],
        (-14,4),'Difference from 75.9% (percentage points)')
    a=ax[1,0]
    title(a,'C    First-command duration on 996 shared starts')
    hist=json.loads((dest/'first.json').read_text())
    for n,(name,values,color) in enumerate([('Depth 1',hist['k1_block_counts'],muted),
                                        ('Depth 5',hist['k5_block_counts'],teal),
                                        ('Depth 1, cap 4',rates['ens_cap4']['first_hist'],orange)]):
        a.bar(np.arange(1,9)+(n-1)*.26,np.asarray(values)/9.96,width=.25,label=name,color=color)
    a.set(xticks=range(1,9),xlabel='Executed action blocks',ylabel='Share of starts (%)',ylim=(0,40))
    a.legend(frameon=False,ncol=3,loc='upper center',fontsize=9)
    title(ax[1,1],'D    Cross-episode calibrated single')
    forest(ax[1,1],[(label,'pooled cross_single_cal - cross_'+key) for label,key in [
        ('vs flat Flow','flat'),('vs uniform','uniform'),('vs geometry','geo'),
        ('vs raw single','single'),('vs raw ensemble','ensemble'),('vs calibrated ensemble','ensemble_cal')]],
        (-5,12),'Calibrated single minus comparator (percentage points)')
    fig.text(.077,.028,'Bars in B and D show paired 95% bootstrap intervals. B clusters by source episode. D resamples source and goal episodes separately.',
             fontsize=9,color=muted)
    for ext in ('pdf','png'):
        fig.savefig(dest/f'phase3.{ext}',dpi=180,bbox_inches='tight')


if __name__=='__main__':
    main()
