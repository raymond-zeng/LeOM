"""Plot deadline curves and a reproducibly selected paired trajectory."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('results/utility')


def main():
    report = json.loads((ROOT/'room_summary.json').read_text())
    rows = report['arms']
    fig, (left, right) = plt.subplots(1,2,figsize=(11,5), gridspec_kw={'width_ratios':[1.24,1]})
    fig.subplots_adjust(left=.08,right=.975,wspace=.25,bottom=.25,top=.81)
    ink, blue, orange, gray = '#152f43', '#006d83', '#bc490e', '#626b73'
    fig.suptitle('TwoRoom   /   500 paired starts at a fixed goal offset of 75', x=.08,
                 y=.96, ha='left', weight='bold', fontsize=15, color=ink)
    for a, label, color, style in [('uniform','Uniform',gray,'-'),('raw1','K=1',orange,'-'),
                                    ('raw5','K=5',blue,'-'),('zero1','K=1, no penalty',orange,'--'),
                                    ('zero5','K=5, no penalty',blue,'--')]:
        left.plot([75,150,225],rows[a]['success_pct'],label=label,ls=style,marker='o',
                  color=color, lw=2, ms=5 if style=='-' else 3)
    left.set(xticks=[75,150,225],ylim=(10,100),xlabel='Primitive steps available',ylabel='Task success (%)')
    left.grid(axis='y',alpha=.18)
    left.spines[['top','right']].set_visible(False)
    left.set_title('Success by deadline',loc='left',weight='bold',color=ink)
    left.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5,-.2), fontsize=8, frameon=False)
    # First ordered example meeting declared contrast, irrespective of task outcome.
    choices = rows['shared_raw1']['timeout_cross_lanes']
    with np.load(ROOT/'room/shared_raw5.npz') as h:
        arrival = (h['complete'] & ~h['timeout'])[h['block']==0]
        steps = h['steps'][h['block']==0]
    with np.load(ROOT/'room/shared_raw5_first.npz') as f:
        x = f['xy'][:,:,0]
    lane = next(i for i in choices if arrival[i] and not ((x[:steps[i]+1,i]>=112)!=(x[0,i]>=112)).any())
    for a, label, color in [('raw1','K=1 timeout',orange),('raw5','K=5 arrival',blue)]:
        with np.load(ROOT/f'room/shared_{a}.npz') as h:
            end = int(h['steps'][h['block']==0][lane])
        with np.load(ROOT/f'room/shared_{a}_first.npz') as f:
            xy, goal, geom = f['xy'][:end+1,lane], f['targets'][lane], f['geometry'][lane]
        right.plot(*xy.T,lw=2,color=color,label=label)
        right.scatter(*xy[-1],s=40,c=color,edgecolor='white',zorder=4)
    size,border,center,axis,width,radius,n,door,half = geom
    assert n==axis==1
    for y0,y1 in [(border,door-half),(door+half,size-border)]:
        right.add_patch(plt.Rectangle((center-width/2,y0),width,y1-y0,color='#a4b2bb'))
    right.scatter(*xy[0],marker='o',s=36,color=ink,label='Start',zorder=5)
    right.scatter(*goal,marker='*',s=130,color=ink,label='Goal',zorder=5)
    right.set(xlim=(border,size-border),ylim=(size-border,border),aspect='equal',xticks=[],yticks=[])
    right.set_title(f'First command, lane {lane}',loc='left',weight='bold',color=ink)
    right.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.08),fontsize=9,frameon=False)
    fig.savefig(ROOT/'utility.png',dpi=160)
    fig.savefig(ROOT/'utility.pdf')


if __name__ == '__main__':
    main()
