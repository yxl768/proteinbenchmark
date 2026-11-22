"""Regenerate the contact and auxiliary research figures from measured results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from conformation_grounding.io import ROOT, load, read_jsonl


def contact_figure(data,out):
    original=load(ROOT/'review/cpu_paper_progress_20261031/summary.json')['transition_confusion_counts']
    matched=load(data/'gpu/summary.json')['statistics']['all']
    fig,(direct,tools)=plt.subplots(1,2,figsize=(10.0,3.7),layout='constrained',gridspec_kw={'width_ratios':[1,1.08]})
    colors=('#244665','#087b6b')
    for ax in (direct,tools):
        ax.set_xlim(-2,103)
        ax.set_xticks([0,25,50,75,100])
        ax.set_xlabel('Questions correct in both structures (%)')
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dee3e6',linewidth=.65)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=6)
    transition=('gained','lost','retained','absent')
    for y,t in enumerate(transition):
        n=original[t].get(t,0)
        total=sum(original[t].values())
        pct=100*n/total
        direct.barh(y,pct,height=.42,color=colors[0])
        direct.text(pct-2.5 if pct>75 else pct+2,y,f'{n}/{total}',va='center',ha='right' if pct>75 else 'left',
                    fontsize=9,color='white' if pct>75 else colors[0])
    direct.set_yticks(range(4),['Gained','Lost','Contact in both','Absent in both'])
    direct.set_ylim(3.65,-.65)
    direct.set_title('9B  |  Contact by transition\n223 pairs, 2,006 questions',loc='left',fontsize=12,weight='bold',pad=10)
    for y,m in enumerate(('hf','hf_fixed_tools','hf_agent')):
        for f,off,col,marker in [('correct',-.15,colors[0],'o'),('evidence_correct',.15,colors[1],'s')]:
            v=matched[m][f]
            p=v['mean']*100
            a,b=np.array(v['ci95'])*100
            tools.plot([a,b],[y+off,y+off],color=col,linewidth=1.8)
            tools.scatter(p,y+off,s=30,color=col,marker=marker,zorder=3)
            left=b>84
            tools.text(a-1.5 if left else b+1.5,y+off,f"{v['successes']}/64",va='center',ha='right' if left else 'left',
                       fontsize=9,color=col)
    tools.set_yticks(range(3),['Direct','Fixed tool','Agent'])
    tools.set_ylim(2.55,-.55)
    tools.set_title('27B  |  Matched tool comparison\n32 pairs, 64 questions',loc='left',fontsize=12,weight='bold',pad=10)
    tools.legend([Line2D([],[],color=c,marker=m,ls='') for c,m in zip(colors,('o','s'))],
                 ['Contact label','Label + distance evidence'],loc='upper center',bbox_to_anchor=(.45,-.25),
                 frameon=False,ncols=2,fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig(out/('contact_results.'+ext),dpi=190,bbox_inches='tight')
    plt.close(fig)


def figure(data,out):
    pockets = [r for r in read_jsonl(data/'pocket/pairs.jsonl') if r['status']=='measured']
    dimers = read_jsonl(data/'interface/pairs.jsonl')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig = plt.figure(figsize=(11.5,4.3),layout='constrained')
    ax,left,right = fig.subplots(1,3,gridspec_kw={'width_ratios':[1.28,1,1]})
    for i,r in enumerate(pockets):
        n = len(r['ligand']['atoms'])
        lo,hi = np.array(r['sensitivity_delta_range_counts'])*100/n
        d = (r['primary']['holo']['reachable']-r['primary']['apo']['reachable'])*100/n
        ax.plot([lo,hi],[i,i],color='#9aadc1',lw=3,solid_capstyle='round')
        ax.scatter(d,i,color='#203e58',s=37,zorder=4)
    ax.axvline(0,color='#777777',linestyle=':',lw=1)
    ax.set_yticks(range(len(pockets)),[r['ligand']['component'] for r in pockets])
    ax.invert_yaxis()
    ax.set_title('Ligand-site access',loc='left',weight='bold')
    ax.set_xlabel('Holo minus apo reachable endpoints\n(percentage points)')
    ax.set_ylabel('Source ligand')
    ax.legend([Line2D([],[],color='#9aadc1',lw=3),Line2D([],[],color='#203e58',marker='o',ls='')],
              ['Range over 12 settings','Primary setting'],loc='upper center',bbox_to_anchor=(.5,-.24),frameon=False,fontsize=9)
    colors={'retained':'#77808c','gained':'#047d68','lost':'#c45a2d'}
    for axis,r in zip((left,right),dimers):
        m=r['metrics']['CA']
        for kind,marker in [('retained','o'),('gained','^'),('lost','x')]:
            arr=np.array(m[kind+'_pairs'])
            if len(arr):
                axis.scatter(arr[:,0],arr[:,1],s=14,marker=marker,color=colors[kind],linewidths=.8)
        axis.plot([1,r['protein_length']],[1,r['protein_length']],lw=.65,color='#d3d7da')
        axis.set_aspect('equal')
        axis.set(xlim=(0,r['protein_length']+4),ylim=(0,r['protein_length']+4),xlabel='Sequence position i',ylabel='Sequence position j')
        axis.set_title(r['sources']['A']['pdb_id']+' to '+r['sources']['B']['pdb_id'],loc='left',weight='bold')
    right.legend([Line2D([],[],marker=m,ls='',color=colors[k]) for k,m in [('retained','o'),('gained','^'),('lost','x')]],
                 ['Retained','Gained','Lost'],loc='upper right',bbox_to_anchor=(1,-.19),frameon=False,ncols=3,fontsize=8)
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(out/('auxiliary_geometry.'+ext),dpi=190,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'review/contact_paper_20261109')
    p.add_argument('--output',type=Path,default=ROOT/'docs/contact_paper_20261109')
    args=p.parse_args()
    figure(args.data,args.output)
    contact_figure(args.data,args.output)
