"""Publication-style descriptive figure from actual E5 family results only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256


def main():
    path=ROOT/'review/remaining_tasks_20261113/native_family_table.json'
    data={(r['family'],r['variant']):r for r in load(path)['rows']}
    groups=['human_hemoglobin','bovine_insulin_processed_AB','E_coli_ATCase']
    names=['Human hemoglobin\n9 questions','Processed bovine insulin\n7 questions','E. coli ATCase\n10 questions']
    fig,ax=plt.subplots(figsize=(8,4.8));fig.subplots_adjust(left=.10,right=.98,top=.80,bottom=.28)
    x=np.arange(3);width=.30
    for offset,variant,label,color in [(-.5,'native','Native chain boundaries','#276FBF'),(.5,'chain_breaks_removed','Chain boundaries removed','#D78A28')]:
        rr=[data[g,variant] for g in groups];values=[r['correct']/r['total'] for r in rr]
        bars=ax.bar(x+offset*width,values,width,label=label,color=color)
        for bar,r in zip(bars,rr):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,f"{r['correct']}/{r['total']}",ha='center',fontsize=10)
    ax.set_xticks(x);ax.set_xticklabels(names,fontsize=10);ax.set_ylim(0,1.06);ax.set_yticks(np.arange(0,1.01,.2))
    ax.set_ylabel('Both states correct',fontsize=11)
    for name in ('top','right'):ax.spines[name].set_visible(False)
    ax.yaxis.grid(True,alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('E5: Native multichain representation and fixed readout',x=.10,ha='left',fontsize=14)
    fig.text(.10,.88,'Official frozen ProteinMPNN; unchanged development-only head; no LLM generation.',fontsize=9)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='center',bbox_to_anchor=(.55,.16),ncol=2,frameon=False,fontsize=10)
    fig.text(.10,.04,'Small external diagnostic: no family-level confidence intervals. SE(3) and chain-name controls\nmatched answer scores; ATCase had one representation-invariance tolerance failure.',fontsize=8.5)
    out=ROOT/'docs/remaining_experiments_20261113/figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(out/('native_multichain_families.'+ext),dpi=180)
    plt.close(fig)
    dump(out/'native_multichain_families.source.json',dict(data_sha256=sha256(path),script_sha256=sha256(__file__),
         source='Actual frozen-head outputs; counts printed, no synthetic model outputs and no inferred error bars.'))


if __name__=='__main__':main()
