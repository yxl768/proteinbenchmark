"""Plot independently verified measurements; structure pairs are not independent families."""
import json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    source=ROOT/'review/remaining_tasks_20261114/strict_pockets/cases.jsonl'
    rows=[json.loads(x) for x in source.read_text(encoding='utf8').splitlines()]
    assert len(rows)==3
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.6),sharey=True)
    colors=['#176b87','#a05b0c','#a05b0c'];labels=[]
    values=[]
    for row in rows:
        m={s:next(x for x in row['independent_grid_comparisons'] if x['state']==s and x['alignment']=='local_anchor' and x['environment']=='chain') for s in ('R','T')}
        values.append([(row['independent_aperture_A']['R'],row['independent_aperture_A']['T']),
            (m['R']['connected_A3'],m['T']['connected_A3']),(len(m['R']['endpoints']),len(m['T']['endpoints']))])
        labels.append(row['pair_id'].replace('_',' / ')+'\n'+('PLA2 (PF00068)' if row['pfam_group']=='PF00068' else 'TAF1 (PF00439)'))
    titles=['Fixed aperture (Å)','Connected volume (Å³)','Accessible ligand locations']
    for j,ax in enumerate(axes):
        for i in range(3):
            r,t=values[i][j];ax.plot([t,r],[i,i],color=colors[i],linewidth=2.5,zorder=1)
            ax.scatter([r],[i],s=62,color=colors[i],marker='o',label='Reference state R' if i==0 else None,zorder=2)
            ax.scatter([t],[i],s=62,facecolors='white',edgecolors=colors[i],marker='s',label='Compared state T' if i==0 else None,zorder=2)
            fmt='{:.2f}' if j<2 else '{:.0f}'
            ax.annotate(fmt.format(t),(t,i),xytext=(0,-18),textcoords='offset points',ha='center',fontsize=8)
            ax.annotate(fmt.format(r),(r,i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
        ax.set_title(titles[j],fontsize=10,pad=14);ax.grid(axis='x',alpha=.18)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.set_ylim(-.55,2.6);ax.invert_yaxis();ax.margins(x=.25)
        ax.set_yticks(range(3));ax.set_yticklabels(labels,fontsize=9)
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,-.39),ncol=2,frameon=False,fontsize=9)
    fig.suptitle('Strict relative-opening diagnostic: 3 pairs, 2 families',fontsize=13,y=1.01)
    fig.text(.51,-.03,'Primary chain / local-anchor protocol. Both TAF1 pairs share 7K1P; no population confidence intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,1))
    out=ROOT/'docs/remaining_experiments_20261113/figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(str(out/('strict_pockets_20261114.'+ext)),dpi=220,bbox_inches='tight')
    (out/'strict_pockets_20261114.source.json').write_text(json.dumps(dict(source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),values=values,labels=labels),indent=2),encoding='utf8')
    print('FIGURE_WRITTEN',str(out/'strict_pockets_20261114.png'))
if __name__=='__main__':main()
