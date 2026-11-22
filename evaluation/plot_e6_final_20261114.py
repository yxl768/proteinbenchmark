"""Publication-export figure from complete four-arm, three-seed results only."""
import argparse,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(source,out):
    report=json.loads(source.read_text(encoding='utf8'));assert report['complete']
    arms=['single_state','paired','paired_plus_invariance','paired_plus_evidence']
    labels=['Single-state','Paired','Paired + invariance','Paired + evidence']
    metrics=[('change_correct','Correct change label'),('complete_answer_correct','Complete grounded answer')]
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    plotted=[]
    for ax,(metric,title) in zip(axes,metrics):
        rows=[next(r for r in report['tables'] if r['arm']==a and r['condition']=='paired' and r['metric']==metric) for a in arms]
        assert all(r['questions']==64 and r['groups']==32 for r in rows)
        base=rows[0]['base_group_macro'];assert all(r['base_group_macro']==base for r in rows)
        ax.axvline(base*100,color='#8b8b8b',linestyle='--',linewidth=1.3,label='Frozen base')
        for i,r in enumerate(rows):
            mean=r['three_seed_mean']*100;sd=r['between_seed_sample_sd']*100
            ax.errorbar([mean],[i],xerr=[sd],fmt='o',color='#176b87',capsize=3,markersize=6,zorder=3)
            ax.annotate('{:.1f} ± {:.1f}'.format(mean,sd),(mean,i),xytext=(8 if metric=='complete_answer_correct' else 0,-18),
                textcoords='offset points',ha='left' if metric=='complete_answer_correct' else 'center',fontsize=8,
                bbox=dict(facecolor='white',edgecolor='none',pad=.4))
        ax.set_title(title,fontsize=11);ax.set_xlim(-3,103);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Conservative-group macro (%)')
        ax.set_yticks(range(4));ax.set_yticklabels(labels,fontsize=10);ax.set_ylim(3.6,-.6);ax.grid(axis='x',alpha=.2)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        plotted.extend(rows)
    axes[0].legend(loc='lower right',frameon=False,fontsize=9)
    fig.suptitle('E6: all four arms, all three predeclared seeds',fontsize=13,y=1.02)
    fig.text(.5,-.03,'64 paired questions / 32 held-out groups. Points: seed mean; error bars: descriptive seed SD (n=3).',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.03,1,1));out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(str(out/('e6_four_arms_20261114.'+ext)),dpi=220,bbox_inches='tight')
    (out/'e6_four_arms_20261114.source.json').write_text(json.dumps(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),plotted_rows=plotted),indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();main(a.source,a.output)
