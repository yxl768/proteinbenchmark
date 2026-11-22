"""Static scientific plots grounded in locked local results; not model-generated graphics."""
import argparse
import numpy as np
from .io import ROOT,read_jsonl,load,dump,sha256

def reconstruction():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=ROOT/'experiments/esm3_reconstruction_dev_v1'; directory=ROOT/'deliverables/representation_figures'
    path=directory/'esm3_reconstruction_development.png'
    if path.exists(): raise ValueError('Reconstruction figure already exists')
    for name,digest in load(source/'results.lock.json')['files'].items():
        if sha256(source/name)!=digest: raise ValueError('Reconstruction result changed')
    rows=read_jsonl(source/'scored.jsonl'); groups=sorted({r['pair_id'] for r in rows}); fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    for n,group in enumerate(groups):
        selected=[r for r in rows if r['pair_id']==group and not r['error']]
        x=[r['reference_distances'][s] for r in selected for s in ('A','B')]
        y=[r['reconstructed_distances'][s] for r in selected for s in ('A','B')]
        axes[0].scatter(x,y,s=22,alpha=.8,label=f'Dev pair {n+1}')
        dx=[r['reference_distances']['B']-r['reference_distances']['A'] for r in selected]
        dy=[r['reconstructed_distances']['B']-r['reconstructed_distances']['A'] for r in selected]
        axes[1].scatter(dx,dy,s=22,alpha=.8,label=f'Dev pair {n+1}')
    for ax in axes:
        ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)
        low=min(ax.get_xlim()[0],ax.get_ylim()[0]); high=max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([low,high],[low,high],color='#333333',lw=1,label='Exact agreement')
        ax.set_xlim(low,high); ax.set_ylim(low,high); ax.set_aspect('equal',adjustable='box')
    axes[0].axvline(8,color='#777777',ls=':',lw=1); axes[0].axhline(8,color='#777777',ls=':',lw=1)
    axes[0].set(xlabel='Original CA distance (Å)',ylabel='Reconstructed CA distance (Å)',title='Distances: 76 state measurements')
    axes[1].set(xlabel='Original B−A distance change (Å)',ylabel='Reconstructed B−A change (Å)',title='Changes: 38 paired questions')
    axes[1].legend(fontsize=7,loc='upper left')
    fig.suptitle('ESM3 structure codec only | 4 complete-backbone development pairs | not formal test',fontsize=10)
    fig.tight_layout(); directory.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=180); fig.savefig(path.with_suffix('.svg'))
    plt.close(fig)
    dump(path.with_suffix('.provenance.json'),{'source_result_lock_sha256':sha256(source/'results.lock.json'),
        'source_scored_sha256':sha256(source/'scored.jsonl'),'PNG_sha256':sha256(path),'SVG_sha256':sha256(path.with_suffix('.svg')),
        'no_coordinate_fit_before_distance_measurement':True,'scope':'small strictly complete development subset, frozen codec not language model'})
    print(path)

def probes():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=ROOT/'experiments/dplm2_matched_comparison_dev_v1.json'; data=load(source)
    directory=ROOT/'deliverables/representation_figures'; path=directory/'matched_representation_development.png'
    if path.exists(): raise ValueError('Probe figure already exists')
    keys=[('DPLM2/DPLM2_multimodal_h0_seed7','DPLM2 native multimodal'),
          ('DPLM2/DPLM2_sequence_h0_seed7','DPLM2 masked-structure S'),
          ('DPLM2/DPLM2_native_tokenizer_h0_seed7','DPLM2 tokenizer only'),
          ('ESM3_token_encoder/h0_seed7','ESM3 tokenizer only'),
          ('controls/geometry_positive_control_linear_seed7','Direct distance control')]
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,(metric,title) in zip(axes,[('pair_macro_family','Pair accuracy'),('changed_pair_macro_family','Changed-pair accuracy')]):
        values=[data['results'][key]['common_support'][metric]*100 for key,label in keys]
        bars=ax.barh(np.arange(len(keys)),values,color=['#3A6D9A','#999999','#59A78C','#DAA44B','#C0C0C0'])
        ax.set_yticks(np.arange(len(keys)),[label for key,label in keys]); ax.invert_yaxis()
        ax.set_xlim(0,112); ax.set_xlabel('Macro operational-family accuracy (%)'); ax.set_title(title)
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='x',alpha=.15)
        for bar,value in zip(bars,values): ax.text(value+1,bar.get_y()+bar.get_height()/2,f'{value:.1f}',va='center',fontsize=8)
    fig.suptitle(f"Matched development support: {data['common_development_questions']} questions | linear probes, 400 steps",fontsize=11)
    fig.text(.5,.01,'Different pipeline stages: descriptive diagnostics, NOT a full-model leaderboard. Direct distance is a near-oracle control.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.93]); directory.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=180); fig.savefig(path.with_suffix('.svg')); plt.close(fig)
    dump(path.with_suffix('.provenance.json'),{'source_comparison_sha256':sha256(source),'PNG_sha256':sha256(path),
        'scope':'common-support exploratory development component diagnostics, no formal test rankings'})
    print(path)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('section',choices=('reconstruction','probes')); args=parser.parse_args()
    reconstruction() if args.section=='reconstruction' else probes()

if __name__=='__main__': main()
