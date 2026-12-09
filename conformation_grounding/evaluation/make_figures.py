"""Render manuscript figures from the replay tables and frozen confidence intervals."""
from pathlib import Path
import argparse
import csv
import shutil
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_paths=[Path('C:/Windows/Fonts/msyh.ttc'),Path('C:/Windows/Fonts/simhei.ttf')]
for font_path in font_paths:
    if font_path.exists():font_manager.fontManager.addfont(str(font_path))
available={font.name for font in font_manager.fontManager.ttflist}
chinese_font=next((name for name in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans CN') if name in available),None)
if chinese_font is None:
    raise RuntimeError('Please install a Chinese font: Microsoft YaHei, SimHei or Noto Sans CJK SC.')


BASE=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',default='reproduced_figures')
args=parser.parse_args()
OUT=Path(args.output).resolve()
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':[chinese_font,'DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none',
                     'savefig.bbox':'tight'})
COLORS=['#334e68','#0d8b8d','#e7a23b']


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def finish(fig,name):
    for ext in ('png','svg'):
        fig.savefig(OUT/(name+'.'+ext),dpi=220,facecolor='white')
        shutil.copyfile(OUT/(name+'.'+ext),OUT/(name+'_zh.'+ext))
    plt.close(fig)


def contact():
    folder=BASE/'results/evidence/scale_extension_20261129/strong'
    models=['qwen35_9b_archived','qwen35_27b_bf16_full','gpt_oss_20b_sycl_full']
    summaries=[load(folder/(name+'.summary.json')) for name in models]
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.3),gridspec_kw={'width_ratios':[1.12,1]})
    x=np.arange(3);width=.23
    for k,(category,label,color) in enumerate(zip(('all','changed','evidence'),('配对联合正确率','真值变化子集正确率','有证据配对正确率'),COLORS)):
        values=np.array([s[category]['group_macro']*100 for s in summaries]);ci=np.array([s[category]['CI95'] for s in summaries])*100
        axes[0].bar(x+(k-1)*width,values,width,color=color,label=label,yerr=np.vstack([values-ci[:,0],ci[:,1]-values]),capsize=3)
    axes[0].set_xticks(x,['Qwen 9B\nBF16','Qwen 27B\nBF16','GPT-OSS 20B\nMXFP4'])
    axes[0].set_ylabel('按组平均的正确率（%）');axes[0].set_ylim(0,85)
    axes[0].set_title('A   残基接触',loc='left',pad=13)
    axes[0].legend(frameon=False,loc='upper left',fontsize=8)
    axes[0].grid(axis='y',alpha=.18);axes[0].set_axisbelow(True)
    fail=load(folder/'raw_replay_and_cost.json')['models']
    categories=[('blank_final_text','空白回答','#cbd2d9'),('nonblank_technical_scoring_failure','格式错误','#829ab1'),
                ('valid_wrong_label','标签错误或错误拒答','#de6b48'),('correct_label_incorrect_or_missing_evidence','证据错误','#e7a23b'),
                ('correct_label_and_evidence','答案与必需证据均正确','#0d8b8d')]
    left=np.zeros(3)
    for key,label,color in categories:
        values=np.array([fail[n]['mutually_exclusive_state_outcomes'].get(key,0)+(fail[n]['mutually_exclusive_state_outcomes'].get('valid_abstention',0) if key=='valid_wrong_label' else 0) for n in models])/4012*100
        axes[1].barh(x,values,left=left,color=color,label=label,height=.58)
        left+=values
    axes[1].set_yticks(x,['Qwen 9B','Qwen 27B','GPT-OSS 20B']);axes[1].invert_yaxis();axes[1].set_xlim(0,100)
    axes[1].set_xlabel('4,012条单态回答中的比例（%）');axes[1].set_title('B   回答类型',loc='left',pad=13)
    axes[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,fontsize=8)
    fig.subplots_adjust(wspace=.32,bottom=.27,top=.88)
    finish(fig,'contact_results')


def distance_training():
    results=load(BASE/'results/results.json')
    models=['Qwen3.5-9B GPU BF16','Fold2Reason GPU BF16','Llama3-8B GPU FP16','Qwen3.5-27B CPU FP32']
    conditions=['paired','facts','fixed_tools','agent']
    values=np.empty((4,4));counts=np.empty((4,4),dtype=int)
    for i,model in enumerate(models):
        for j,condition in enumerate(conditions):
            row=next(r for r in results if r['dataset']=='distance' and r['model']==model and r['condition']==condition and r['subset']=='primary_quality' and r['metric']=='complete_correct')
            counts[i,j]=row['correct'];values[i,j]=row['correct']/row['n']
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.0),gridspec_kw={'width_ratios':[1.1,1]})
    axes[0].imshow(values,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
    for i in range(4):
        for j in range(4):axes[0].text(j,i,f'{counts[i,j]}/59',ha='center',va='center',color='white' if values[i,j]>.6 else '#102a43',fontsize=11)
    axes[0].set_xticks(range(4),['显式坐标','派生几何\n特征','固定工具\n流程','自适应调用']);axes[0].set_yticks(range(4),['Qwen 9B BF16','Fold2Reason BF16','Llama3 FP16','Qwen 27B FP32'])
    axes[0].tick_params(axis='x',labelsize=9)
    axes[0].set_title('A   距离变化：答案与必需证据均正确',loc='left',pad=13)
    data=load(BASE/'results/training_results.json');arms=['single_state','paired','paired_plus_invariance','paired_plus_evidence']
    rows=[next(r for r in data if r['arm']==a and r['metric']=='labels_correct') for a in arms]
    y=np.arange(4);v=np.array([r['macro']*100 for r in rows]);ci=np.array([r['ci95'] for r in rows])*100
    axes[1].errorbar(v,y,xerr=np.vstack([v-ci[:,0],ci[:,1]-v]),fmt='o',color='#0d8b8d',capsize=4,markersize=7)
    axes[1].set_yticks(y,['单态监督','配对监督','配对＋不变性','配对＋证据']);axes[1].invert_yaxis()
    axes[1].axvline(v[0],linestyle='--',color='#829ab1',linewidth=1)
    axes[1].set_xlim(0,48);axes[1].set_xlabel('配对联合正确率（%）');axes[1].set_title('B   训练计算量匹配',loc='left',pad=13)
    axes[1].grid(axis='x',alpha=.18)
    fig.subplots_adjust(wspace=.65,bottom=.20,top=.87,left=.17)
    finish(fig,'distance_and_training')


def risk_coverage():
    data=load(BASE/'results/extended_metrics.json')['contact']
    models=['Qwen3.5-9B BF16','Qwen3.5-27B BF16','GPT-OSS-20B MXFP4']
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for model,color in zip(models,COLORS):
        curve=data[model]['calibration']['risk_coverage']
        ax.plot([r['coverage']*100 for r in curve],[r['risk']*100 for r in curve],
            marker='o',markersize=5,linewidth=1.6,color=color,label=model)
    ax.set(xlim=(0,102),ylim=(0,55),xlabel='覆盖率：保留回答数 / 4,012（%）',
           ylabel='风险：保留回答中的错误比例（%）')
    ax.set_title('接触分类的置信度与风险覆盖率',loc='left',pad=13)
    ax.grid(alpha=.18);ax.legend(frameon=False,loc='upper left',fontsize=9)
    fig.tight_layout()
    finish(fig,'contact_risk_coverage')


if __name__=='__main__':
    contact();distance_training();risk_coverage()
    (OUT/'sources.json').write_text(json.dumps({'contact_results':['results/evidence/scale_extension_20261129/strong/*.summary.json','results/evidence/scale_extension_20261129/strong/raw_replay_and_cost.json'],
        'distance_and_training':['results/results.json','results/training_results.json'],
        'contact_risk_coverage':['results/extended_metrics.json']},indent=2)+'\n',encoding='utf-8')
    print('Created three figures in PNG and SVG')
