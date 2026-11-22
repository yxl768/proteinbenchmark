"""Make the supplementary figure from the scored JSON, without refitting."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"docs/local_completion_20261108"


def plot():
    s = json.loads((ROOT/"review/local_completion_20261108/summary.json").read_bytes())
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                         "axes.spines.right":False,"axes.spines.top":False,"axes.unicode_minus":False,
                         "svg.hashsalt":"proteinbenchmark20261108","font.size":10})
    f, (ax,bx)=plt.subplots(1,2,figsize=(10,3.6),layout="constrained",gridspec_kw={"width_ratios":[1,1.12]})
    def values(series):
        mid=np.array([r["macro"]*100 for r in series])
        return mid,np.array([mid-[100*r["ci95"][0] for r in series],[100*r["ci95"][1] for r in series]-mid])
    native=s["native_probe"]["fit_results"]["all"]
    methods=["endpoint","wrong_address","pooled","sequence"]
    positions=np.arange(4)
    m,e=values([native[method] for method in methods])
    ax.errorbar(m,positions,xerr=e,fmt="o",ms=6,color="#136b75",lw=1.6,capsize=3)
    ax.set(yticks=positions,yticklabels=["指定残基","错位残基","全链汇总","仅序列"],xlabel="两态均正确的题目（组宏平均，%）",
           xlim=(0,58),ylim=(3.55,-.6))
    for i,v in enumerate(m):
        ax.annotate(f"{v:.1f}",(v,i),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9)
    ax.set_title("A   Prot2Chat 冻结编码器与线性探针",loc="left",fontsize=12,pad=12)
    selected=s["boundary"]["reconstruction"]
    keys=["0-0.25","0.25-0.5","0.5-1","1-2"]
    m,e=values([selected[k] for k in keys])
    bx.errorbar(positions,m,yerr=e,fmt="o",ms=6,color="#924620",lw=1.6,capsize=3)
    bx.set(xticks=positions,xticklabels=["0–0.25","0.25–0.5","0.5–1","1–2"],ylim=(0,115),yticks=[0,25,50,75,100],
           xlim=(-.48,3.5),xlabel="较近一态距 8 Å 判定阈值的距离（Å）",ylabel="组宏平均（%）")
    for i,k in enumerate(keys):
        row=selected[k]
        bx.annotate(f'{row["sum"]}/{row["questions"]}',(i,100*row["ci95"][1]),xytext=(0,5),
                    textcoords="offset points",ha="center",fontsize=9)
    bx.set_title("B   ESM3 重建后保留两态标签的比例",loc="left",fontsize=12,pad=12)
    ax.grid(axis="x",alpha=.22)
    bx.grid(axis="y",alpha=.22)
    REPORT.mkdir(exist_ok=True,parents=True)
    f.savefig(REPORT/"contact_diagnostics.png",dpi=180,facecolor="white")
    f.savefig(REPORT/"contact_diagnostics.svg",metadata={"Date":None})
    plt.close(f)


if __name__=="__main__":
    plot()
