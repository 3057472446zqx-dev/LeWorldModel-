"""Generate presentation/report assets from completed TwoRoom probe results."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def setup_font():
    win=Path("C:/Windows/Fonts/msyh.ttc")
    if win.exists():
        font=font_manager.FontProperties(fname=str(win))
        font_manager.fontManager.addfont(font.get_file())
        plt.rcParams["font.family"]=font.get_name()
    else:
        plt.rcParams["font.family"]=["Noto Sans CJK SC","Microsoft YaHei","SimHei"]
    plt.rcParams.update({"axes.unicode_minus":False,"pdf.fonttype":42,"text.color":"#15334A",
                         "axes.labelcolor":"#15334A","figure.facecolor":"white",
                         "axes.edgecolor":"#B6C6D3","axes.titlesize":15,"axes.labelsize":12,
                         "xtick.labelsize":11,"ytick.labelsize":11})


def save(fig, out, name, vector=True):
    fig.savefig(out/(name+".png"),dpi=220,bbox_inches="tight",pad_inches=.15,facecolor="white")
    if vector:
        fig.savefig(out/(name+".pdf"),bbox_inches="tight",pad_inches=.15,facecolor="white")
    plt.close(fig)


def metrics_csv(metrics, output):
    fields=["result_source","protocol","method","n","mse_z","mse_z_std","pearson_mean","pearson_x","pearson_y",
            "r2_mean","mse_pixel","rmse_pixel","mean_euclidean_pixel","median_euclidean_pixel","p90_euclidean_pixel",
            "note"]
    with (output/"原论文与本组指标对照.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        w.writerow(dict(result_source="Maes et al. (2026) Table 3",protocol="paper",method="Linear",
                        mse_z=.008,mse_z_std=.018,pearson_mean=.996,note="原文 MSE 标度及 ± 统计定义未详述；该值仅作原始报告数值参考"))
        w.writerow(dict(result_source="Maes et al. (2026) Table 3",protocol="paper",method="MLP",
                        mse_z=0,mse_z_std=0,pearson_mean=1.0,note="原文四舍五入为 0.000±0.000 与 1.000"))
        for protocol,d in metrics.items():
            for name,value in d["models"].items():
                w.writerow(dict(result_source="本组实测",protocol=protocol,method=name,**value,
                                note="训练集坐标 z-score 后 MSE；± 为测试样本均方误差标准差"))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--figures",type=Path,required=True)
    args=p.parse_args()
    results=args.results; out=args.figures; out.mkdir(parents=True,exist_ok=True)
    metrics=json.loads((results/"probe_metrics.json").read_text())
    rows=read_csv(results/"test_predictions.csv")
    main_rows=[x for x in rows if x["protocol"]=="episode_split"]
    frame_rows=[x for x in rows if x["protocol"]=="frame_split"]
    assert len(main_rows)==1200 and len(frame_rows)==800
    for d, group in [(metrics["episode_split"],main_rows),(metrics["frame_split"],frame_rows)]:
        y=np.array([[float(x["true_x"]),float(x["true_y"])] for x in group])
        std=np.asarray(d["label_std_pixel"])
        for name in ["Mean","Linear","Ridge","MLP"]:
            pred=np.array([[float(x[name+"_x"]),float(x[name+"_y"])] for x in group])
            mse=np.mean(((y-pred)/std)**2)
            assert np.isclose(mse,d["models"][name]["mse_z"],rtol=1e-9,atol=1e-10)
    metrics_csv(metrics,results)
    setup_font()
    BLUE="#236DA8"; ORANGE="#BC682F"; TEAL="#178A84"; GRAY="#A4B2BF"; INK="#16364E"
    main_m=metrics["episode_split"]["models"]; aux_m=metrics["frame_split"]["models"]
    names=["原论文 Table 3","本组轨迹划分\n测试 1,200 帧","本组随机帧划分\n测试 800 帧"]
    x=np.arange(3); wd=.30
    fig,axes=plt.subplots(1,2,figsize=(12,5.3))
    values_r=[[.996,main_m["Linear"]["pearson_mean"],aux_m["Linear"]["pearson_mean"]],
              [1.0,main_m["MLP"]["pearson_mean"],aux_m["MLP"]["pearson_mean"]]]
    values_e=[[.008,main_m["Linear"]["mse_z"],aux_m["Linear"]["mse_z"]],
              [0.,main_m["MLP"]["mse_z"],aux_m["MLP"]["mse_z"]]]
    for j,(ax,values,title,ylabel) in enumerate([(axes[0],values_r,"位置预测相关性","Pearson r（x/y 均值）"),
                                                 (axes[1],values_e,"位置预测均方误差","MSE（数值参考）")]):
        if j==0:
            ymin=min(.98,min(min(v) for v in values)-.006)
            ax.set_ylim(ymin,1.002)
        else:
            ax.set_ylim(0,max(max(v) for v in values)*1.32+.0001)
        for k,(vals,color,label) in enumerate(zip(values,[BLUE,ORANGE],["Linear","MLP"])):
            # Dot chart on the zoomed r axis, bars on the nontruncated MSE axis.
            xx=x+(-.16 if k==0 else .16)
            if j==0:
                ax.scatter(xx,vals,s=80,marker="o" if k==0 else "D",color=color,label=label,zorder=5)
            else:
                ax.bar(xx,vals,wd,color=color,label=label)
            yr=ax.get_ylim()[1]-ax.get_ylim()[0]
            for i,(u,v) in enumerate(zip(xx,vals)):
                digits=3 if i==0 else (4 if j==0 else 5)
                label_text=f"{v:.{digits}f}"
                if i==0 and k==1 and j==1: label_text+="*"
                ax.text(u,v+yr*.022,label_text,ha="center",va="bottom",fontsize=10,color=INK,weight="bold")
        ax.set_xticks(x,names);ax.set_ylabel(ylabel);ax.set_title(title,loc="left",weight="bold")
        ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True);ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,loc="lower right" if j==0 else "upper right",ncols=2,fontsize=10)
    fig.text(.075,.05,"论文 Table 3 的 MSE 归一化与 ± 统计口径未详述。复现 MSE 采用训练集坐标 z-score。* 原文 MLP 为三位小数舍入值。",fontsize=9,color="#53697A")
    fig.text(.075,.016,"来源：Maes 等（2026），arXiv:2603.19312v2，Table 3；本组正式测试记录。左图为局部刻度。",fontsize=9,color="#53697A")
    fig.subplots_adjust(left=.09,right=.98,bottom=.24,top=.86,wspace=.32)
    save(fig,out,"图1_原论文与两种协议指标对照")

    # Scatter on truly held-out trajectories.
    fig,axes=plt.subplots(2,2,figsize=(9.8,8.3))
    for i,name in enumerate(["Linear","MLP"]):
        for j,coord in enumerate(["x","y"]):
            ax=axes[i,j]; true=np.array([float(r["true_"+coord]) for r in main_rows])
            pred=np.array([float(r[name+"_"+coord]) for r in main_rows])
            ax.scatter(true,pred,s=8,alpha=.35,color=BLUE if i==0 else ORANGE,edgecolors="none")
            ax.plot([0,224],[0,224],ls="--",color="#62778A",lw=1.2)
            rr=main_m[name]["pearson_"+coord]
            rmse=float(np.sqrt(np.mean((true-pred)**2)))
            ax.set_title(f"{name} · {coord.upper()} 坐标   r={rr:.4f}   RMSE={rmse:.2f}px",fontweight="bold",fontsize=12)
            ax.set_xlim(0,224);ax.set_ylim(0,224);ax.set_aspect("equal")
            ax.set_xlabel("真实坐标（像素）");ax.set_ylabel("预测坐标（像素）")
            ax.grid(alpha=.15);ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("按轨迹划分测试集：真实位置与潜在表示预测位置",fontsize=17,fontweight="bold",y=.99)
    fig.text(.5,.012,"全部 1,200 张测试帧，每个点为一张真实观测。虚线表示预测值等于真实值。",ha="center",fontsize=9,color="#53697A")
    fig.subplots_adjust(hspace=.36,wspace=.33,bottom=.09,top=.91)
    save(fig,out,"图2_真实与预测坐标散点图")

    # Readout examples selected deterministically by MLP error order.
    err=np.array([math.hypot(float(r["MLP_x"])-float(r["true_x"]),float(r["MLP_y"])-float(r["true_y"])) for r in main_rows])
    order=np.argsort(err,kind="stable")
    chosen=[int(order[0]),int(order[len(order)//2]),int(order[-1])]
    example_rows=[main_rows[i] for i in chosen]
    with zipfile.ZipFile(args.sample) as z:
        ims=[np.asarray(Image.open(io.BytesIO(z.read(f"frames/{r['dataset_row']}.png"))).convert("RGB")) for r in example_rows]
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.65))
    for ax,row,im,name in zip(axes,example_rows,ims,["低误差","中位误差","最大误差"]):
        ax.imshow(im)
        tx,ty=float(row["true_x"]),float(row["true_y"])
        lx,ly=float(row["Linear_x"]),float(row["Linear_y"])
        mx,my=float(row["MLP_x"]),float(row["MLP_y"])
        ax.scatter(tx,ty,facecolors="none",edgecolors="#173B85",linewidth=2.2,s=175,marker="o",zorder=6)
        ax.scatter(lx,ly,c=TEAL,marker="+",linewidth=2,s=115,zorder=7)
        ax.scatter(mx,my,c=ORANGE,edgecolors="white",linewidth=.8,marker="x",s=100,zorder=8)
        ax.set_title(f"{name}样本\nMLP 误差 {math.hypot(mx-tx,my-ty):.2f} px，Linear {math.hypot(lx-tx,ly-ty):.2f} px",fontsize=11,weight="bold")
        ax.axis("off");ax.set_xlim(-.5,223.5);ax.set_ylim(223.5,-.5)
    handles=[Line2D([0],[0],marker="o",markerfacecolor="none",markeredgecolor="#173B85",linestyle="none",markersize=9,label="真实位置"),
             Line2D([0],[0],marker="+",color=TEAL,linestyle="none",markersize=10,label="Linear 预测"),
             Line2D([0],[0],marker="x",color=ORANGE,linestyle="none",markersize=9,label="MLP 预测")]
    fig.legend(handles=handles,ncol=3,loc="lower center",frameon=False,bbox_to_anchor=(.5,.04))
    fig.suptitle("真实环境图像中的位置读出示例",fontsize=17,fontweight="bold",y=.98)
    fig.text(.5,.013,"主实验按 MLP 欧氏误差排序选取最小值、中位值、最大值样本。",ha="center",fontsize=9,color="#53697A")
    fig.subplots_adjust(top=.83,bottom=.18,wspace=.1)
    save(fig,out,"图3_真实环境中的位置预测示例",vector=False)
    (results/"plot_example_rows.json").write_text(json.dumps([r["dataset_row"] for r in example_rows]),encoding="utf-8")

    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for ax,protocol,title,color in zip(axes,["episode_split","frame_split"],["按轨迹划分（主实验）","随机帧划分（补充核查）"],[BLUE,ORANGE]):
        history=read_csv(results/protocol/"mlp_learning_curve.csv")
        xx=[int(x["epoch"]) for x in history]
        train=[float(x["train_mse_z"]) for x in history]
        val=[float(x["val_mse_z"]) for x in history]
        best=metrics[protocol]["mlp_training"]["best_epoch"]
        ax.plot(xx,train,color=color,lw=1.9,label="训练 MSE")
        ax.plot(xx,val,color="#53697A",lw=1.7,label="验证 MSE")
        ax.axvline(best,ls="--",color="#9AA8B4",lw=1.2,label=f"最优 epoch {best}")
        ax.set_yscale("log");ax.set_xlabel("训练轮次");ax.set_ylabel("标准化坐标 MSE（对数刻度）")
        ax.set_title(title,loc="left",fontweight="bold")
        ax.grid(alpha=.15);ax.spines[["top","right"]].set_visible(False);ax.legend(frameon=False,fontsize=10)
    fig.subplots_adjust(left=.10,right=.98,bottom=.17,top=.85,wspace=.33)
    fig.text(.10,.02,"冻结 LeWM 权重，仅训练 MLP 探针。验证集损失用于选择模型，测试集仅用于最终评估。",fontsize=9,color="#53697A")
    save(fig,out,"图4_MLP训练与验证曲线")

    # Actual main-test errors, as an empirical CDF in pixel units.
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for ax,group,protocol,title in [(axes[0],main_rows,"episode_split","按轨迹划分"),(axes[1],frame_rows,"frame_split","随机帧划分")]:
        for name,color in [("Linear",BLUE),("MLP",ORANGE),("Mean",GRAY)]:
            errors=sorted(math.hypot(float(r[name+"_x"])-float(r["true_x"]),float(r[name+"_y"])-float(r["true_y"])) for r in group)
            ax.plot(errors,np.arange(1,len(errors)+1)/len(errors)*100,lw=2,color=color,label=name)
        ax.set_xlabel("位置预测欧氏误差（像素）");ax.set_ylabel("累计测试帧比例")
        ax.set_title(title,loc="left",fontweight="bold");ax.set_yticks([0,20,40,60,80,100],[f"{x}%" for x in [0,20,40,60,80,100]])
        ax.grid(alpha=.18);ax.legend(frameon=False);ax.spines[["top","right"]].set_visible(False)
    fig.subplots_adjust(left=.1,right=.98,bottom=.16,top=.83,wspace=.32)
    fig.text(.1,.016,"Mean 为使用训练集平均坐标的常数基线。曲线越靠左，位置预测误差越小。",fontsize=9,color="#53697A")
    save(fig,out,"图5_位置预测误差累计分布")

    # Method flowchart using an actual test image.
    fig=plt.figure(figsize=(12,5.8))
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,12);ax.set_ylim(0,5.8);ax.axis("off")
    ax.text(.35,5.3,"从潜在表示恢复二维智能体位置",fontsize=18,fontweight="bold",color=INK)
    imageax=fig.add_axes([.035,.32,.19,.40]);imageax.imshow(ims[1]);imageax.axis("off")
    ax.text(1.55,4.28,"真实观测图像",ha="center",fontsize=12,fontweight="bold")
    ax.text(1.55,1.55,"224×224 RGB",ha="center",fontsize=11,color="#53697A")
    def box(x,y,w,h,title,sub,edge,face):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.05,rounding_size=.1",facecolor=face,edgecolor=edge,linewidth=1.5))
        ax.text(x+w/2,y+h*.65,title,ha="center",va="center",fontsize=12,fontweight="bold")
        ax.text(x+w/2,y+h*.26,sub,ha="center",va="center",fontsize=10,color="#37556D")
    def arrow(a,b,c,d):
        ax.add_patch(FancyArrowPatch((a,b),(c,d),arrowstyle="-|>",mutation_scale=15,color="#46667C",lw=1.6))
    box(3.0,2.45,2.2,1.3,"冻结编码器+投影头","官方预训练权重",BLUE,"#EDF4F9")
    box(5.75,2.45,1.65,1.3,"192 维潜在表示","CLS 特征投影",TEAL,"#EDF6F4")
    box(8.0,3.52,1.8,1.15,"线性探针","Linear / Ridge",BLUE,"#EDF4F9")
    box(8.0,1.72,1.8,1.15,"非线性探针","MLP 256 → 128",ORANGE,"#FFF4E9")
    box(10.2,2.45,1.45,1.3,"预测位置","(x, y) 坐标",TEAL,"#EDF6F4")
    arrow(2.72,3.1,2.96,3.1);arrow(5.25,3.1,5.7,3.1)
    arrow(7.45,3.3,7.96,4.0);arrow(7.45,2.9,7.96,2.3)
    arrow(9.84,4.0,10.15,3.35);arrow(9.84,2.3,10.15,2.82)
    ax.text(9.0,1.19,"用训练集位置标签拟合探针",ha="center",fontsize=11,color="#53697A")
    ax.text(6.1,.48,"在独立测试分割中比较预测值与真实坐标，报告 MSE、Pearson r 与像素误差。",ha="center",fontsize=11,color="#53697A")
    ax.text(.35,.10,"方法来源：Maes 等（2026），§5.1 与附录 F.2。图像来自本组官方数据样本。",fontsize=9,color="#53697A")
    save(fig,out,"图0_冻结世界模型与位置探针流程")
    print("Figures saved, samples",chosen,flush=True)


if __name__=="__main__":
    main()
