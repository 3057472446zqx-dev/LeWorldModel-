"""Plot only measured corrected/previous results; retain paper values as cited references."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter
import numpy as np

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42,'savefig.facecolor':'white'})
BLUE='#235B88'; ORANGE='#BD682B'; TEAL='#1A8276'; GRAY='#8B97A1'; INK='#20364C'


def save(fig,out,stem):
    fig.savefig(out/(stem+'.png'),dpi=230,bbox_inches='tight',pad_inches=.16)
    fig.savefig(out/(stem+'.pdf'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--figures',type=Path,required=True)
    args=p.parse_args(); root=args.results; out=args.figures; out.mkdir(parents=True,exist_ok=True)
    r=json.loads((root/'corrected_metrics.json').read_text(encoding='utf-8')); old=json.loads((root/'prior_metrics.json').read_text(encoding='utf-8')); audit=json.loads((root/'split_audit.json').read_text(encoding='utf-8'))
    m=r['scores']; prev={'Linear':old['linear']['linear_probe'],'MLP':old['mlp']['mlp_probe']}; n=r['test_count']; a=audit['corrected']
    with (root/'test_predictions.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    y=np.array([[float(row['true_x']),float(row['true_y'])] for row in rows]); predictions={name:np.array([[float(row[name+'_x']),float(row[name+'_y'])] for row in rows]) for name in m}
    assert len(y)==n
    for name,pred in predictions.items():
        assert np.isclose(np.mean((y-pred)**2),m[name]['mse_pixel'],rtol=1e-7)

    fig,ax=plt.subplots(figsize=(12,4.65));ax.set_xlim(0,12);ax.set_ylim(0,4.65);ax.axis('off')
    ax.text(.15,4.36,'实验二：冻结 LeWM 表示，预测智能体位置',fontsize=18,fontweight='bold',color=INK)
    def box(x,y,w,h,title,body,color,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.09',edgecolor=color,facecolor=fc,linewidth=1.3))
        ax.text(x+w/2,y+h*.68,title,ha='center',va='center',fontsize=12,fontweight='bold',color=INK)
        ax.text(x+w/2,y+h*.28,body,ha='center',va='center',fontsize=10,color=INK)
    def arrow(x1,y1,x2,y2):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=15,lw=1.4,color=INK))
    box(.15,2.25,2.55,1.15,'组员原始运行记录','19,614 帧 / 100 个 episode',BLUE,'#EDF4FA')
    box(3.05,2.25,2.35,1.15,'冻结 ViT-Tiny','缓存 192 维 CLS',BLUE,'#EDF4FA')
    box(5.75,2.25,2.45,1.15,'官方投影头','192 → 2048 → 192',TEAL,'#EAF5F1')
    box(8.55,2.97,3.25,.9,'线性读出','OLS / Ridge',BLUE,'#EDF4FA')
    box(8.55,1.80,3.25,.9,'非线性读出','MLP 192→256→256→2',ORANGE,'#FCF0E5')
    arrow(2.73,2.82,3.0,2.82);arrow(5.43,2.82,5.70,2.82);arrow(8.23,2.98,8.52,3.36);arrow(8.23,2.69,8.52,2.23)
    ax.text(.18,1.64,'按原始 episode 划分，去除跨集合完全相同的特征',fontsize=12,fontweight='bold',color=INK)
    for i,(label,key,color) in enumerate([('拟合','fit',BLUE),('验证','val',TEAL),('测试','test',ORANGE)]):
        x=.18+i*3.97
        ax.text(x,1.13,f'{label}  {a["episode_counts"][key]} 个 episode',color=color,fontsize=12,fontweight='bold')
        ax.text(x,.69,f'{a["frame_counts"][key]:,} 帧',fontsize=18,fontweight='bold',color=INK)
    ax.text(.18,.20,'验证与测试集分别排除 266、120 个跨集合完全重复特征。测试集不参与训练。',fontsize=10,color='#526779')
    save(fig,out,'图0_实验流程与数据划分')

    # The previous run used Ridge; ordinary least squares is included in the revised run.
    fig,axes=plt.subplots(1,2,figsize=(12,4.9),gridspec_kw={'width_ratios':[1.4,1]})
    ax=axes[0]
    labels=['论文 Linear','原版 Ridge','修正版 OLS','修正版 Ridge','论文 MLP','原版 MLP','修正版 MLP']
    vals=[.996,prev['Linear']['pearson_r_all'],m['Linear']['pearson_r_flat'],m['Ridge']['pearson_r_flat'],1.,prev['MLP']['pearson_r_all'],m['MLP']['pearson_r_flat']]
    cs=[GRAY,BLUE,TEAL,TEAL,GRAY,BLUE,ORANGE]; yy=np.arange(len(vals))[::-1]
    low=min(vals); xmin=min(.99, np.floor((low-.002)*1000)/1000); xmax=1.0005
    ax.scatter(vals,yy,c=cs,s=68,zorder=3);ax.hlines(yy,xmin,vals,color=cs,alpha=.24,lw=2)
    for value,yy0 in zip(vals,yy):
        ax.annotate(f'{value:.5f}',(value,yy0),xytext=(-6,8),textcoords='offset points',ha='right',fontsize=10,color=INK)
    ax.set_xlim(xmin,xmax);ax.set_yticks(yy,labels);ax.set_ylim(-.6,6.7);ax.set_xlabel('Pearson r（局部刻度）');ax.set_title('相关系数与论文对照',loc='left',fontweight='bold',pad=12);ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax=axes[1]; models=['Ridge','MLP']; before=[np.sqrt(prev['Linear']['mse_pixel']),np.sqrt(prev['MLP']['mse_pixel'])]; after=[m['Ridge']['rmse_pixel'],m['MLP']['rmse_pixel']]
    xx=np.arange(2); width=.34
    for delta,vs,color,label in [(-width/2,before,BLUE,'原版'),(width/2,after,TEAL,'修正版')]:
        bars=ax.bar(xx+delta,vs,width,color=color,label=label)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=10)
    ax.set_xticks(xx,models);ax.set_ylabel('每坐标 RMSE（像素）');ax.set_ylim(0,max(before+after)*1.28);ax.set_title('像素误差（原版与修正版）',loc='left',fontweight='bold',pad=12);ax.legend(frameon=False);ax.grid(axis='y',alpha=.16);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('位置探针复现结果',fontsize=18,fontweight='bold',x=.08,ha='left',y=1.00)
    fig.text(.08,.003,'论文 Table 3 报告 r 为 0.996 / 1.000；未公布像素 RMSE。原版/修正版测试样本不同。',fontsize=9,color='#526779')
    fig.subplots_adjust(left=.15,right=.98,bottom=.16,top=.83,wspace=.44);save(fig,out,'图1_原论文和修正前后指标对照')

    fig,axes=plt.subplots(2,2,figsize=(9.1,8.0))
    for i,(name,col) in enumerate([('Linear',BLUE),('MLP',ORANGE)]):
        for j,axisname in enumerate(['x','y']):
            ax=axes[i,j]; p=predictions[name]; rr=m[name]['pearson_r_x' if j==0 else 'pearson_r_y']
            ax.scatter(y[:,j],p[:,j],s=6,alpha=.26,color=col,edgecolors='none',rasterized=True);ax.plot([0,224],[0,224],color=GRAY,ls='--',lw=1)
            ax.set(xlim=(0,224),ylim=(0,224),xlabel=f'真实 {axisname}（像素）',ylabel=f'预测 {axisname}（像素）');ax.set_aspect('equal')
            ax.set_title(f'{"OLS Linear" if name=="Linear" else name}  {axisname} 轴  r={rr:.4f}',fontweight='bold',loc='left');ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('修正版测试集：真实位置与预测位置',fontsize=17,fontweight='bold',y=.98)
    fig.text(.5,.015,f'全部 {n:,} 张独立 episode 测试帧。虚线为理想预测。',ha='center',fontsize=10,color='#526779');fig.subplots_adjust(bottom=.09,top=.89,hspace=.36,wspace=.32)
    save(fig,out,'图2_修正版真实预测散点图')

    curve=json.loads((root/'mlp_train_log.json').read_text());fig,ax=plt.subplots(figsize=(9.5,4.6));epochs=[x['epoch'] for x in curve]
    ax.plot(epochs,[x['train_mse_std'] for x in curve],color=BLUE,label='拟合集 MSE');ax.plot(epochs,[x['val_mse_std'] for x in curve],color=ORANGE,label='独立验证 episode MSE');ax.axvline(r['mlp']['best_epoch'],ls='--',color=GRAY,label=f'最低验证损失轮次 {r["mlp"]["best_epoch"]}')
    ax.set_yscale('log');ax.set_xlabel('训练轮次');ax.set_ylabel('标准化坐标 MSE（对数刻度）');ax.set_title('MLP 训练与验证损失',loc='left',fontweight='bold',fontsize=16,pad=15);ax.legend(frameon=False);ax.grid(alpha=.17);ax.spines[['top','right']].set_visible(False);fig.tight_layout();save(fig,out,'图3_MLP训练和验证曲线')

    fig,ax=plt.subplots(figsize=(9.5,4.6))
    for name,col in [('Mean',GRAY),('Linear',BLUE),('Ridge',TEAL),('MLP',ORANGE)]:
        errs=np.sort(np.linalg.norm(predictions[name]-y,axis=1));ax.plot(errs,100*np.arange(1,len(errs)+1)/len(errs),label=name,color=col,lw=1.8)
    ax.set_xlabel('二维欧氏距离误差（像素）');ax.set_ylabel('累计测试样本比例');ax.set_yticks([0,20,40,60,80,100],labels=['0%','20%','40%','60%','80%','100%']);ax.set_title('位置误差累计分布',fontsize=16,fontweight='bold',loc='left',pad=14);ax.grid(alpha=.17);ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);fig.tight_layout();save(fig,out,'图4_位置误差累计分布')

    with (root/'论文与修正前后指标.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['来源','Probe','Pearson r (flattened or paper)','标准化MSE','像素MSE','像素RMSE','说明'])
        for name in ['Linear','MLP']:
            p=r['paper'][name];w.writerow(['论文 Table 3',name,p['pearson_r'],p['mse'],'','','论文 MSE 口径未公开'])
        for name in ['Linear','MLP']:
            o=prev[name];w.writerow(['原版','Ridge' if name=='Linear' else name,o['pearson_r_all'],o['mse_standardized'],o['mse_pixel'],np.sqrt(o['mse_pixel']),'原版按运行轨迹拆分，存在 episode 重叠'])
        for name,mm in m.items():w.writerow(['修正版',name,mm['pearson_r_flat'],mm['mse_standardized'],mm['mse_pixel'],mm['rmse_pixel'],'标准化 MSE 使用开发集标签尺度'])
    print('Plots, comparison CSV and metric verification complete.')


if __name__=='__main__':main()
