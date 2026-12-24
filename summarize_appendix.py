import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / 'results_appendix'
P = {p: {x['task_id']:x for f in (R/p).glob('task_*.json') for x in [json.loads(f.read_text())]} for p in ['random','lewm']}
matched = sorted(set(P['random']) & set(P['lewm']))
all_results = [x for p in P.values() for x in p.values()]
fields = ['policy','task_id','dataset_row','episode_idx','start_step','goal_step','policy_seed','success','steps','final_distance','elapsed_seconds','start','goal','final','environment_seed']
with (R/'episodes.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(sorted(all_results, key=lambda x: (x['task_id'],x['policy'])))
summary = {'planned_tasks':50,'matched_tasks':len(matched),'policies':{},'matched_comparison':{}}
for p, d in P.items():
    n=len(d); k=sum(x['success'] for x in d.values())
    summary['policies'][p]=dict(completed=n, successes=k, success_rate=100*k/n if n else None,
                                  elapsed_seconds=sum(x['elapsed_seconds'] for x in d.values()))
    k_matched=sum(d[i]['success'] for i in matched)
    summary['matched_comparison'][p]=dict(n=len(matched), successes=k_matched, success_rate=100*k_matched/len(matched) if matched else None)
(R/'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary,indent=2))
if matched:
    labels=['Random','LeWorldModel']; vals=[summary['matched_comparison'][p]['success_rate'] for p in ['random','lewm']]
    fig, ax=plt.subplots(figsize=(7,4.5)); bars=ax.bar(labels,vals,color=['#9CA9B9','#3269B8'],width=.55)
    ax.set_ylim(0,110); ax.set_ylabel('Success rate (%)'); ax.set_title(f'TwoRoom navigation: {len(matched)} matched tasks (Appendix configuration)')
    for p,bar,v in zip(['random','lewm'],bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,v+2,f'{v:.1f}% ({summary["matched_comparison"][p]["successes"]}/{len(matched)})',ha='center')
    ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(R/'success_comparison.png',dpi=180); plt.close(fig)
    examples=[]
    for predicate in [lambda i:P['lewm'][i]['success'] and not P['random'][i]['success'],lambda i:not P['lewm'][i]['success'],lambda i:P['lewm'][i]['success']]:
        candidate=next((i for i in matched if i not in examples and predicate(i)), None)
        if candidate is not None: examples.append(candidate)
    if not examples: examples=matched[:1]
    fig, axes=plt.subplots(len(examples),2,figsize=(9,4.1*len(examples)),squeeze=False)
    for row,i in enumerate(examples):
        for col,p in enumerate(['random','lewm']):
            x=P[p][i]; ax=axes[row,col]; path=np.array(x['trajectory']); frames=np.load(R/p/f'task_{i:02d}_frames.npz')
            ax.imshow(frames['frames'][0]); ax.plot(path[:,0],path[:,1],c='#00a9d5',lw=2.3)
            ax.scatter(*x['start'],marker='o',c='#1776be',edgecolor='white',s=70,label='Start'); ax.scatter(*x['goal'],marker='*',c='#ffbc42',edgecolor='black',s=170,label='Goal'); ax.scatter(*x['final'],marker='x',c='#da3838',s=80,label='End')
            ax.set_title(f'{p}: task {i}, '+('success' if x['success'] else 'failure')+f', {x["steps"]} steps'); ax.axis('off'); ax.legend(loc='lower right',fontsize=7)
    fig.tight_layout(); fig.savefig(R/'trajectory_examples.png',dpi=170); plt.close(fig)
