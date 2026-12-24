import csv, json, glob
from pathlib import Path
import h5py, hdf5plugin, numpy as np
root=Path(__file__).resolve().parent
r=root/'results_appendix'; source=list(csv.DictReader(open(r/'tasks.csv')))
checks=[]
with h5py.File(root/'stablewm/tworoom.h5','r') as h:
 for t in source:
  i=int(t['task_id']); row=int(t['dataset_row']); goal=row+100
  assert int(h['ep_idx'][row])==int(t['episode_idx'])==int(h['ep_idx'][goal])
  assert int(h['step_idx'][row])==int(t['start_step'])
  assert int(h['step_idx'][goal])==int(t['goal_step'])
  for p in ['random','lewm']:
   f=r/p/f'task_{i:02d}.json'
   if not f.exists(): continue
   x=json.loads(f.read_text()); traj=np.array(x['trajectory'])
   assert np.allclose(h['proprio'][row],x['start']) and np.allclose(h['proprio'][goal],x['goal'])
   assert np.allclose(traj[0],x['start']) and np.allclose(traj[-1],x['final'])
   assert 0<x['steps']<=150 and len(traj)==x['steps']+1
   assert bool(x['success'])==(x['final_distance']<16.)
   assert (r/p/f'task_{i:02d}_frames.npz').exists()
   checks.append((p,i))
print('Verified episode records:',len(checks),'random',sum(p=='random' for p,i in checks),'lewm',sum(p=='lewm' for p,i in checks))
