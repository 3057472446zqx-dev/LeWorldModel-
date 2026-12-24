import argparse, csv, hashlib, json, time, os
from pathlib import Path
import numpy as np
import torch
from hydra.utils import instantiate
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as transforms
import stable_pretraining as spt
import stable_worldmodel as swm

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results_appendix'
WEIGHTS = ROOT / 'downloads' / 'hf_tworoom'
SEED, COUNT, OFFSET, BUDGET = 42, 50, 100, 150
CALLS = [{'method': '_set_state', 'args': {'state': {'value': 'proprio'}}},
         {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_proprio'}}}]

class RecordingWorld(swm.World):
    def _run(self, *args, on_step=None, **kwargs):
        self.trace = [np.asarray(self.infos['proprio']).reshape(-1, 2)[-1].copy()]
        self.goal = np.asarray(self.infos['goal_proprio']).reshape(-1, 2)[-1].copy()
        self.frames = [np.asarray(self.infos['pixels']).reshape(-1, 224, 224, 3)[-1].copy()]
        self.goal_frame = np.asarray(self.infos['goal']).reshape(-1, 224, 224, 3)[-1].copy()
        def record(world):
            if on_step is not None:
                on_step(world)
            self.trace.append(np.asarray(world.infos['proprio']).reshape(-1, 2)[-1].copy())
            self.frames.append(np.asarray(world.infos['pixels']).reshape(-1, 224, 224, 3)[-1].copy())
        return super()._run(*args, on_step=record, **kwargs)

def load_model():
    cfg = json.loads((WEIGHTS / 'config.json').read_text())
    model = instantiate(cfg)
    sd = torch.load(WEIGHTS / 'weights.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval().requires_grad_(False)
    print('Official checkpoint loaded, parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    return model

def prepare_dataset():
    files = list((ROOT / 'stablewm').rglob('*.h5'))
    if len(files) != 1:
        raise RuntimeError(f'Expected one h5 file, found {files}')
    dataset = swm.data.HDF5Dataset(path=files[0], keys_to_cache=['action', 'proprio'])
    dataset_info = {'path': str(files[0]), 'columns': dataset.column_names, 'rows': len(dataset), 'episodes': len(dataset.lengths)}
    print('Dataset:', dataset_info, flush=True)
    ep_col = 'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    eps = dataset.get_col_data(ep_col).reshape(-1)
    steps = dataset.get_col_data('step_idx').reshape(-1)
    unique, inverse = np.unique(eps, return_inverse=True)
    max_step = np.full(len(unique), -1, dtype=np.int64)
    np.maximum.at(max_step, inverse, steps)
    valid = np.flatnonzero(steps <= max_step[inverse] - OFFSET)
    # Same sample selection as the repository's eval.py.
    rows = np.sort(valid[np.random.default_rng(SEED).choice(len(valid)-1, size=COUNT, replace=False)])
    order = np.random.default_rng(SEED + 1).permutation(COUNT)
    tasks = [{'task_id': int(i), 'dataset_row': int(rows[i]), 'episode_idx': int(eps[rows[i]]),
              'start_step': int(steps[rows[i]]), 'goal_step': int(steps[rows[i]]+OFFSET),
              'policy_seed': SEED+int(i)} for i in order]
    with (RESULTS/'tasks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(tasks[0])); writer.writeheader(); writer.writerows(tasks)
    (RESULTS/'dataset_info.json').write_text(json.dumps(dataset_info, indent=2))
    process = {}
    for col in ['action','proprio']:
        data = dataset.get_col_data(col)
        process[col] = StandardScaler().fit(data[~np.isnan(data).any(axis=1)])
    process['goal_proprio'] = process['proprio']
    transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet), transforms.Resize(size=224)])
    return dataset, tasks, process, {'pixels': transform, 'goal': transform}

def run(args):
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.policy == 'check':
        model = load_model().to(args.device)
        print('Model preflight OK; torch threads', torch.get_num_threads(), flush=True)
        return
    model = load_model().to(args.device) if args.policy == 'lewm' else None
    dataset, tasks, process, transform = prepare_dataset()
    out_dir = RESULTS / args.policy
    out_dir.mkdir(exist_ok=True)
    settings = dict(policy=args.policy, dataset_source='quentinll/lewm-tworooms', checkpoint_source='quentinll/lewm-tworooms',
                    sample_seed=SEED, selected_tasks=COUNT, goal_offset=OFFSET, eval_budget=BUDGET,
                    horizon=5, action_block=5, receding_horizon=5, samples=300, cem_steps=10, topk=30,
                    device=args.device if args.policy == 'lewm' else 'cpu', threads=args.threads, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, eval='one episode at a time; deterministic policy seed 42+task_id',
                    model_precision='float32', package_versions={'torch':torch.__version__, 'stable_worldmodel':'0.1.1','stable_pretraining':'0.1.8'})
    (out_dir/'config.json').write_text(json.dumps(settings, indent=2))
    for task in tasks[:args.limit]:
        i = task['task_id']; output = out_dir/f'task_{i:02d}.json'
        if output.exists():
            continue
        print('BEGIN', args.policy, task, flush=True)
        t0 = time.monotonic()
        world = RecordingWorld(env_name='swm/TwoRoom-v1', num_envs=1, max_episode_steps=2*BUDGET, image_shape=(224,224))
        try:
            if model is None:
                policy = swm.policy.RandomPolicy(seed=task['policy_seed'])
            else:
                solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1,
                           n_steps=10, topk=30, device=args.device, seed=task['policy_seed'])
                policy = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5),
                          process=process, transform=transform)
            world.set_policy(policy)
            metrics = world.evaluate(dataset=dataset, episodes_idx=[task['episode_idx']], start_steps=[task['start_step']],
                                     goal_offset=OFFSET, eval_budget=BUDGET, callables=CALLS)
            trace = np.stack(world.trace)
            success = bool(metrics['episode_successes'][0])
            data = dict(**task, policy=args.policy, success=success, steps=len(trace)-1,
                        start=trace[0].tolist(), goal=world.goal.tolist(), final=trace[-1].tolist(),
                        final_distance=float(np.linalg.norm(trace[-1]-world.goal)), elapsed_seconds=time.monotonic()-t0,
                        environment_seed=np.asarray(metrics['seeds']).tolist(), trajectory=trace.tolist())
            # Store actual observations for visual evidence.
            np.savez_compressed(out_dir/f'task_{i:02d}_frames.npz', frames=np.stack(world.frames), goal=world.goal_frame)
            tmp = output.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(output)
            print('DONE', args.policy, i, 'success=', success, 'steps=', data['steps'], 'sec=', round(data['elapsed_seconds'],2), flush=True)
        finally:
            world.close()
    print('Run finished', args.policy, flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--policy', choices=['check','random','lewm'], required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda'); p.add_argument('--threads', type=int, default=8); p.add_argument('--limit', type=int, default=50)
    run(p.parse_args())
