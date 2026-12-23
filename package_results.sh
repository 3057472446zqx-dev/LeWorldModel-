#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/lewm_exp1
while kill -0 2670 2>/dev/null; do sleep 5; done
.venv/bin/python verify_results.py | tee results/verification.txt
.venv/bin/python summarize.py | tee results/final_summary.log
.venv/bin/python -m pip freeze > results/requirements_lock.txt
git -C le-wm rev-parse HEAD > results/repository_commit.txt
cp le-wm/config/eval/tworoom.yaml results/official_tworoom.yaml
cp le-wm/config/eval/solver/cem.yaml results/official_cem.yaml
cp downloads/hf_tworoom/config.json results/checkpoint_config.json
cat > results/README.md <<'EOF'
# LeWorldModel TwoRoom navigation experiment (CPU)

Research paper: https://arxiv.org/html/2603.19312v2
Official implementation: https://github.com/lucas-maes/le-wm
Official data: https://huggingface.co/datasets/quentinll/lewm-tworooms
Official pretrained weights: https://huggingface.co/quentinll/lewm-tworooms

Task: reproduce goal-conditioned planning with pretrained weights and a matched random-action baseline. The task list was drawn exactly as in the repository's eval.py using seed 42, then processed in a fixed permuted order (seed 43). The dataset supplies start and goal observations and positions. Evaluation uses the released repository's TwoRoom settings: goal offset 25 steps, action budget 50, image size 224, horizon 5, receding horizon 5, action block 5, CEM 300 candidates, 30 iterations, 30 elites. Successful termination is the environment's Euclidean goal-distance criterion (<16 pixels).

The release's stable-worldmodel 0.1.1 implementation was used with weights loaded strictly from the provided state dict. No new model training. CPU float32; 16 threads for LeWM, 2 threads for random. One task was evaluated at a time to preserve incremental records, with deterministic action/solver seed 42+task_id. Therefore this is a CPU evaluation using the repository configuration, and the independent seeds and processing order differ from the original batched GPU script. The paper's Appendix F.1 states different goal distance/budget values; do not claim exact numerical reproduction of the paper's figure solely from this run.

Files: summary.json = aggregate and matched comparison; episodes.csv = per-policy outcome; tasks.csv = fixed test list; random/ and lewm/ = per-task raw JSON trajectories and NPZ observed frame sequences; success_comparison.png and trajectory_examples.png = figures from these records; verification.txt = independent consistency checks against data (start/goal/termination/step counts); official config, checkpoint config, lock file and model hash document provenance. Logs and exact scripts are included in the zip. For rerunning, obtain the official HDF5 data under stablewm/ and official config.json/weights.pt under downloads/hf_tworoom/, install the indicated dependencies, then run run_tworoom_cpu.py with each policy; summarize.py and verify_results.py aggregate/check the results.
EOF
.venv/bin/python - <<'PY'
from pathlib import Path
import zipfile
root=Path.cwd()
with zipfile.ZipFile(root/'LeWM_TwoRoom_CPU_Experiment1.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in (root/'results').rglob('*'):
  if p.is_file(): z.write(p,p.relative_to(root))
 for s in ['run_tworoom_cpu.py','summarize.py','verify_results.py','package_results.sh']:
  z.write(root/s,s)
 for s in ['random_full.log','lewm_full.log','recovery3.log']:
  z.write(root/'logs'/s,'logs/'+s)
print('Archive ready:',root/'LeWM_TwoRoom_CPU_Experiment1.zip')
PY
