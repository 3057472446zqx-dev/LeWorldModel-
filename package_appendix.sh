#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/lewm_exp1
while kill -0 1482 2>/dev/null || kill -0 1483 2>/dev/null; do sleep 3; done
.venv/bin/python verify_appendix.py | tee results_appendix/verification.txt
.venv/bin/python summarize_appendix.py | tee results_appendix/final_summary.log
.venv/bin/python - <<'PY'
import json
s=json.load(open('results_appendix/summary.json'))
assert s['matched_tasks']==50 and all(x['completed']==50 for x in s['policies'].values()), s
PY
.venv/bin/python -m pip freeze > results_appendix/requirements_lock.txt
git -C le-wm rev-parse HEAD > results_appendix/repository_commit.txt
cp le-wm/config/eval/tworoom.yaml results_appendix/official_tworoom.yaml
cp le-wm/config/eval/solver/cem.yaml results_appendix/official_cem.yaml
cp downloads/hf_tworoom/config.json results_appendix/checkpoint_config.json
sha256sum downloads/hf_tworoom/weights.pt > results_appendix/weights.sha256
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > results_appendix/gpu.txt
lscpu > results_appendix/cpu.txt
cat > results_appendix/README.md <<'EOF'
# TwoRoom evaluation aligned with paper appendix D and F.1

Paper: https://arxiv.org/html/2603.19312v2
Code: https://github.com/lucas-maes/le-wm
Data: https://huggingface.co/datasets/quentinll/lewm-tworooms
Weights: https://huggingface.co/quentinll/lewm-tworooms

The second evaluation uses the same official model weights, evaluation library, task sampling procedure and paired random baseline as the first evaluation, with goal offset 100, maximum budget 150, and CEM 10 iterations as stated in appendices F.1 and D. CEM retains 300 candidates, 30 elites, initial variance 1, horizon 5, receding horizon 5, action block 5. We use 50 eligible sampled starts with seed 42 (goal offset changes eligibility, so the selected task list differs from round 1). All 50 tasks are run using both policies; the same start and goal are used within each matched pair. Goal success is distance <16 pixels in the released environment. The model is evaluated with frozen official weights and float32 using CUDA on the vGPU instance, and each task uses deterministic seed 42+task_id. CPU random baseline. This is an evaluation of the provided model, not a training reproduction. GPU hardware and per-task seed protocol differ from the original paper's hardware/unspecified evaluation seeds. The referenced paper Figure 6 reports LeWM 87%, Random 0%. We retain all raw outcomes, regardless of deviation from the paper.
EOF
.venv/bin/python - <<'PY'
from pathlib import Path
import zipfile
root=Path.cwd()
with zipfile.ZipFile(root/'LeWM_TwoRoom_Appendix_Experiment1.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in (root/'results_appendix').rglob('*'):
  if p.is_file():z.write(p,p.relative_to(root))
 for s in ['run_tworoom_appendix.py','summarize_appendix.py','verify_appendix.py','package_appendix.sh']:
  z.write(root/s,s)
 for s in ['random_appendix.log','lewm_appendix.log']:
  z.write(root/'logs'/s,'logs/'+s)
 print('Archive ready',z.filename)
PY
