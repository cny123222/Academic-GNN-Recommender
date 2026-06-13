#!/usr/bin/env bash
# Stage P12: re-sweep core capacity hparams ON THE CURRENT CHAMPION (crossview+cociteauthor), which
# prior sweeps never covered (they were on the 0.947-era weaker config). Held-out is saturated, so we
# also watch sharpness + the per-config dump for board-transfer potential, not just held-out mF1.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_big (champion + hidden 256 + heads 4) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --hidden 256 --heads 4 --dump cv_big

echo "=================== cv_deep (champion + 2 LightGCN prop layers) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --prop 2 --dump cv_deep

echo "=================== cv_ep (champion + more epochs cap 80 + lower lr) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --epochs 80 --lr 1e-3 --dump cv_ep

echo "=================== SUMMARY (champion cv_ref=0.9522) $(date +%H:%M:%S) ==================="
for d in cv_ref cv_big cv_deep cv_ep; do python tools/combine_ens.py --names $d; done
echo "P12 DONE $(date +%H:%M:%S)"
