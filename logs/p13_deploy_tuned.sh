#!/usr/bin/env bash
# Stage P13: deploy the two tuned winners full-data (cv_ep best 0.9527, cv_big 0.9526) for a board
# submission. Sequential to avoid single-GPU contention. Saves per-seed scores for flexible pooling.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --ens-seeds 0 1 2 --ens-agg logit"

echo "=================== DEPLOY cv_ep (epochs 80, lr 1e-3) $(date +%H:%M:%S) ==================="
python tools/predict_cnsgnn.py $CV --max-epochs 80 --lr 1e-3 \
  --save-seed-scores logs/pool_cvep.npz --name v28cvep

echo "=================== DEPLOY cv_big (hidden 256, heads 4) $(date +%H:%M:%S) ==================="
python tools/predict_cnsgnn.py $CV --hidden 256 --heads 4 \
  --save-seed-scores logs/pool_cvbig.npz --name v28cvbig

echo "P13 DEPLOY DONE $(date +%H:%M:%S)"
