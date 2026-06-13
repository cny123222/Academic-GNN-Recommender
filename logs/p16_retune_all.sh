#!/usr/bin/env bash
# Stage P16 (overnight): re-deploy every default pool member with the winning P12 recipe
# (--max-epochs 80 --lr 1e-3, which gave cv_ep 0.9527 > cv 0.9522), keeping each member's distinct
# config axis (ssl mode / neg-seed). cv's tuned version already exists (pool_cvep / pool_cvbig), so
# this covers base / meta / cvbag / dropbag. Sequential (single GPU). Saves per-seed scores.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EP="--max-epochs 80 --lr 1e-3 --ens-seeds 0 1 2 --ens-agg logit"

echo "=================== BASE_t (ssl 0) $(date +%H:%M:%S) ==================="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0 $EP \
  --save-seed-scores logs/pool_base_t.npz --name v29base_t

echo "=================== META_t (ssl meta) $(date +%H:%M:%S) ==================="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode meta $EP \
  --save-seed-scores logs/pool_meta_t.npz --name v29meta_t

echo "=================== CVBAG_t (crossview, neg-seed 100) $(date +%H:%M:%S) ==================="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview \
  --neg-seed 100 $EP --save-seed-scores logs/pool_cvbag_t.npz --name v29cvbag_t

echo "=================== DROPBAG_t (dropout, neg-seed 200) $(date +%H:%M:%S) ==================="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode dropout \
  --neg-seed 200 $EP --save-seed-scores logs/pool_dropbag_t.npz --name v29dropbag_t

echo "P16 RETUNE-ALL DONE $(date +%H:%M:%S)"
