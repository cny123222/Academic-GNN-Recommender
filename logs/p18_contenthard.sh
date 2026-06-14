#!/usr/bin/env bash
# P18: add CONTENT-HARD negatives to the proven champion CNS, targeting the disconnected
# cold-start subgroup (the only board lever; ceiling +0.037). Compare DISC_auc to CNS 0.956.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=== cv_ch50 (content-hard 0.5) $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py $CV --content-hard-frac 0.5 --dump cv_ch50

echo "=== cv_ch30 (content-hard 0.3) $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py $CV --content-hard-frac 0.3 --dump cv_ch30

echo "=== DISC subgroup eval $(date +%H:%M:%S) ==="
python tools/eval_cold_subgroup.py 2>&1 | grep -E "cv_ch|cv_ref|cv_ep|cv_bigep|dump|DISC" | head -20
echo "P18 DONE $(date +%H:%M:%S)"
