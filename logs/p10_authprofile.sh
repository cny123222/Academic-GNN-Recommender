#!/usr/bin/env bash
# Stage P10: author-profile centroid (feature_sim baseline) as a decoder scalar.
# Diagnostic: standalone centroid-sim AUC 0.75 (disconnected) / 0.74 (connected) -- discriminative on
# BOTH cold-start and the thin-evidence connected region (77% of champion errors). feat_sim_max (MAX
# over refs) is already available; this tests the orthogonal MEAN/centroid (overall topical fit).
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_aprof_3 (champion + feature_sim centroid scalar, 3 seeds) ==================="
python tools/eval_cnsgnn.py $CV --extra-feats feature_sim --dump cv_aprof_3

echo "=================== SUMMARY (champion cv_ref=0.9522) ==================="
python tools/combine_ens.py --names cv_ref
python tools/combine_ens.py --names cv_aprof_3
echo "=== does it lift the saturated v23 pool (0.9544)? ==="
python tools/combine_ens.py --names crossview7 sslw5_7 base5 meta3 cv_bag3 drop_bag3 meta_bag3 cv_aprof_3
echo "=== error buckets ==="
python tools/diag_error_buckets.py cv_aprof_3
echo "P10 DONE"
