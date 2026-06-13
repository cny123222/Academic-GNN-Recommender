#!/usr/bin/env bash
# Stage P7 (deep-review lead): semantic-kNN structure completion (content-as-structure cold-start
# rescue). diag_semknn_coverage showed disconnected POSITIVES get a semantic connector 29x more than
# disconnected NEGATIVES -> highly discriminative for the cold-start region (our weakest bucket).
# Champion + --semknn 10, seed 0, vs baseline cv_b0 (0.9515). Gate: held-out > cv_b0 with the
# disconnected bucket improving -> scale to 3 seeds + deploy.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0"

echo "=================== cv_sem10 (champion + semantic-kNN K=10, seed 0) ==================="
python tools/eval_cnsgnn.py $CV --semknn 10 --dump cv_sem10

echo "=================== SUMMARY (baseline cv_b0=0.9515) ==================="
python tools/combine_ens.py --names cv_b0
python tools/combine_ens.py --names cv_sem10
echo "=== error buckets: did the DISCONNECTED (cold-start) region improve? ==="
python tools/diag_error_buckets.py cv_sem10
echo "P7 DONE"
