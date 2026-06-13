#!/usr/bin/env bash
# Stage P6 (evidence-driven): transductive self-training, single-seed proof-of-concept.
# Diagnostic showed residual errors are thin-evidence connected pairs. Adding high-confidence
# (unlabeled) test_refs as pseudo-ref edges densifies author profiles -> new connectors for the
# thin region. Confidence from the cheap structural blend (no GNN). 1 seed each for a fast read;
# if self-train beats baseline on held-out with sharp held, scale to 3 seeds + deploy.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0"

echo "=================== cv_b0 (champion, seed 0, baseline) ==================="
python tools/eval_cnsgnn.py $CV --dump cv_b0

echo "=================== cv_st0 (champion + self-train 5%, seed 0) ==================="
python tools/eval_cnsgnn.py $CV --self-train-frac 0.05 --dump cv_st0

echo "=================== SUMMARY ==================="
python tools/combine_ens.py --names cv_b0
python tools/combine_ens.py --names cv_st0
echo "=== error buckets: did the thin-evidence region improve? ==="
python tools/diag_error_buckets.py cv_st0
echo "P6 DONE"
