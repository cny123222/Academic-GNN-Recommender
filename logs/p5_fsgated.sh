#!/usr/bin/env bash
# Stage P5 (evidence-driven): connectivity-gated content scalar on the CHAMPION config.
# Diagnostic (diag_error_buckets cv_ref) showed 77% of errors live in CONNECTED pairs, hardest
# in the THIN-EVIDENCE region: conn in [1] (auc .934) and [2,3] (pos .51, auc .944, 12.6% err).
# Global --featsim failed historically only because content lifts the 97% disconnected negatives;
# gating content to connected pairs sidesteps that failure mode and targets the hard region.
# Reference = cv_ref (0.9522). Gate: held-out >= 0.9532 AND sharp <= 0.021 -> build + submit.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_fsgated (champion + connectivity-gated content) ==================="
python tools/eval_cnsgnn.py $CV --featsim-gated --dump cv_fsgated

echo "=================== SUMMARY (ref cv_ref=0.9522) ==================="
python tools/combine_ens.py --names cv_ref
python tools/combine_ens.py --names cv_fsgated
echo "=== error buckets: did the thin-evidence [1,3] region improve? ==="
python tools/diag_error_buckets.py cv_fsgated
echo "=== as a pool member on top of v23 pool? ==="
python tools/combine_ens.py --names crossview7 sslw5_7 base5 meta3 cv_bag3 drop_bag3 meta_bag3 cv_fsgated
echo "P5 DONE"
