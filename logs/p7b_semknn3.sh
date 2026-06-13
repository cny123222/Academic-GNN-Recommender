#!/usr/bin/env bash
# Stage P7b: confirm semantic-kNN gain at 3 seeds + test pool lift. Single-seed cv_sem10=0.9523
# already matched the 3-seed champion cv_ref=0.9522 -> 3-seed should clear it.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_sem10_3 (champion + semantic-kNN K=10, 3 seeds) ==================="
python tools/eval_cnsgnn.py $CV --semknn 10 --dump cv_sem10_3

echo "=================== SUMMARY (champion cv_ref=0.9522) ==================="
python tools/combine_ens.py --names cv_ref
python tools/combine_ens.py --names cv_sem10_3
echo "=== does it lift the saturated v23 pool (0.9544)? ==="
python tools/combine_ens.py --names crossview7 sslw5_7 base5 meta3 cv_bag3 drop_bag3 meta_bag3 cv_sem10_3
echo "=== error buckets ==="
python tools/diag_error_buckets.py cv_sem10_3
echo "P7b DONE"
