#!/usr/bin/env bash
# Stage HetTree: 2-level semantic-tree channel fusion on the CHAMPION config (crossview + struct +
# coauthor + cociteauthor). Reference = cv_ref (0.9522, already dumped).
#   cv_hettree : champion + --hettree (cite group vs social group, hierarchical fusion)
# Gate: held-out >= cv_ref + 0.0010 (>=0.9532) AND sharp <= 0.021 -> build + submit.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_hettree (champion + HetTree fusion) ==================="
python tools/eval_cnsgnn.py $CV --hettree --dump cv_hettree

echo "=================== SUMMARY (ref cv_ref=0.9522) ==================="
python tools/combine_ens.py --names cv_ref
python tools/combine_ens.py --names cv_hettree
echo "=== HetTree as a pool member on top of v23 pool? ==="
python tools/combine_ens.py --names crossview7 sslw5_7 base5 meta3 cv_bag3 drop_bag3 meta_bag3 cv_hettree
echo "P4 DONE"
