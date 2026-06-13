#!/usr/bin/env bash
# Stage P14: combine the two P12 winners + explore adjacent capacity/schedule points.
# cv_ep (ep80/lr1e-3)=0.9527, cv_big (h256/heads4)=0.9526. Test whether stacking the settings into
# ONE config compounds, plus a couple of nearby points.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_combo (h256 + heads4 + ep80 + lr1e-3) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --hidden 256 --heads 4 --epochs 80 --lr 1e-3 --dump cv_combo

echo "=================== cv_big8 (h256 + heads8) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --hidden 256 --heads 8 --dump cv_big8

echo "=================== cv_ep_lo (ep120 + lr 7e-4) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --epochs 120 --lr 7e-4 --dump cv_ep_lo

echo "=================== SUMMARY (champion 0.9522; cv_ep 0.9527; cv_big 0.9526) $(date +%H:%M:%S) ==================="
for d in cv_combo cv_big8 cv_ep_lo; do python tools/combine_ens.py --names $d; done
echo "=== best tight pool so far: cv_ep+cv_big+semknn=0.9531; can combo/new beat it? ==="
python tools/combine_ens.py --names cv_ep cv_big cv_sem20_3 cv_combo cv_big8 cv_ep_lo
echo "P14 DONE $(date +%H:%M:%S)"
