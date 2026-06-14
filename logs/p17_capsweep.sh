#!/usr/bin/env bash
# Stage P17: DECISIVE confirmation that capacity/depth/hparams are exhausted on the champion.
# P12 covered hidden256(+.0004), prop2(-.0001), ep80(+.0005). Here we test the UNTRIED points:
#   - cv_bigep: COMBINE the two winners (hidden256+heads4 + ep80+lr1e-3)  <- best shot
#   - cv_huge : capacity extreme (hidden384 + heads8)
#   - cv_prop3: depth extreme (3 LightGCN prop layers)
#   - cv_reg  : regularization (dropout0.2 + wd5e-4)
# If none clears ~0.9530 ens held-out, capacity tuning is confirmed dead and we move to a new model class.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --struct-scalars --ens-seeds 0 1 2"

echo "=================== cv_bigep (hidden256 heads4 + ep80 lr1e-3) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --hidden 256 --heads 4 --epochs 80 --lr 1e-3 --dump cv_bigep

echo "=================== cv_huge (hidden384 heads8) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --hidden 384 --heads 8 --dump cv_huge

echo "=================== cv_prop3 (3 prop layers) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --prop 3 --dump cv_prop3

echo "=================== cv_reg (dropout0.2 wd5e-4) $(date +%H:%M:%S) ==================="
python tools/eval_cnsgnn.py $CV --dropout 0.2 --wd 5e-4 --dump cv_reg

echo "=================== SUMMARY (champion cv_ref=0.9522, best prior cv_ep=0.9527) $(date +%H:%M:%S) ==================="
for d in cv_ref cv_bigep cv_huge cv_prop3 cv_reg; do python tools/combine_ens.py --names $d; done
echo "P17 DONE $(date +%H:%M:%S)"
