#!/usr/bin/env bash
# Stage B held-out A/B: isolate the two in-model signals on the fast base config
# (--coauthor --cociteauthor, no SSL), 3 seeds each, dumped for combine_ens scoring.
#   ab_base    : reference (shared query, no struct scalars)
#   ab_relbias : + HINormer relation-typed attention query offset
#   ab_struct  : + 3 struct scalars to the decoder (the submission-path scalar set)
#   ab_bet     : ab_struct + betweenness_gap scalar
# Gate (per plan): held-out >= +0.0010 over its matched base AND sharp <= 0.021.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--coauthor --cociteauthor --ens-seeds 0 1 2"

echo "=================== ab_base ==================="
python tools/eval_cnsgnn.py $COMMON --dump ab_base

echo "=================== ab_relbias ==================="
python tools/eval_cnsgnn.py $COMMON --rel-attn-bias --dump ab_relbias

echo "=================== ab_struct ==================="
python tools/eval_cnsgnn.py $COMMON --struct-scalars --dump ab_struct

echo "=================== ab_bet ==================="
python tools/eval_cnsgnn.py $COMMON --struct-scalars --extra-feats betweenness_gap --dump ab_bet

echo "=================== SUMMARY ==================="
python tools/combine_ens.py --names ab_base
python tools/combine_ens.py --names ab_relbias
python tools/combine_ens.py --names ab_struct
python tools/combine_ens.py --names ab_bet
echo "ALL DONE"
