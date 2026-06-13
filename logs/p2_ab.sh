#!/usr/bin/env bash
# Stage C held-out A/B: the paper co-reference HYPERGRAPH channel, same base config as
# ab_base (--coauthor --cociteauthor, no SSL) so ab_base is the matched reference.
#   ab_hyper : ab_base + --hypergraph (paper co-reference clique channel)
# Gate (per plan): held-out +0.001~0.002 over ab_base AND sharp held (<= 0.021) -> into main
# model; else fall back to an independent pool member and measure decorrelation contribution.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--coauthor --cociteauthor --ens-seeds 0 1 2"

echo "=================== ab_hyper (vs ab_base 0.9471) ==================="
python tools/eval_cnsgnn.py $COMMON --hypergraph --dump ab_hyper

echo "=================== ab_hyper_struct (vs ab_struct 0.9517) ==================="
python tools/eval_cnsgnn.py $COMMON --struct-scalars --hypergraph --dump ab_hyper_struct

echo "=================== SUMMARY ==================="
python tools/combine_ens.py --names ab_base
python tools/combine_ens.py --names ab_hyper
python tools/combine_ens.py --names ab_struct
python tools/combine_ens.py --names ab_hyper_struct
echo "=== decorrelation: does ab_hyper add to the struct base as a pool member? ==="
python tools/combine_ens.py --names ab_struct ab_hyper
echo "P2 DONE"
