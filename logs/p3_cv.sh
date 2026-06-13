#!/usr/bin/env bash
# Stage C decisive test: does the paper co-reference hypergraph lift the CHAMPION (crossview)
# config? predict_cnsgnn deploys crossview WITH 3 struct scalars, so:
#   cv_ref     : champion-matched (crossview + struct scalars)            -> reference
#   cv_hyper_ns: crossview + hypergraph, NO struct scalars (the only place
#                the hypergraph helped a single model in stage C)
# If cv_hyper_ns >= cv_ref + 0.0010 with sharp held, it is a genuine in-model win (~1:1 transfer)
# worth a full-data build + submission.
set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CV="--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --ens-seeds 0 1 2"

echo "=================== cv_ref (crossview + struct, champion-matched) ==================="
python tools/eval_cnsgnn.py $CV --struct-scalars --dump cv_ref

echo "=================== cv_hyper_ns (crossview + hypergraph, no struct) ==================="
python tools/eval_cnsgnn.py $CV --hypergraph --dump cv_hyper_ns

echo "=================== cv_hyper_struct (crossview + hypergraph + struct) ==================="
python tools/eval_cnsgnn.py $CV --struct-scalars --hypergraph --dump cv_hyper_struct

echo "=================== SUMMARY ==================="
python tools/combine_ens.py --names cv_ref
python tools/combine_ens.py --names cv_hyper_ns
python tools/combine_ens.py --names cv_hyper_struct
echo "=== does cv_hyper_ns decorrelate from the v23 pool? ==="
python tools/combine_ens.py --names crossview7 sslw5_7 base5 meta3 cv_bag3 drop_bag3 meta_bag3 cv_hyper_ns
echo "P3 DONE"
