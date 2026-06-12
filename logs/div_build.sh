set -e
cd /root/Academic-GNN-Recommender
echo "=== LIGHTGCN $(date +%H:%M:%S) ==="
python tools/eval_lightgcn_holdout.py --ens-seeds 0 1 2 --dump lgcn3
echo "=== CITONLY $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py --ens-seeds 0 1 2 --heads 4 --learn-temp --dump citonly3
echo "=== FUSION5B (MAGNN seeds 5-9) $(date +%H:%M:%S) ==="
python tools/eval_fusion_holdout.py --ens-seeds 5 6 7 8 9 --hidden 256 --heads 8 --dump fusion5b
echo "=== CV_BAG (crossview neg-seed 100) $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview \
  --neg-seed 100 --ens-seeds 0 1 2 --dump cv_bag3
echo "=== ALL DONE $(date +%H:%M:%S) ==="
