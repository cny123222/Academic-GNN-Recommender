set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== MAGNN x10 (concat fusion, full data) $(date +%H:%M:%S) ==="
python tools/predict_magnn.py --fusion concat --coauthor --l2norm --hidden 256 --heads 8 \
  --dropout 0.2 --epochs 420 --frac 0.48 --ens-seeds 0 1 2 3 4 5 6 7 8 9 \
  --save-seed-scores logs/pool_magnn.npz --name v22magnn
echo "=== DROP_BAG (dropout SSL, neg-seed 200, full data) $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode dropout \
  --neg-seed 200 --ens-seeds 0 1 2 --ens-agg logit \
  --save-seed-scores logs/pool_dropbag.npz --name v22dropbag
echo "=== ALL DONE $(date +%H:%M:%S) ==="
