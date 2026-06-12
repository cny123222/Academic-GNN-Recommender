set -e
cd /root/Academic-GNN-Recommender
echo "=== BASE $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0 \
  --ens-seeds 0 1 2 --ens-agg logit --name v21base --save-seed-scores logs/pool_base.npz
echo "=== CROSSVIEW $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview \
  --ens-seeds 0 1 2 --ens-agg logit --name v21cv --save-seed-scores logs/pool_cv.npz
echo "=== META $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode meta \
  --ens-seeds 0 1 2 --ens-agg logit --name v21meta --save-seed-scores logs/pool_meta.npz
echo "=== ALL DONE $(date +%H:%M:%S) ==="
