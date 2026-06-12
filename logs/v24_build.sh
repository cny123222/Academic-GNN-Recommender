set -e
cd /root/Academic-GNN-Recommender
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== CV ext seeds 3-6 $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview \
  --ens-seeds 3 4 5 6 --ens-agg logit --save-seed-scores logs/pool_cv_ext.npz --name v24cv_ext
echo "=== META ext seeds 3-6 $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode meta \
  --ens-seeds 3 4 5 6 --ens-agg logit --save-seed-scores logs/pool_meta_ext.npz --name v24meta_ext
echo "=== CVBAG ext seeds 3-6 $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview \
  --neg-seed 100 --ens-seeds 3 4 5 6 --ens-agg logit --save-seed-scores logs/pool_cvbag_ext.npz --name v24cvbag_ext
echo "=== DROPBAG ext seeds 3-6 $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode dropout \
  --neg-seed 200 --ens-seeds 3 4 5 6 --ens-agg logit --save-seed-scores logs/pool_dropbag_ext.npz --name v24dropbag_ext
echo "=== METABAG seeds 0-2 (neg-seed 300) $(date +%H:%M:%S) ==="
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode meta \
  --neg-seed 300 --ens-seeds 0 1 2 --ens-agg logit --save-seed-scores logs/pool_metabag.npz --name v24metabag
echo "=== ALL DONE $(date +%H:%M:%S) ==="
