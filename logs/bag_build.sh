set -e
cd /root/Academic-GNN-Recommender
echo "=== DROP_BAG (dropout neg-seed 200) $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode dropout \
  --neg-seed 200 --ens-seeds 0 1 2 --dump drop_bag3
echo "=== META_BAG (meta neg-seed 300) $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode meta \
  --neg-seed 300 --ens-seeds 0 1 2 --dump meta_bag3
echo "=== CV_BAG_B (crossview neg-seed 400) $(date +%H:%M:%S) ==="
python tools/eval_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview \
  --neg-seed 400 --ens-seeds 3 4 5 --dump cv_bag3b
echo "=== ALL DONE $(date +%H:%M:%S) ==="
