import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate

v28 = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy").astype(float)
mag = np.load("outputs/scores/v22magnn.npy").astype(float)
print("corr(v28,mag)=%.4f" % np.corrcoef(v28, mag)[0, 1])
thr = threshold_for_pos_rate(v28, 0.4952)
b28 = (v28 >= thr).astype(int)
margin = np.abs(v28 - thr)
mthr = threshold_for_pos_rate(mag, 0.4952)
bm = (mag >= mthr).astype(int)
for w in (0.02, 0.05, 0.10):
    band = margin < w
    n = int(band.sum())
    dis = int(np.sum(bm[band] != b28[band]))
    print("band<%.2f: n=%d (%.1f%%) MAGNN_disagrees=%d (%.1f%% of band)"
          % (w, n, 100 * n / len(v28), dis, 100 * dis / max(n, 1)))
