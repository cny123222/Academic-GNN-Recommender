import sys, numpy as np
sys.path.insert(0, ".")
from src.data import load_raw
from src.metrics import threshold_for_pos_rate

raw = load_raw()
pairs = raw.test_refs.astype(np.int64)
cns = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy").astype(float)
gb  = np.load("outputs/scores/v36_coldgbdt.npy").astype(float)
bfrac = 0.4952
rthr = threshold_for_pos_rate(cns, bfrac); gthr = threshold_for_pos_rate(gb, bfrac)
rbin = (cns >= rthr).astype(int); gbin = (gb >= gthr).astype(int)

flip = rbin != gbin
print(f"total flips: {flip.sum()}  ({flip.mean()*100:.2f}%)")
print(f"  CNS+ -> GB- (recall loss): {int(np.sum((rbin==1)&(gbin==0)))}")
print(f"  CNS- -> GB+ (new pos)    : {int(np.sum((rbin==0)&(gbin==1)))}")

# popularity / degree degeneracy on board papers
A = pairs[:,0]; P = pairs[:,1]
nP = raw.num_papers
# paper in-citation popularity from citation edges (dst = cited paper)
cit = np.asarray(raw.citation)
dst = cit[:,1] if cit.shape[1]==2 else cit[1]
pop = np.bincount(dst.astype(np.int64), minlength=nP).astype(float)
paper_pop = pop[P]
unseen = paper_pop == 0
print(f"\nboard pairs w/ zero-popularity (unseen-ish) paper: {unseen.mean()*100:.1f}%")
print(f"  flip rate on zero-pop papers : {flip[unseen].mean()*100:.2f}%")
print(f"  flip rate on seen papers     : {flip[~unseen].mean()*100:.2f}%")
print(f"  among zero-pop flips: CNS+->GB- = {int(np.sum((rbin==1)&(gbin==0)&unseen))}, "
      f"CNS-->GB+ = {int(np.sum((rbin==0)&(gbin==1)&unseen))}")
