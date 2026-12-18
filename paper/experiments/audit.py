"""Dataset audit for the paper: composition, tracking coverage, normalisation glitches, handedness."""
import os, sys, json, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from train_model import load_dataset
X, y, groups, classes, signers = load_dataset('dataset')
out = {'n': int(len(X)), 'classes': {}, 'sessions': {}, 'signers': {}}
for c in sorted(set(y)): out['classes'][c] = int((y == c).sum())
for g in sorted(set(groups)): out['sessions'][g] = {'n': int((groups == g).sum()), 'label': str(y[groups == g][0]), 'signer': str(signers[groups == g][0])}
for s in sorted(set(signers)): out['signers'][s] = int((signers == s).sum())
st = X[:, :, :3]
out['tracking'] = {k: float(st[:, :, i].mean()) for i, k in enumerate(['left_hand', 'right_hand', 'pose'])}
out['tracking_per_class'] = {c: {k: float(st[y == c][:, :, i].mean()) for i, k in enumerate(['left', 'right', 'pose'])} for c in sorted(set(y))}
anyhand = (st[:, :, 0] > .5) | (st[:, :, 1] > .5)
out['frames_no_hand'] = float(1 - anyhand.mean())
out['seq_with_any_handless_frame'] = float((~anyhand).any(1).mean())
# normalisation check: shoulder distance after normalisation should be 1.0
P = X[:, :, 153:168].reshape(len(X), 30, 5, 3)
sw = np.linalg.norm(P[:, :, 1] - P[:, :, 2], axis=-1)
out['shoulder_dist'] = {'mean': float(sw.mean()), 'min': float(sw.min()), 'max': float(sw.max())}
dev = np.abs(sw - 1.0) > 0.10
out['frames_scale_off_10pct'] = float(dev.mean()); out['seq_scale_off_10pct'] = float(dev.any(1).mean())
# duplicate hands: both hand blocks identical (holistic returned the same hand twice)
L, R = X[:, :, 3:66], X[:, :, 66:129]
both = (st[:, :, 0] > .5) & (st[:, :, 1] > .5)
dup = both & (np.abs(L - R).mean(-1) < 0.02)
out['frames_both_hands'] = float(both.mean()); out['frames_duplicate_hands'] = float(dup.mean()); out['seq_with_duplicate'] = float(dup.any(1).mean())
# handedness: is the 'left' hand nearer the left shoulder?
lw = X[:, :, 3]; ls = P[:, :, 1, 0]; rs = P[:, :, 2, 0]
m = st[:, :, 0] > .5
near_left = np.abs(lw - ls) < np.abs(lw - rs)
out['left_label_near_left_shoulder'] = float(near_left[m].mean()) if m.any() else None
mr = st[:, :, 1] > .5; rw = X[:, :, 66]
out['right_label_near_right_shoulder'] = float((np.abs(rw - rs) < np.abs(rw - ls))[mr].mean()) if mr.any() else None
# motion energy per class (mean |velocity| of the hands)
vel = np.abs(X[:, :, 168:294]).mean((1, 2))
out['hand_motion_per_class'] = {c: float(vel[y == c].mean()) for c in sorted(set(y))}
# zero-padded frames / exact duplicates of whole sequences
flat = X.reshape(len(X), -1)
d = [(i, j) for i in range(len(X)) for j in range(i + 1, len(X)) if np.allclose(flat[i], flat[j])]
out['duplicate_sequences'] = len(d)
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'audit.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
