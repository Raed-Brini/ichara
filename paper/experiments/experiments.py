"""Experiments for the paper.
Protocol: leave-one-session-out (LOSO) cross-validation over the 9 recording sessions, 5 seeds,
the author's GRU, augmentation and class weighting unchanged, a fixed 40 epochs and NO checkpoint
selection on the held-out session (removes the optimism of the original single split).
Outputs: results.json (all metrics) and preds_*.npz (held-out probabilities) for the figures.
"""
import os, sys, json, time, random, numpy as np, torch, torch.nn as nn
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from train_model import load_dataset, SignLanguageDataset, SignLanguageGRU
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, confusion_matrix
from torch.utils.data import DataLoader
import contextlib, io

with contextlib.redirect_stdout(io.StringIO()):
    X, y_raw, groups, classes, signers = load_dataset('dataset')
enc = LabelEncoder(); y = enc.fit_transform(y_raw); CLS = list(enc.classes_); K = len(CLS)
SESS = sorted(set(groups))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 40

# ---- feature masks (applied to train and test alike)
IDX = {'status': list(range(0, 3)), 'hands_pos': list(range(3, 129)), 'face_pos': list(range(129, 153)),
       'pose_pos': list(range(153, 168)), 'hands_vel': list(range(168, 294)), 'face_vel': list(range(294, 318)),
       'pose_vel': list(range(318, 333))}
def masked(Xa, drop):
    Xa = Xa.copy()
    for k in drop:
        if k == 'hand_status': Xa[:, :, 0:2] = 0
        elif k == 'pose_status': Xa[:, :, 2] = 0
        else: Xa[:, :, IDX[k]] = 0
    return Xa
CONDS = {
    'full': [],
    'no_velocity': ['hands_vel', 'face_vel', 'pose_vel'],
    'no_status': ['status'],
    'hands_only': ['face_pos', 'pose_pos', 'face_vel', 'pose_vel', 'pose_status'],
    'no_hands': ['hands_pos', 'hands_vel', 'hand_status'],
    'no_face': ['face_pos', 'face_vel'],
}

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def class_weights(ytr):
    counts = np.bincount(ytr, minlength=K).astype(float)
    w = len(ytr) / (K * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32) if w.max() / w.min() > 1.5 else None

def train_gru(Xtr, ytr, seed, augment=True):
    set_seed(seed)
    ds = SignLanguageDataset(Xtr, ytr, augment=augment, classes=np.array(CLS))
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(ds, batch_size=8, shuffle=True, generator=g)
    m = SignLanguageGRU(num_classes=K).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    w = class_weights(ytr)
    crit = nn.CrossEntropyLoss(weight=w.to(DEV) if w is not None else None)
    for _ in range(EPOCHS):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad(); loss = crit(m(xb), yb); loss.backward(); opt.step()
    m.eval(); return m

@torch.no_grad()
def predict(m, Xte):
    return torch.softmax(m(torch.tensor(Xte, dtype=torch.float32).to(DEV)), -1).cpu().numpy()

def loso(cond_drop, seeds=SEEDS, augment=True, test_transform=None, tag=None):
    P = np.zeros((len(seeds), len(X), K))
    Xm = masked(X, cond_drop)
    for si, s in enumerate(seeds):
        for sess in SESS:
            te = groups == sess; tr = ~te
            m = train_gru(Xm[tr], y[tr], seed=s * 100 + SESS.index(sess), augment=augment)
            Xte = Xm[te] if test_transform is None else test_transform(Xm[te], s)
            P[si, te] = predict(m, Xte)
    return P

def metrics(P):
    """P: (seeds, n, K). Returns mean/std over seeds of accuracy, macro-F1, balanced accuracy, plus pooled stats."""
    accs, f1s, bals = [], [], []
    for p in P:
        pr = p.argmax(1); accs.append((pr == y).mean()); f1s.append(f1_score(y, pr, average='macro'))
        bals.append(np.mean([(pr[y == c] == c).mean() for c in range(K)]))
    pm = P.mean(0)
    return {'acc_mean': float(np.mean(accs)), 'acc_std': float(np.std(accs)), 'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
            'bal_mean': float(np.mean(bals)), 'bal_std': float(np.std(bals)),
            'per_class_recall': {CLS[c]: float(np.mean([(p.argmax(1)[y == c] == c).mean() for p in P])) for c in range(K)},
            'conf_mean': float(P.max(2).mean()),
            'cm_pooled': confusion_matrix(y, P.reshape(-1, K).argmax(1).reshape(len(SEEDS) if P.shape[0] == len(SEEDS) else P.shape[0], -1)[0], labels=range(K)).tolist()}

def ece(probs, labels, bins=10):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        sel = (conf > edges[i]) & (conf <= edges[i + 1])
        if sel.any(): e += sel.mean() * abs(acc[sel].mean() - conf[sel].mean())
    return float(e)

R = {'classes': CLS, 'sessions': SESS, 'n': int(len(X)), 'seeds': SEEDS, 'epochs': EPOCHS, 'device': DEV}
t0 = time.time()

# 1) feature ablations (includes the full model)
R['ablation'] = {}
for name, drop in CONDS.items():
    P = loso(drop); R['ablation'][name] = metrics(P); np.savez_compressed(os.path.join(HERE, f'preds_{name}.npz'), P=P, y=y)
    print(name, round(R['ablation'][name]['acc_mean'], 3), '±', round(R['ablation'][name]['acc_std'], 3), f'{time.time()-t0:.0f}s', flush=True)

# 2) no augmentation
P = loso([], augment=False); R['no_augmentation'] = metrics(P); print('no_aug', R['no_augmentation']['acc_mean'], flush=True)

# 3) temporal order probe: shuffle frames at test time (velocities shuffled with them)
def shuffle_frames(Xt, s):
    rng = np.random.default_rng(1000 + s); Xt = Xt.copy()
    for i in range(len(Xt)): Xt[i] = Xt[i][rng.permutation(30)]
    return Xt
P = loso([], test_transform=shuffle_frames); R['test_time_frame_shuffle'] = metrics(P); print('shuffle', R['test_time_frame_shuffle']['acc_mean'], flush=True)

# 4) robustness: simulated hand-tracking loss at test time (forward-fill, flag off, velocity zero)
def drop_hands(rate):
    def f(Xt, s):
        rng = np.random.default_rng(2000 + s + int(rate * 100)); Xt = Xt.copy()
        for i in range(len(Xt)):
            for t in range(1, 30):
                if rng.random() < rate:
                    Xt[i, t, 3:129] = Xt[i, t - 1, 3:129]; Xt[i, t, 0:2] = 0; Xt[i, t, 168:294] = 0
        return Xt
    return f
R['hand_dropout'] = {}
for rate in [0.0, 0.2, 0.4, 0.6, 0.8]:
    P = loso([], test_transform=drop_hands(rate)); R['hand_dropout'][str(rate)] = metrics(P); print('drop', rate, R['hand_dropout'][str(rate)]['acc_mean'], flush=True)

# 5) classical baselines on the same LOSO folds
def summary(Xa): return np.concatenate([Xa.mean(1), Xa.std(1), Xa[:, -1] - Xa[:, 0]], 1)
R['baselines'] = {}
for name, mk, feat in [('majority', None, None), ('logreg_summary', lambda: LogisticRegression(max_iter=4000, C=0.5, class_weight='balanced'), summary),
                       ('1nn_flattened', lambda: KNeighborsClassifier(1), lambda Xa: Xa.reshape(len(Xa), -1))]:
    pr = np.zeros(len(X), int); pb = np.zeros((len(X), K))
    for sess in SESS:
        te = groups == sess; tr = ~te
        if mk is None:
            pr[te] = np.bincount(y[tr]).argmax(); pb[te, pr[te][0]] = 1; continue
        clf = mk().fit(feat(X[tr]), y[tr]); pb[te] = clf.predict_proba(feat(X[te])); pr[te] = pb[te].argmax(1)
    R['baselines'][name] = {'acc': float((pr == y).mean()), 'f1': float(f1_score(y, pr, average='macro')),
                            'bal': float(np.mean([(pr[y == c] == c).mean() for c in range(K)]))}
    print(name, R['baselines'][name], flush=True)

# 6) calibration + threshold analysis for the full model (pooled over seeds)
Pf = np.load(os.path.join(HERE, 'preds_full.npz'))['P']
probs = Pf.reshape(-1, K); labels = np.tile(y, len(SEEDS))
R['calibration'] = {'ece': ece(probs, labels), 'mean_conf': float(probs.max(1).mean()),
                    'acc': float((probs.argmax(1) == labels).mean())}
R['threshold'] = {}
for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    keep = probs.max(1) >= th
    R['threshold'][str(th)] = {'coverage': float(keep.mean()), 'acc_accepted': float((probs.argmax(1)[keep] == labels[keep]).mean()) if keep.any() else None}

# 7) replicate the original protocol (one 80/20 session split, seed 42, best-epoch checkpoint on that split)
from sklearn.model_selection import GroupShuffleSplit
tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
rep = []
for s in SEEDS:
    set_seed(s)
    ds = SignLanguageDataset(X[tr_i], y[tr_i], augment=True, classes=np.array(CLS)); dl = DataLoader(ds, batch_size=8, shuffle=True)
    m = SignLanguageGRU(num_classes=K).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    w = class_weights(y[tr_i]); crit = nn.CrossEntropyLoss(weight=w.to(DEV) if w is not None else None)
    best, last = 0, 0
    for ep in range(EPOCHS):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV); opt.zero_grad(); crit(m(xb), yb).backward(); opt.step()
        m.eval(); a = (predict(m, X[te_i]).argmax(1) == y[te_i]).mean(); best = max(best, a); last = a
    rep.append((best, last))
R['original_split'] = {'test_n': int(len(te_i)), 'test_classes': sorted({CLS[c] for c in y[te_i]}),
                       'test_sessions': sorted(set(groups[te_i])), 'best_epoch_acc_mean': float(np.mean([r[0] for r in rep])),
                       'final_epoch_acc_mean': float(np.mean([r[1] for r in rep])), 'final_epoch_acc_std': float(np.std([r[1] for r in rep]))}
print('original', R['original_split'], flush=True)
R['runtime_s'] = time.time() - t0
json.dump(R, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
print('SAVED', R['runtime_s'])
