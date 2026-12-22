"""Figures + numbers.tex for the paper, generated from audit.json and results.json."""
import os, json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(HERE); ROOT = os.path.dirname(PAPER)
FIG = os.path.join(PAPER, 'figures'); os.makedirs(FIG, exist_ok=True)
A = json.load(open(os.path.join(HERE, 'audit.json'))); R = json.load(open(os.path.join(HERE, 'results.json')))
NAME = {'al hamdux': 'El hamdoulillah', 'asslemax': 'Asslema', 'cvx': 'Ça va'}
CLS = R['classes']; K = len(CLS)

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'DejaVu Sans'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'axes.edgecolor': '#1B1F14', 'text.color': '#1B1F14', 'axes.labelcolor': '#1B1F14', 'xtick.color': '#1B1F14', 'ytick.color': '#1B1F14',
                     'axes.titlesize': 8.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
INK, YOUNG, OLIVE, GREY = '#1B1F14', '#C9D66B', '#7A8A28', '#A3A892'                 # the website's palette
GREENS = LinearSegmentedColormap.from_list('ichara', ['#FAFAF3', YOUNG, '#59661F'])

# ---- teaser: five moments of one real recording, posed on the website's engraved figure
MOMENTS = [8, 17, 21, 23, 27]                                                      # frame numbers, counted from 1
J = json.loads(open(os.path.join(ROOT, 'docs', 'joints.js'), encoding='utf-8').read().split('=', 1)[1].strip().rstrip(';'))['asslema']
BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
from PIL import ImageDraw
strip = []
for n in MOMENTS:
    im = Image.open(os.path.join(ROOT, 'docs', 'media', 'asslema', f'{n-1:02d}.webp')).convert('RGBA'); w, h = im.size
    bg = Image.new('RGBA', im.size, 'white'); bg.alpha_composite(im); d = ImageDraw.Draw(bg); P = [(x * w, y * h) for x, y in J['f'][n - 1]]
    for a, b in BONES: d.line([P[a], P[b]], fill='#A8324A', width=5)
    for x, y in P: d.ellipse([x - 8, y - 8, x + 8, y + 8], fill='#A8324A')
    strip.append(bg.convert('RGB').resize((640, round(h * 640 / w)), Image.LANCZOS))
c = Image.new('RGB', (640 * 5 + 40 * 4, strip[0].height), 'white')
for i, s in enumerate(strip): c.paste(s, (i * 680, 0))
c.save(os.path.join(FIG, 'teaser.jpg'), quality=90)

# ---- dataset composition
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.2), gridspec_kw={'width_ratios': [1.6, 1]})
ss = A['sessions']; order = sorted(ss, key=lambda k: (ss[k]['label'], k))
cols = {c: col for c, col in zip(sorted(NAME), [YOUNG, INK, GREY])}
ax[0].bar(range(len(order)), [ss[k]['n'] for k in order], color=[cols[ss[k]['label']] for k in order], width=.7)
ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels([f"S{i+1}" for i in range(len(order))])
ax[0].set_ylabel('sequences'); ax[0].set_title('Sequences per recording session')
ax[0].set_ylim(0, 34)
ax[0].legend(handles=[Patch(color=cols[c], label=NAME[c]) for c in sorted(NAME)], fontsize=7.5, loc='upper left', ncol=3, handlelength=1, columnspacing=1.2)
tp = A['tracking_per_class']; x = np.arange(len(tp))
ax[1].bar(x - .2, [tp[c]['left'] for c in sorted(tp)], .4, color=INK, label='hand A')
ax[1].bar(x + .2, [tp[c]['right'] for c in sorted(tp)], .4, color=YOUNG, label='hand B')
ax[1].set_xticks(x); ax[1].set_xticklabels([NAME[c] for c in sorted(tp)], fontsize=7.5); ax[1].set_ylim(0, 1.15); ax[1].set_yticks([0, .5, 1])
ax[1].set_ylabel('fraction of frames'); ax[1].set_title('Hand tracking coverage'); ax[1].legend(fontsize=7.5, loc='upper right', ncol=2, handlelength=1, columnspacing=1.2); fig.tight_layout(w_pad=2)
fig.savefig(os.path.join(FIG, 'dataset.pdf')); plt.close(fig)

# ---- ablations
AB = R['ablation']; order = ['full', 'no_velocity', 'no_status', 'no_face', 'hands_only', 'no_hands']
lab = {'full': 'Full (333)', 'no_velocity': '− velocity', 'no_status': '− status flags', 'no_face': '− face anchors', 'hands_only': 'hands only', 'no_hands': 'no hands\n(shortcut probe)'}
fig, ax = plt.subplots(figsize=(3.7, 2.35))
m = [AB[k]['bal_mean'] for k in order]; s = [AB[k]['bal_std'] for k in order]
ax.barh(range(len(order))[::-1], m, xerr=s, color=[YOUNG] + [INK] * 4 + [GREY], height=.62, error_kw={'lw': .7, 'capsize': 2})
ax.set_yticks(range(len(order))[::-1]); ax.set_yticklabels([lab[k] for k in order], fontsize=8)
ax.axvline(1 / K, ls=':', color=GREY, lw=.8); ax.text(1 / K + .01, len(order) - .45, 'chance', fontsize=7, color=GREY)
ax.set_xlim(0, 1.02); ax.set_xlabel('balanced accuracy (LOSO, mean ± sd, 5 seeds)')
fig.savefig(os.path.join(FIG, 'ablation.pdf')); plt.close(fig)

# ---- robustness to hand-tracking loss
HD = R['hand_dropout']; rates = sorted(HD, key=float)
fig, ax = plt.subplots(figsize=(2.4, 2.2))
ax.errorbar([float(r) * 100 for r in rates], [HD[r]['bal_mean'] for r in rates], yerr=[HD[r]['bal_std'] for r in rates], color=OLIVE, marker='o', ms=4, lw=1.6, capsize=2)
ax.set_title('Lost tracking')
ax.axhline(1 / K, ls=':', color=GREY, lw=.8); ax.set_ylim(0, 1.02)
ax.set_xlabel('extra frames lost (%)'); ax.set_ylabel('balanced accuracy')
fig.subplots_adjust(left=.2, right=.97, bottom=.2, top=.88)
fig.savefig(os.path.join(FIG, 'robustness.pdf'), bbox_inches=fig.bbox_inches); plt.close(fig)

# ---- calibration: reliability + coverage
P = np.load(os.path.join(HERE, 'preds_full.npz')); probs = P['P'].reshape(-1, K); y = np.tile(P['y'], P['P'].shape[0])
conf = probs.max(1); corr = (probs.argmax(1) == y)
fig, ax = plt.subplots(1, 2, figsize=(3.94, 2.2))
edges = np.linspace(1 / K, 1, 8); mids, accs, ns = [], [], []
for i in range(len(edges) - 1):
    sel = (conf >= edges[i]) & (conf < edges[i + 1] if i < len(edges) - 2 else conf <= 1)
    if sel.sum() >= 3: mids.append(conf[sel].mean()); accs.append(corr[sel].mean()); ns.append(sel.sum())
ax[0].plot([0, 1], [0, 1], ls=':', color=GREY, lw=.8); ax[0].plot(mids, accs, marker='o', color=OLIVE, ms=4, lw=1.6)
ax[0].set_xlim(1 / K - .02, 1); ax[0].set_ylim(0, 1.02); ax[0].set_xlabel('confidence'); ax[0].set_ylabel('accuracy')
ax[0].set_title(f"Reliability (ECE {R['calibration']['ece']:.3f})")
th = np.linspace(1 / K, .99, 60); cov = [(conf >= t).mean() for t in th]; acc = [corr[conf >= t].mean() if (conf >= t).any() else np.nan for t in th]
ax[1].plot(th, cov, color=INK, lw=1.2, label='coverage'); ax[1].plot(th, acc, color=OLIVE, lw=1.6, label='accuracy on accepted')
ax[1].set_title('Threshold')
ax[1].axvline(.5, ls=':', color=GREY, lw=.8); ax[1].text(.515, .5, 'deployed\nthreshold', fontsize=7, color=GREY)
ax[1].set_xlabel('confidence threshold'); ax[1].set_ylim(0, 1.02); [a.set_yticks([0, .2, .4, .6, .8, 1]) for a in ax]; ax[1].legend(fontsize=7, loc='lower right', handlelength=1.2); fig.subplots_adjust(left=.13, right=.97, bottom=.2, top=.88, wspace=.38)
fig.savefig(os.path.join(FIG, 'calibration.pdf'), bbox_inches=fig.bbox_inches); plt.close(fig)

# ---- pooled confusion matrix (all seeds)
cm = np.zeros((K, K), int)
for t, p in zip(y, probs.argmax(1)): cm[t, p] += 1
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(2.35, 2.35))
ax.imshow(cmn, cmap=GREENS, vmin=0, vmax=1)
for i in range(K):
    for j in range(K): ax.text(j, i, f'{cmn[i,j]*100:.0f}%', ha='center', va='center', fontsize=9, fontweight='bold', color='white' if cmn[i, j] > .55 else INK)
ax.set_xticks(range(K)); ax.set_yticks(range(K)); ax.set_xticklabels([NAME[c] for c in CLS], fontsize=7.5, rotation=20); ax.set_yticklabels([NAME[c] for c in CLS], fontsize=7.5)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.spines[:].set_visible(False)
fig.savefig(os.path.join(FIG, 'confusion.pdf')); plt.close(fig)

# ---- numbers.tex
def pc(v, d=1): return f'{100*v:.{d}f}\\%'
N = {}
f = AB['full']; N['FullAcc'] = pc(f['acc_mean']); N['FullAccSd'] = f"{100*f['acc_std']:.1f}"; N['FullBal'] = pc(f['bal_mean']); N['FullBalSd'] = f"{100*f['bal_std']:.1f}"
N['FullFone'] = f"{f['f1_mean']:.3f}"; N['FullFoneSd'] = f"{f['f1_std']:.3f}"
for k, key in [('no_velocity', 'NoVel'), ('no_status', 'NoStat'), ('no_face', 'NoFace'), ('hands_only', 'HandsOnly'), ('no_hands', 'NoHands')]:
    N[key + 'Bal'] = pc(AB[k]['bal_mean']); N[key + 'BalSd'] = f"{100*AB[k]['bal_std']:.1f}"; N[key + 'Acc'] = pc(AB[k]['acc_mean'])
N['NoAugBal'] = pc(R['no_augmentation']['bal_mean']); N['NoAugBalSd'] = f"{100*R['no_augmentation']['bal_std']:.1f}"
N['ShufBal'] = pc(R['test_time_frame_shuffle']['bal_mean']); N['ShufBalSd'] = f"{100*R['test_time_frame_shuffle']['bal_std']:.1f}"
for k, key in [('majority', 'Maj'), ('logreg_summary', 'LogReg'), ('1nn_flattened', 'Knn')]:
    N[key + 'Bal'] = pc(R['baselines'][k]['bal']); N[key + 'Acc'] = pc(R['baselines'][k]['acc']); N[key + 'Fone'] = f"{R['baselines'][k]['f1']:.3f}"
WORD = {0: 'Zero', 20: 'Twenty', 40: 'Forty', 60: 'Sixty', 80: 'Eighty'}
for r in R['hand_dropout']: N['Drop' + WORD[int(round(float(r) * 100))]] = pc(R['hand_dropout'][r]['bal_mean'])
N['ECE'] = f"{R['calibration']['ece']:.3f}"; N['MeanConf'] = f"{R['calibration']['mean_conf']:.2f}"
for t, w in [('0.5', 'Five'), ('0.7', 'Seven'), ('0.9', 'Nine')]:
    N['Cov' + w] = pc(R['threshold'][t]['coverage']); v = R['threshold'][t]['acc_accepted']; N['AccTh' + w] = pc(v) if v is not None else '--'
o = R['original_split']; N['OrigBest'] = pc(o['best_epoch_acc_mean']); N['OrigFinal'] = pc(o['final_epoch_acc_mean']); N['OrigN'] = str(o['test_n']); N['OrigClasses'] = str(len(o['test_classes']))
for c in CLS: N['Rec' + {'al hamdux': 'Ham', 'asslemax': 'Ass', 'cvx': 'Cav'}[c]] = pc(f['per_class_recall'][c])
N['NoHandFrames'] = pc(A['frames_no_hand']); N['SeqHandless'] = pc(A['seq_with_any_handless_frame'], 0)
N['TrackA'] = pc(A['tracking']['left_hand']); N['TrackB'] = pc(A['tracking']['right_hand']); N['DupFrames'] = pc(A['frames_duplicate_hands']); N['DupSeq'] = pc(A['seq_with_duplicate'])
N['HandLabelOK'] = pc(A['left_label_near_left_shoulder'], 0); N['Runtime'] = f"{R['runtime_s']/60:.0f}"
H = json.load(open(os.path.join(HERE, 'audit_hands.json')))
N['WeakN'] = str(H['weak_lt8']); N['WeakNone'] = str(H['no_hand']); N['WeakAcc'] = pc(H['acc_weak']); N['RestAcc'] = pc(H['acc_rest']); N['RestN'] = str(A['n'] - H['weak_lt8'])
N['WeakShare'] = pc(H['error_share_weak'], 0); N['WeakAss'] = str(H['weak_per_class']['asslemax']); N['HandMedian'] = f"{H['median_hand_frames']:.0f}"; N['TrackMs'] = f"{min(H['ms_runs']):.0f}"; N['TrackMsSlow'] = f"{max(H['ms_runs']):.0f}"
open(os.path.join(PAPER, 'numbers.tex'), 'w', encoding='utf-8').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in N.items()) + '\n')
print(json.dumps(N, indent=1, ensure_ascii=False))
