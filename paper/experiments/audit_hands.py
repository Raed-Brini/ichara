"""Second audit: hand coverage per recording, its effect on accuracy, and the recorder's real frame rate."""
import os, sys, json, time, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from train_model import load_dataset
X, y, *_ = load_dataset('dataset')
n = ((X[:, :, 0] > .5) | (X[:, :, 1] > .5)).sum(1); weak = n < 8
Z = np.load(os.path.join(HERE, 'preds_full.npz')); ok = (Z['P'].argmax(2) == Z['y'][None])            # seeds x recordings
out = {'no_hand': int((n == 0).sum()), 'weak_lt8': int(weak.sum()), 'weak_per_class': {c: int((weak & (y == c)).sum()) for c in sorted(set(y))},
       'median_hand_frames': float(np.median(n)), 'acc_weak': float(ok[:, weak].mean()), 'acc_rest': float(ok[:, ~weak].mean()), 'error_share_weak': float((~ok[:, weak]).sum() / (~ok).sum())}
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
det = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(base_options=python.BaseOptions(model_asset_path='holistic_landmarker.task'),
    min_face_detection_confidence=.5, min_face_landmarks_confidence=.5, min_hand_landmarks_confidence=.5))
from PIL import Image; import glob
fr = [np.asarray(Image.open(f).convert('RGB')) for f in sorted(glob.glob(os.environ.get('FRAMES', 'site_build/final/try_test/asslema/*.png')))]
T = []
for f in fr * 3:
    t = time.perf_counter(); det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=f)); T.append(time.perf_counter() - t)
T = np.array(T[5:]); out.update(ms_median=float(np.median(T) * 1000), ms_p10=float(np.percentile(T, 10) * 1000), ms_p90=float(np.percentile(T, 90) * 1000), seconds_30=float(np.median(T) * 30))
J = os.path.join(HERE, 'audit_hands.json')                      # speed varies a lot between runs: keep every median
old = json.load(open(J)) if os.path.exists(J) else {}
out['ms_runs'] = old.get('ms_runs', []) + [out['ms_median']]
json.dump(out, open(os.path.join(HERE, 'audit_hands.json'), 'w'), indent=1); print(json.dumps(out))
