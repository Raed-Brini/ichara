# Ichara - Copyright (C) 2026 Raed Brini. GNU AGPL-3.0, see LICENSE.
"""Train the model used by the website (docs/model.js): the paper's recipe (40 epochs, augmentation,
class weights, no checkpoint selection) on all recordings. Run from the project folder: python site_build/train_demo.py"""
import sys, random, base64, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '.')
from train_model import SignLanguageGRU, SignLanguageDataset, load_dataset
from torch.utils.data import DataLoader
X, y, *_ = load_dataset('dataset'); C = np.array(sorted(set(y))); yi = np.searchsorted(C, y); K = len(C)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(0); np.random.seed(0); torch.manual_seed(0)
dl = DataLoader(SignLanguageDataset(X, yi, augment=True, classes=C), batch_size=8, shuffle=True)
m = SignLanguageGRU(num_classes=K).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
loss = nn.CrossEntropyLoss(weight=torch.tensor(len(yi) / (K * np.bincount(yi)), dtype=torch.float32).to(dev))
for _ in range(40):
    m.train()
    for a, b in dl: opt.zero_grad(); loss(m(a.to(dev)), b.to(dev)).backward(); opt.step()
w = np.concatenate([v.numpy().ravel() for v in m.cpu().state_dict().values()]).astype('<f2')
open('docs/model.js', 'w').write('window.ICHARA_MODEL="' + base64.b64encode(w.tobytes()).decode() + '";\n')
print('docs/model.js written for', list(C), '- with other signs, update KEYS and the layer sizes in docs/try.js too')
