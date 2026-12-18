# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import os
import sys
import numpy as np
import torch
import datetime
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
from train_model import load_dataset, SignLanguageDataset, SignLanguageGRU
from torch.utils.data import DataLoader
from feature_utils import FEATURE_DIM

def evaluate_model():
    DATASET_DIR = "dataset"
    if not os.path.exists("tsl_model.pth") or not os.path.exists("classes.npy"):
        print("Model or classes not found. Run train_model.py first.")
        return

    # Load dataset exactly like train_model.py to get the test split
    X_raw, y_raw, groups, _, signers = load_dataset(DATASET_DIR)
    
    if len(X_raw) == 0:
        print("No data found.")
        return

    encoder = LabelEncoder()
    encoder.classes_ = np.load("classes.npy", allow_pickle=True)
    y_encoded = encoder.transform(y_raw)
    
    if len(np.unique(groups)) > 1:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X_raw, y_encoded, groups))
        X_test = X_raw[test_idx]
        y_test = y_encoded[test_idx]
        test_signers = signers[test_idx]
    else:
        _, X_test, _, y_test, _, test_signers = train_test_split(X_raw, y_encoded, signers, test_size=0.2, random_state=42)

    test_dataset = SignLanguageDataset(X_test, y_test, augment=False, classes=encoder.classes_)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLanguageGRU(input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=len(encoder.classes_)).to(device)
    model.load_state_dict(torch.load("tsl_model.pth", map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(device)
            outputs = model(sequences)
            probs = torch.softmax(outputs, dim=1)
            max_prob, predicted = torch.max(probs, 1)
            
            all_probs.append(max_prob.item())
            all_preds.append(predicted.item())
            all_labels.append(labels.item())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    output_lines = []
    def log_print(msg=""):
        print(msg)
        output_lines.append(str(msg))

    log_print(f"Evaluated on {len(all_labels)} validation sequences.")
    
    log_print("\n--- CONFUSION MATRIX (Test Set) ---")
    cm = confusion_matrix(all_labels, all_preds)
    log_print(cm)
    
    log_print("\n--- CLASSIFICATION REPORT ---")
    try:
        log_print(classification_report(all_labels, all_preds, target_names=encoder.classes_))
    except ValueError as e:
        log_print(f"Could not generate classification report (possibly incomplete classes in test set): {e}")

    log_print("\n--- PER-SIGNER ACCURACY ---")
    unique_signers = np.unique(test_signers)
    for signer in unique_signers:
        mask = (test_signers == signer)
        n_samples = np.sum(mask)
        if n_samples == 0: continue
        
        acc = np.mean(all_preds[mask] == all_labels[mask]) * 100
        warning = " [WARNING: <10 samples, might not be meaningful]" if n_samples < 10 else ""
        log_print(f"Signer '{signer}': {acc:.2f}% (on {n_samples} samples){warning}")

    log_print("\n--- THRESHOLD ANALYSIS ---")
    thresholds = [0.3, 0.5, 0.7]
    for thresh in thresholds:
        accepted_idx = all_probs >= thresh
        if np.sum(accepted_idx) == 0:
            log_print(f"Threshold {thresh}: 0 predictions accepted.")
            continue
        
        acc = np.mean(all_preds[accepted_idx] == all_labels[accepted_idx])
        coverage = np.mean(accepted_idx)
        log_print(f"Threshold {thresh:.2f}:")
        log_print(f"  Accuracy (on accepted): {acc*100:.2f}%")
        log_print(f"  Coverage (fraction accepted): {coverage*100:.2f}%\n")
        
    with open("evaluation_log.txt", "a", encoding="utf-8") as f:
        f.write(f"\n========================================\n")
        f.write(f"EVALUATION RUN: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n".join(output_lines) + "\n")
        f.write(f"========================================\n")
        
if __name__ == "__main__":
    evaluate_model()
