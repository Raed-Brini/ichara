# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import os
import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
import random
import math
from feature_utils import FEATURE_DIM

# Intentionally disabled mirroring augmentation: add symmetrical signs to this list to enable (e.g. ["asslema", "chokran"])
FLIPPABLE_SIGNS = []

def flip_sequence(seq):
    """
    Flips a sequence left-to-right by swapping hand and pose features and negating X.
    seq shape: (30, 333)
    """
    flipped = seq.clone()
    
    # 1. Swap Status
    flipped[:, 0] = seq[:, 1]
    flipped[:, 1] = seq[:, 0]
    
    # 2. Swap Hands Coordinates
    flipped[:, 3:66] = seq[:, 66:129]
    flipped[:, 66:129] = seq[:, 3:66]
    
    # 3. Swap Hands Velocities
    flipped[:, 168:231] = seq[:, 231:294]
    flipped[:, 231:294] = seq[:, 168:231]
    
    # 3.5 Face Coordinates Swap (Left: 70/107/61 <-> Right: 336/300/291)
    # Face starts at 129. Each anchor is 3 values.
    # Idx 2 (70) <-> Idx 4 (336)
    flipped[:, 135:138] = seq[:, 141:144]
    flipped[:, 141:144] = seq[:, 135:138]
    # Idx 3 (107) <-> Idx 5 (300)
    flipped[:, 138:141] = seq[:, 144:147]
    flipped[:, 144:147] = seq[:, 138:141]
    # Idx 6 (61) <-> Idx 7 (291)
    flipped[:, 147:150] = seq[:, 150:153]
    flipped[:, 150:153] = seq[:, 147:150]
    
    # 3.6 Face Velocities Swap
    # Face velocities start at 168 + 126 = 294.
    # Idx 2 <-> Idx 4
    flipped[:, 300:303] = seq[:, 306:309]
    flipped[:, 306:309] = seq[:, 300:303]
    # Idx 3 <-> Idx 5
    flipped[:, 303:306] = seq[:, 309:312]
    flipped[:, 309:312] = seq[:, 303:306]
    # Idx 6 <-> Idx 7
    flipped[:, 312:315] = seq[:, 315:318]
    flipped[:, 315:318] = seq[:, 312:315]
    
    # 4. Pose Coordinates Swap (Nose=0, LSh=1, RSh=2, LElb=3, RElb=4)
    flipped[:, 156:159] = seq[:, 159:162]
    flipped[:, 159:162] = seq[:, 156:159]
    flipped[:, 162:165] = seq[:, 165:168]
    flipped[:, 165:168] = seq[:, 162:165]
    
    # 5. Pose Velocities Swap
    flipped[:, 321:324] = seq[:, 324:327]
    flipped[:, 324:327] = seq[:, 321:324]
    flipped[:, 327:330] = seq[:, 330:333]
    flipped[:, 330:333] = seq[:, 327:330]
    
    # 6. Negate X for all coordinates and velocities
    for i in range(3, 168, 3):
        flipped[:, i] = -flipped[:, i]
    for i in range(168, 333, 3):
        flipped[:, i] = -flipped[:, i]
        
    return flipped

# --- 1. PYTORCH DATASET SETUP ---
class SignLanguageDataset(Dataset):
    def __init__(self, sequences, labels, augment=False, classes=None):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.augment = augment
        self.classes = classes

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq = self.sequences[idx].clone()
        label = self.labels[idx]

        if self.augment:
            # Temporal Resampling (+/- 15%)
            if random.random() > 0.5:
                speed_factor = random.uniform(0.85, 1.15)
                num_frames = seq.shape[0]
                new_frames = max(10, int(num_frames * speed_factor))
                
                indices = np.linspace(0, num_frames - 1, new_frames).astype(int)
                resampled = seq[indices]
                
                if new_frames < 30:
                    pad = torch.zeros(30 - new_frames, seq.shape[1])
                    seq = torch.cat((resampled, pad), dim=0)
                else:
                    seq = resampled[:30]

            # Left-Right Mirroring
            if self.classes is not None:
                class_name = self.classes[label.item()]
                if class_name in FLIPPABLE_SIGNS and random.random() > 0.5:
                    seq = flip_sequence(seq)

            # Scale Jitter & Rotation
            if random.random() > 0.5:
                scale = random.uniform(0.9, 1.1)
                angle = random.uniform(-0.1, 0.1) # radians
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                
                # Apply to coordinates (indices 3 to 168)
                coords = seq[:, 3:168].view(30, -1, 3)
                x = coords[:, :, 0].clone()
                y = coords[:, :, 1].clone()
                
                coords[:, :, 0] = (x * cos_a - y * sin_a) * scale
                coords[:, :, 1] = (x * sin_a + y * cos_a) * scale
                seq[:, 3:168] = coords.view(30, -1)

                # Also rotate velocities
                vels = seq[:, 168:333].view(30, -1, 3)
                vx = vels[:, :, 0].clone()
                vy = vels[:, :, 1].clone()
                vels[:, :, 0] = (vx * cos_a - vy * sin_a) * scale
                vels[:, :, 1] = (vx * sin_a + vy * cos_a) * scale
                seq[:, 168:333] = vels.view(30, -1)

        return seq, label


# --- 2. DEEP LEARNING MODEL ARCHITECTURE (GRU) ---
class SignLanguageGRU(nn.Module):
    def __init__(self, input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=5):
        super(SignLanguageGRU, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.gru(x, h0)
        out = out[:, -1, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


# --- 3. DATASET LOADING AND PREPROCESSING ---
def load_dataset(dataset_dir="dataset"):
    X = []
    y = []
    groups = []
    signers = []
    
    classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    print(f"Detected target categories: {classes}")
    
    for label in classes:
        label_dir = os.path.join(dataset_dir, label)
        for filename in os.listdir(label_dir):
            if not filename.endswith(".txt"):
                continue
                
            # The filename serves as the session_id to prevent train/test leakage
            session_id = f"{label}_{filename}"
            
            # Extract signer from filename: session_<signerId>_<timestamp>.txt
            parts = filename.replace(".txt", "").split("_")
            if len(parts) >= 3 and parts[0] == "session":
                signer_id = parts[1]
            else:
                signer_id = "unknown"
            
            file_path = os.path.join(label_dir, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            for line in lines:
                line = line.strip()
                if not line: continue
                raw_features = [float(val) for val in line.split(",")]
                
                if len(raw_features) == 4560:
                    print(f"Error: Legacy 152-dim format detected in '{file_path}'. Please re-record dataset. Skipping...")
                    continue
                elif len(raw_features) == 30 * FEATURE_DIM:
                    sequence_matrix = np.array(raw_features).reshape(30, FEATURE_DIM)
                    X.append(sequence_matrix)
                    y.append(label)
                    groups.append(session_id)
                    signers.append(signer_id)
                else:
                    print(f"Skipping corrupted sequence line in '{file_path}' with dimension {len(raw_features)}.")

    return np.array(X), np.array(y), np.array(groups), classes, np.array(signers)


# --- 4. EXECUTION PIPELINE ---
def main():
    DATASET_DIR = "dataset"
    
    # Load dataset arrays
    X_raw, y_raw, groups, classes, signers = load_dataset(DATASET_DIR)
    
    if len(X_raw) == 0:
        print("Error: Dataset is empty! Record sequences across folders before running training.")
        return
        
    print(f"Successfully loaded {len(X_raw)} total sequences across {len(classes)} classes.")

    # Encode textual string labels to numerical class IDs
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_raw)
    np.save("classes.npy", encoder.classes_)

    # Split using GroupShuffleSplit to avoid session leakage (a session should not appear in both train and val)
    print("\n[+] Splitting data by session ID to prevent data leakage...")
    if len(np.unique(groups)) > 1:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X_raw, y_encoded, groups))
        X_train, X_test = X_raw[train_idx], X_raw[test_idx]
        y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    else:
        print("Warning: Only 1 session detected. Falling back to random split.")
        X_train, X_test, y_train, y_test = train_test_split(X_raw, y_encoded, test_size=0.2, random_state=42)

    # Initialize PyTorch DataLoaders (Augment only on Train)
    train_dataset = SignLanguageDataset(X_train, y_train, augment=True, classes=encoder.classes_)
    test_dataset = SignLanguageDataset(X_test, y_test, augment=False, classes=encoder.classes_)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training engine executing on device context: {device}")

    model = SignLanguageGRU(input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=len(classes)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Calculate class weights for imbalance
    unique_classes, counts = np.unique(y_train, return_counts=True)
    total_samples = len(y_train)
    num_classes = len(classes)
    
    class_weights = np.ones(num_classes, dtype=np.float32)
    for cls_idx, count in zip(unique_classes, counts):
        class_weights[cls_idx] = total_samples / (num_classes * count)
    
    max_weight, min_weight = np.max(class_weights), np.min(class_weights)
    if min_weight > 0 and (max_weight / min_weight) > 1.5:
        print(f"\n[+] Imbalanced classes detected (max/min ratio: {max_weight/min_weight:.2f}). Applying weighted loss.")
        weights_tensor = torch.tensor(class_weights).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    # --- 5. TRAINING LOOP ---
    epochs = 40
    best_val_acc = 0.0
    print("\nBeginning Model Optimization Training Loop...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for sequences, labels in train_loader:
            sequences, labels = sequences.to(device), labels.to(device)
            
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * sequences.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        epoch_loss = train_loss / total_train
        epoch_acc = (correct_train / total_train) * 100

        # --- VALIDATION EVALUATION ---
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences, labels = sequences.to(device), labels.to(device)
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * sequences.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_epoch_loss = val_loss / total_val
        val_epoch_acc = (correct_val / total_val) * 100

        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), "tsl_model.pth")
            print(f"Epoch [{epoch+1}/{epochs}] -> "
                  f"Train Acc: {epoch_acc:.2f}% | Val Acc: {val_epoch_acc:.2f}% (New Best! Checkpoint saved)")
        elif (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] -> "
                  f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% || "
                  f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.2f}%")

    print(f"\nTraining completed! Best Validation Accuracy: {best_val_acc:.2f}%. Model weights exported to 'tsl_model.pth'.")

if __name__ == "__main__":
    main()