# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import cv2
import numpy as np
import torch
import torch.nn as nn
import os
import pyttsx3
from collections import deque 
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from feature_utils import FeatureExtractor, FEATURE_DIM
from train_model import SignLanguageGRU


# --- 2. LIVE INTERFACE ENGINE ---
def run_live_translator():
    # Load vocabulary maps
    if not os.path.exists("classes.npy") or not os.path.exists("tsl_model.pth"):
        print("Error: Missing 'classes.npy' or 'tsl_model.pth'. Run train_model.py first!")
        return
        
    classes = np.load("classes.npy", allow_pickle=True)
    num_classes = len(classes)
    print(f"[+] Loaded translation categories: {classes}")

    # Audio Engine Setup
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)

    # Hardware Optimization Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLanguageGRU(input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load("tsl_model.pth", map_location=device))
    model.eval() # Set model to Evaluation Mode (Locks Dropout/Batch Normalization)
    print(f"[+] Model loaded successfully onto: {device}")

    # MediaPipe Holistic Vision Core Setup
    base_options = python.BaseOptions(model_asset_path='holistic_landmarker.task')
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5
    )
    detector = vision.HolisticLandmarker.create_from_options(options)

    # Sliding Window Memory Queue (Always holds the most recent 30 tracking frames)
    sequence_window = deque(maxlen=30)
    
    # Unified Feature Extractor
    feature_extractor = FeatureExtractor()

    # Stability Debouncing Variables
    last_spoken_prediction = ""
    
    # Read tunable threshold from config if it exists
    prediction_confidence_threshold = 0.50
    import json
    if os.path.exists("config.json"):
        try:
            with open("config.json", "r") as f:
                cfg = json.load(f)
                prediction_confidence_threshold = cfg.get("confidence_threshold", 0.50)
        except:
            pass

    cap = cv2.VideoCapture(0)
    print("\n[+] Live translation channel active. Perform gestures in view...")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Extract Current Tracking Frame
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_image)

        # Construct flat 333-dimensional token float array using unified FeatureExtractor
        frame_vector_raw = feature_extractor.process_frame(result)
        frame_vector = np.array(frame_vector_raw, dtype=np.float32)
        
        # Append to sliding window temporal stream
        sequence_window.append(frame_vector)

        # Execute translation inference once window is filled with 30 consecutive steps
        current_prediction = "Waiting..."
        confidence_text = "0.0%"
        
        if len(sequence_window) == 30:
            # 1. Transform sliding window list to a flat numpy array first (highly optimized)
            input_array = np.array([list(sequence_window)], dtype=np.float32)
            
            # 2. Convert to PyTorch Tensor and instantly cast it to your GPU memory space
            input_tensor = torch.from_numpy(input_array).to(device)
            
            with torch.no_grad():
                # Execution happens completely on GPU cores
                output = model(input_tensor)
                
                probabilities = torch.softmax(output, dim=1)
                max_prob, predicted_class_idx = torch.max(probabilities, 1)
                
                confidence = max_prob.item()
                predicted_label = classes[predicted_class_idx.item()]
                
                confidence_text = f"{confidence * 100:.1f}%"
                
                if confidence >= prediction_confidence_threshold:
                    current_prediction = predicted_label
                    
                    if current_prediction != last_spoken_prediction:
                        print(f"[➔] Translated: {current_prediction} ({confidence_text})")
                        engine.say(current_prediction)
                        engine.runAndWait()
                        last_spoken_prediction = current_prediction
                else:
                    current_prediction = "Analyzing..."

        # --- UI DISPLAY OVERLAY ---
        cv2.rectangle(frame, (0, h - 80), (w, h), (20, 20, 20), -1)
        cv2.putText(frame, f"TRANSLATION: {current_prediction.upper()}", (20, h - 30), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"CONFIDENCE: {confidence_text}", (w - 260, h - 30), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 0), 1)

        cv2.imshow("Tunisian Sign Language - Real-Time Translation Channel", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == "__main__":
    run_live_translator()