# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import cv2
import mediapipe as mp
import time
import pyttsx3 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- INITIALIZE AUDIO ENGINE ---
engine = pyttsx3.init()
engine.setProperty('rate', 150) # Speaking speed

# --- SETUP THE DETECTOR ---
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

def get_finger_status(hand_landmarks):
    tips = [8, 12, 16, 20]
    status = []
    for tip in tips:
        if hand_landmarks[tip].y < hand_landmarks[tip-2].y:
            status.append(1)
        else:
            status.append(0)
    
    # Improved Thumb Logic
    thumb_tip = hand_landmarks[4]
    thumb_base = hand_landmarks[2]
    if abs(thumb_tip.x - hand_landmarks[5].x) > abs(thumb_base.x - hand_landmarks[5].x):
        status.append(1)
    else:
        status.append(0)
    return status

# --- SPRINT VARIABLES ---
cap = cv2.VideoCapture(0)
current_sentence = []
last_confirmed_gesture = ""
pending_gesture = ""
frame_counter = 0
REQUIRED_FRAMES = 15 # Stability: Must hold for 15 frames (~0.5 sec)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    h, w, _ = frame.shape

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect(mp_image)

    detected_now = "" # Reset for this frame

    if result.hand_landmarks:
        for hand_lms in result.hand_landmarks:
            # Draw Custom Landmarks
            for lm in hand_lms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 255), cv2.FILLED)

            # Gesture Recognition
            fingers = get_finger_status(hand_lms)
            total = sum(fingers)

            if total == 5: detected_now = "Asslema"
            elif fingers == [1, 0, 0, 0, 0]: detected_now = "Yaye"
            elif fingers == [0, 0, 0, 0, 1]: detected_now = "Behi"
            elif total == 0: # Fist to clear
                current_sentence = []
                last_confirmed_gesture = ""

    # --- STABILITY & CONFIRMATION SYSTEM ---
    if detected_now != "" and detected_now != last_confirmed_gesture:
        if detected_now == pending_gesture:
            frame_counter += 1
        else:
            pending_gesture = detected_now
            frame_counter = 0

        if frame_counter >= REQUIRED_FRAMES:
            current_sentence.append(detected_now)
            last_confirmed_gesture = detected_now
            # Speak the word out loud!
            engine.say(detected_now)
            engine.runAndWait()
            frame_counter = 0
    else:
        frame_counter = 0
        if detected_now == "":
             last_confirmed_gesture = "" # Allow repeating words after a break

    # --- MODERN UI OVERLAY ---
    # Dark bottom bar
    cv2.rectangle(frame, (0, h - 70), (w, h), (30, 30, 30), -1)
    
    # Sentence Text
    sentence_str = " ".join(current_sentence)
    cv2.putText(frame, f"LST: {sentence_str}", (20, h - 25), 
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 1)

    # Live Status Indicator
    cv2.circle(frame, (30, 30), 8, (0, 0, 255), -1)
    cv2.putText(frame, "LIVE LST ENGINE", (50, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow('Tunisian Sign Language Prototype', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()