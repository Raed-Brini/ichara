# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import numpy as np
import cv2
import os
import time
import glob

def replay_recorded_sequence(label, session_filename=None, sample_index=0):
    label_dir = os.path.join("dataset", label)
    if not os.path.exists(label_dir):
        print(f"Error: Label directory not found at {label_dir}")
        return

    if session_filename:
        file_path = os.path.join(label_dir, session_filename)
    else:
        txt_files = glob.glob(os.path.join(label_dir, "*.txt"))
        if not txt_files:
            print(f"Error: No data files found for label '{label}' in {label_dir}")
            return
        # Automatically pick the newest session file if none specified
        file_path = sorted(txt_files)[-1]

    if not os.path.exists(file_path):
        print(f"Error: Data file not found at {file_path}")
        return
        
    print(f"Reading from session file: {file_path}")

    # Load all lines (each line is one 30-frame sequence)
    with open(file_path, "r") as f:
        lines = f.readlines()

    if not lines or sample_index >= len(lines):
        print(f"Error: Sample index {sample_index} not available. Total samples: {len(lines)}")
        return

    # Parse the chosen line into a float array
    raw_data = np.array([float(x) for x in lines[sample_index].strip().split(",")])
    
    # Each frame has exactly 333 elements. 30 frames * 333 = 9990 elements total.
    expected_elements = 30 * 333
    if len(raw_data) == 4560:
        print("Error: Old 152-dim dataset format detected! This pipeline now requires the updated 333-dim features. Please re-record your dataset using the updated app.py.")
        return
    elif len(raw_data) != expected_elements:
        print(f"Data corruption warning! Expected {expected_elements} values, but found {len(raw_data)}")
        return

    # Reshape back to (30 frames, 333 features)
    sequence = raw_data.reshape(30, 333)
    print(f"\n--- Playing back '{label}' (Sample #{sample_index}) ---")

    # Define standard MediaPipe hand topology lines for rendering
    hand_connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
    ]

    # Create a window for playback animation
    window_name = f"Dataset Verifier - Replaying: {label}"
    cv2.namedWindow(window_name)

    # Loop through the 30 frames to animate them
    for frame_idx, frame_data in enumerate(sequence):
        # 1. Create a blank dark canvas (800x600 resolution matching your camera setup)
        canvas = np.zeros((600, 800, 3), dtype=np.uint8)
        
        # 2. Extract feature segments based on new 333-dimensional layout
        left_status = frame_data[0]
        right_status = frame_data[1]
        pose_status = frame_data[2]
        
        # Coordinates
        left_hand = frame_data[3:66].reshape(21, 3)
        right_hand = frame_data[66:129].reshape(21, 3)
        face_anchors = frame_data[129:153].reshape(8, 3)
        pose_anchors = frame_data[153:168].reshape(5, 3)

        # 3. Draw Left Hand if status is tracked (or forward-filled)
        hand_color = (0, 255, 0) if left_status == 1.0 else (0, 140, 255)
        for pt in left_hand:
            # Scale and translate normalized coordinates to center of 800x600 screen
            cx, cy = int(pt[0] * 300 + 400), int(pt[1] * 300 + 300)
            if 0 <= cx < 800 and 0 <= cy < 600:
                cv2.circle(canvas, (cx, cy), 4, (255, 0, 255), -1)
        for edge in hand_connections:
            pt1 = left_hand[edge[0]]
            pt2 = left_hand[edge[1]]
            c1 = (int(pt1[0] * 300 + 400), int(pt1[1] * 300 + 300))
            c2 = (int(pt2[0] * 300 + 400), int(pt2[1] * 300 + 300))
            if 0 <= c1[0] < 800 and 0 <= c2[0] < 800:
                cv2.line(canvas, c1, c2, hand_color, 2)

        # 4. Draw Right Hand
        hand_color = (0, 255, 0) if right_status == 1.0 else (0, 140, 255)
        for pt in right_hand:
            cx, cy = int(pt[0] * 300 + 400), int(pt[1] * 300 + 300)
            if 0 <= cx < 800 and 0 <= cy < 600:
                cv2.circle(canvas, (cx, cy), 4, (255, 0, 255), -1)
        for edge in hand_connections:
            pt1 = right_hand[edge[0]]
            pt2 = right_hand[edge[1]]
            c1 = (int(pt1[0] * 300 + 400), int(pt1[1] * 300 + 300))
            c2 = (int(pt2[0] * 300 + 400), int(pt2[1] * 300 + 300))
            if 0 <= c1[0] < 800 and 0 <= c2[0] < 800:
                cv2.line(canvas, c1, c2, hand_color, 2)

        # 5. Draw Facial Tracking Anchors
        for pt in face_anchors:
            cx, cy = int(pt[0] * 300 + 400), int(pt[1] * 300 + 300)
            if 0 <= cx < 800 and 0 <= cy < 600:
                cv2.circle(canvas, (cx, cy), 5, (255, 255, 0), -1)
                
        # 6. Draw Pose Anchors
        for pt in pose_anchors:
            cx, cy = int(pt[0] * 300 + 400), int(pt[1] * 300 + 300)
            if 0 <= cx < 800 and 0 <= cy < 600:
                cv2.circle(canvas, (cx, cy), 6, (0, 0, 255), -1)

        # Overlay status text details
        cv2.putText(canvas, f"Label: {label} | Sample #{sample_index}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(canvas, f"Frame: {frame_idx + 1}/30", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(canvas, f"L-Hand Tracked: {left_status == 1.0} | R-Hand Tracked: {right_status == 1.0}", 
                    (20, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(window_name, canvas)
        
        # Control playback frame rate (roughly 33ms per frame = 30 FPS playback speed)
        if cv2.waitKey(33) & 0xFF == ord('q'):
            break

    cv2.destroyWindow(window_name)
    print("Playback sequence completed.")

if __name__ == "__main__":
    # --- RUN THE TEST HERE ---
    # Replace '3aoud' with whatever folder name you used to record your signs.
    # Set sample_index to 0 to test the first recorded sample, 1 for the second, etc.
    # Optionally specify session_filename (e.g., "session_12345.txt"). If None, it picks the newest one.
    replay_recorded_sequence(label="asslemax", session_filename=None, sample_index=9)