# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import cv2
import mediapipe as mp
import time
import pyttsx3
import threading
import queue
import os
import customtkinter as ctk
from PIL import Image, ImageTk
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from feature_utils import FeatureExtractor

# --- AUDIO ENGINE (BACKGROUND THREAD) ---
class AudioEngine:
    def __init__(self):
        self.speech_queue = queue.Queue()
        self.engine_thread = threading.Thread(target=self._run_engine, daemon=True)
        self.engine_thread.start()

    def _run_engine(self):
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        while True:
            text = self.speech_queue.get()
            if text is None:
                break
            engine.say(text)
            engine.runAndWait()
            self.speech_queue.task_done()

    def say(self, text):
        self.speech_queue.put(text)


# --- GESTURE DETECTOR (DATA CURATION MODE) ---
class SignLanguageDetector:
    def __init__(self):
        base_options = python.BaseOptions(model_asset_path='holistic_landmarker.task')
        options = vision.HolisticLandmarkerOptions(
            base_options=base_options,
            min_face_detection_confidence=0.5,
            min_face_suppression_threshold=0.5,
            min_face_landmarks_confidence=0.5,
            min_pose_detection_confidence=0.5,
            min_pose_suppression_threshold=0.5,
            min_pose_landmarks_confidence=0.5,
            min_hand_landmarks_confidence=0.5
        )
        self.detector = vision.HolisticLandmarker.create_from_options(options)

    def extract_landmarks(self, frame_rgb):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return self.detector.detect(mp_image)


# --- MODERN GUI APP ---
class ModernApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Tunisian Sign Language Translator - Data Curation Tool")
        self.geometry("1000x700")
        
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Dataset Configuration
        self.DATASET_DIR = "dataset"
        if not os.path.exists(self.DATASET_DIR):
            os.makedirs(self.DATASET_DIR)

        # Layout Setup
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # Main Container
        self.main_frame = ctk.CTkFrame(self, fg_color="#1e1e1e")
        self.main_frame.grid(row=0, column=0, sticky="nsew")
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=4) 
        self.main_frame.grid_columnconfigure(1, weight=1) 
        
        # --- VIDEO AREA ---
        self.video_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.video_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)
        
        self.video_label = ctk.CTkLabel(self.video_frame, text="Starting Camera...", font=ctk.CTkFont(size=20))
        self.video_label.grid(row=0, column=0, sticky="nsew")
        
        self.current_video_width = 800
        self.current_video_height = 600
        self.video_frame.bind("<Configure>", self.on_video_frame_resize)
        
        self.banner_frame = ctk.CTkFrame(self.video_frame, height=100, fg_color="#2b2b2b", corner_radius=15)
        self.banner_frame.grid(row=1, column=0, sticky="ew", pady=(20, 0))
        self.banner_frame.pack_propagate(False)
        
        self.feedback_label = ctk.CTkLabel(self.banner_frame, text="Ready to sample...", font=ctk.CTkFont(size=24, weight="bold", family="Helvetica"), text_color="#f1c40f")
        self.feedback_label.pack(expand=True)
        
        # --- SIDEBAR ---
        self.sidebar = ctk.CTkFrame(self.main_frame, width=300, corner_radius=15)
        self.sidebar.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.sidebar.grid_propagate(False)
        
        self.logo_label = ctk.CTkLabel(self.sidebar, text="Data Curation\nTool", font=ctk.CTkFont(size=28, weight="bold", family="Helvetica"))
        self.logo_label.pack(pady=(30, 20))
        
        self.status_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.status_frame.pack(pady=(0, 20))
        self.status_dot = ctk.CTkLabel(self.status_frame, text="●", text_color="#2ecc71", font=ctk.CTkFont(size=24))
        self.status_dot.pack(side="left", padx=5)
        self.status_text = ctk.CTkLabel(self.status_frame, text="Engine Active", font=ctk.CTkFont(size=14, weight="bold"))
        self.status_text.pack(side="left")
        
        # Target Label Input
        self.target_frame = ctk.CTkFrame(self.sidebar, corner_radius=10, fg_color="#2b2b2b")
        self.target_frame.pack(pady=20, padx=20, fill="x")
        ctk.CTkLabel(self.target_frame, text="TARGET LABEL", font=ctk.CTkFont(size=12, weight="bold"), text_color="gray").pack(pady=(15, 5))
        
        self.target_entry = ctk.CTkEntry(self.target_frame, font=ctk.CTkFont(size=20), placeholder_text="e.g. Asslema", justify="center")
        self.target_entry.pack(pady=(0, 15), padx=20, fill="x")
        
        # Signer ID Input
        self.signer_frame = ctk.CTkFrame(self.sidebar, corner_radius=10, fg_color="#2b2b2b")
        self.signer_frame.pack(pady=(0, 20), padx=20, fill="x")
        ctk.CTkLabel(self.signer_frame, text="SIGNER ID", font=ctk.CTkFont(size=12, weight="bold"), text_color="gray").pack(pady=(15, 5))
        
        self.signer_entry = ctk.CTkEntry(self.signer_frame, font=ctk.CTkFont(size=20), placeholder_text="e.g. self", justify="center")
        self.signer_entry.pack(pady=(0, 15), padx=20, fill="x")
        
        self.instruction_label = ctk.CTkLabel(self.sidebar, text="Type a label above and\npress 'x' to record sequence", font=ctk.CTkFont(size=14), text_color="lightgray")
        self.instruction_label.pack(pady=10)
        
        self.spacer = ctk.CTkLabel(self.sidebar, text="")
        self.spacer.pack(expand=True, fill="both")

        self.pause_btn = ctk.CTkButton(self.sidebar, text="Pause Camera", command=self.toggle_engine, fg_color="#e74c3c", hover_color="#c0392b", font=ctk.CTkFont(size=14, weight="bold"), height=40)
        self.pause_btn.pack(pady=(0, 30), padx=20, fill="x")
        
        # --- SYSTEM LOGIC ---
        self.cap = cv2.VideoCapture(0)
        self.detector = SignLanguageDetector()
        self.audio = AudioEngine()
        self.feature_extractor = FeatureExtractor()
        
        self.is_running = True
        self.latest_mp_result = None 
        
        self.session_id = str(int(time.time()))
        
        # Sequence Recording Buffer State
        self.is_recording_sequence = False
        self.active_recording_label = ""
        self.recorded_sequence_buffer = []
        
        # Hand Topology Mesh Setup
        self.HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
        ]
        
        # Key bindings
        self.bind('<x>', self.save_sample)
        self.bind('<x>', self.save_sample)
        
        self.update_frame()
        
    def on_video_frame_resize(self, event):
        if event.width > 10 and event.height > 10:
            self.current_video_width = event.width
            self.current_video_height = event.height - 100

    def toggle_engine(self):
        self.is_running = not self.is_running
        if self.is_running:
            self.pause_btn.configure(text="Pause Camera", fg_color="#e74c3c", hover_color="#c0392b")
            self.status_text.configure(text="Engine Active")
            self.status_dot.configure(text_color="#2ecc71")
        else:
            self.pause_btn.configure(text="Resume Camera", fg_color="#2ecc71", hover_color="#27ae60")
            self.status_text.configure(text="Paused")
            self.status_dot.configure(text_color="gray")

    def show_feedback(self, message, error=False):
        color = "#e74c3c" if error else "#2ecc71"
        self.feedback_label.configure(text=message, text_color=color)

    def save_sample(self, event=None):
        # Don't trigger recording if the user is typing in a text field
        focused = self.focus_get()
        if focused in (self.target_entry, self.signer_entry):
            return

        if self.is_recording_sequence:
            self.show_feedback("Already recording sequence...", error=True)
            return

        target_label = self.target_entry.get().strip()
        if not target_label:
            self.show_feedback("Please enter a target label first!", error=True)
            return
            
        label_dir = os.path.join(self.DATASET_DIR, target_label)
        if not os.path.exists(label_dir):
            os.makedirs(label_dir)
            
        # Safely freeze operational attributes on session initiation trigger
        self.is_recording_sequence = True
        self.active_recording_label = target_label
        self.recorded_sequence_buffer = []
        self.feature_extractor.reset()
        self.show_feedback(f"Recording {target_label} sequence...", error=False)
        self.audio.say("Recording")

    def process_and_save_sequence(self, current_vector, target_label):
        self.recorded_sequence_buffer.append(current_vector)
        frames_recorded = len(self.recorded_sequence_buffer)
        
        self.show_feedback(f"Recording {target_label}: Frame {frames_recorded}/30", error=False)
        
        if frames_recorded == 30:
            signer_id = self.signer_entry.get().strip()
            if not signer_id:
                signer_id = "self"
                
            label_dir = os.path.join(self.DATASET_DIR, target_label)
            file_path = os.path.join(label_dir, f"session_{signer_id}_{self.session_id}.txt")
            
            flattened_sequence = []
            for frame_vector in self.recorded_sequence_buffer:
                flattened_sequence.extend(frame_vector)
                
            with open(file_path, "a") as f:
                f.write(",".join(flattened_sequence) + "\n")
                
            self.is_recording_sequence = False
            self.recorded_sequence_buffer = []
            
            msg = f"Sequence saved to dataset/{target_label}/session_{signer_id}_{self.session_id}.txt"
            print(msg)
            self.show_feedback("Sequence saved successfully!", error=False)
            self.audio.say("Sequence saved")

    def update_frame(self):
        if self.is_running:
            success, frame = self.cap.read()
            if success:
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                self.latest_mp_result = self.detector.extract_landmarks(frame_rgb)
                
                if self.latest_mp_result:
                    # 1. Left Hand Drawing
                    if self.latest_mp_result.left_hand_landmarks and len(self.latest_mp_result.left_hand_landmarks) >= 21:
                        left_hand = self.latest_mp_result.left_hand_landmarks
                        for lm in left_hand:
                            cx, cy = int(lm.x * w), int(lm.y * h)
                            cv2.circle(frame_rgb, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                        for connection in self.HAND_CONNECTIONS:
                            start_point = (int(left_hand[connection[0]].x * w), int(left_hand[connection[0]].y * h))
                            end_point = (int(left_hand[connection[1]].x * w), int(left_hand[connection[1]].y * h))
                            cv2.line(frame_rgb, start_point, end_point, (0, 255, 0), 2)
                            
                    # 2. Right Hand Drawing
                    if self.latest_mp_result.right_hand_landmarks and len(self.latest_mp_result.right_hand_landmarks) >= 21:
                        right_hand = self.latest_mp_result.right_hand_landmarks
                        for lm in right_hand:
                            cx, cy = int(lm.x * w), int(lm.y * h)
                            cv2.circle(frame_rgb, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                        for connection in self.HAND_CONNECTIONS:
                            start_point = (int(right_hand[connection[0]].x * w), int(right_hand[connection[0]].y * h))
                            end_point = (int(right_hand[connection[1]].x * w), int(right_hand[connection[1]].y * h))
                            cv2.line(frame_rgb, start_point, end_point, (0, 255, 0), 2)
                        
                    # 3. Face Anchors Drawing
                    if self.latest_mp_result.face_landmarks:
                        face_lms = self.latest_mp_result.face_landmarks
                        anchor_ids = [1, 152, 70, 107, 336, 300, 61, 291]
                        for idx in anchor_ids:
                            if idx < len(face_lms):
                                lm = face_lms[idx]
                                cx, cy = int(lm.x * w), int(lm.y * h)
                                cv2.circle(frame_rgb, (cx, cy), 6, (255, 255, 0), cv2.FILLED)

                # Feed active sequence recording using the unified FeatureExtractor
                if self.is_recording_sequence:
                    current_vector = self.feature_extractor.process_frame(self.latest_mp_result)
                    formatted_vector = self.feature_extractor.format_for_save(current_vector)
                    self.process_and_save_sequence(formatted_vector, self.active_recording_label)

                # Render Frame Pipeline
                img = Image.fromarray(frame_rgb)
                widget_width = self.current_video_width
                widget_height = self.current_video_height
                
                if widget_width > 10 and widget_height > 10:
                    img_ratio = w / h
                    widget_ratio = widget_width / widget_height
                    if img_ratio > widget_ratio:
                        new_w = widget_width
                        new_h = int(widget_width / img_ratio)
                    else:
                        new_h = widget_height
                        new_w = int(widget_height * img_ratio)
                        
                    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                
                imgtk = ctk.CTkImage(light_image=img, size=img.size)
                self.video_label.configure(image=imgtk, text="")
                self.video_label.image = imgtk
        
        self.after(15, self.update_frame)
        
    def on_closing(self):
        self.cap.release()
        self.detector.detector.close()
        self.destroy()

if __name__ == "__main__":
    app = ModernApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()