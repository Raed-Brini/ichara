# Ichara - Tunisian Sign Language recognition. Copyright (C) 2026 Raed Brini.
# Licensed under the GNU AGPL-3.0: see LICENSE. Keep this notice in any copy or modified version.
import numpy as np

# Dimension Constants
FRAMES_PER_SEQUENCE = 30
BASE_FEATURE_DIM = 168 # 3 status (LHand, RHand, Pose) + 63 LHand + 63 RHand + 24 Face + 15 Pose
VELOCITY_DIM = 165 # 63 LHand + 63 RHand + 24 Face + 15 Pose (Status has no velocity)
FEATURE_DIM = BASE_FEATURE_DIM + VELOCITY_DIM # 333

# Pose indices
NOSE_IDX = 0
L_SHOULDER_IDX = 11
R_SHOULDER_IDX = 12
L_ELBOW_IDX = 13
R_ELBOW_IDX = 14
POSE_LANDMARK_INDICES = [NOSE_IDX, L_SHOULDER_IDX, R_SHOULDER_IDX, L_ELBOW_IDX, R_ELBOW_IDX]

# Face anchors
FACE_ANCHOR_IDS = [1, 152, 70, 107, 336, 300, 61, 291]


def get_pose_anchor_and_scale(pose_landmarks):
    """
    Extracts the anchor (translation offset) and scale factor from pose landmarks.
    """
    anchor = np.array([0.0, 0.0, 0.0])
    scale = 0.5
    valid = False

    if pose_landmarks and len(pose_landmarks) > max(L_SHOULDER_IDX, R_SHOULDER_IDX):
        l_shoulder = pose_landmarks[L_SHOULDER_IDX]
        r_shoulder = pose_landmarks[R_SHOULDER_IDX]
        nose = pose_landmarks[NOSE_IDX]
        
        # Visibility check: Assuming standard mp.solutions or tasks landmarks have 'visibility' or 'presence'
        # If not available, we assume they are valid if the array has them.
        l_vis = getattr(l_shoulder, 'visibility', 1.0)
        r_vis = getattr(r_shoulder, 'visibility', 1.0)
        n_vis = getattr(nose, 'visibility', 1.0)
        
        if l_vis > 0.5 and r_vis > 0.5:
            anchor = np.array([(l_shoulder.x + r_shoulder.x)/2, 
                               (l_shoulder.y + r_shoulder.y)/2, 
                               (l_shoulder.z + r_shoulder.z)/2])
            dist = np.sqrt((l_shoulder.x - r_shoulder.x)**2 + 
                           (l_shoulder.y - r_shoulder.y)**2 + 
                           (l_shoulder.z - r_shoulder.z)**2)
            scale = dist if dist > 0.01 else 1.0
            valid = True
        elif n_vis > 0.5:
            anchor = np.array([nose.x, nose.y, nose.z])
            scale = 0.5
            valid = True

    return anchor, scale, valid

def normalize_landmarks(coords, anchor, scale):
    """
    Normalizes a flat list of coordinates based on anchor and scale.
    """
    if len(coords) == 0:
        return []

    coords_np = np.array(coords).reshape(-1, 3)
    normalized = (coords_np - anchor) / scale
    return normalized.flatten().tolist()


class FeatureExtractor:
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.last_valid_left_hand = [0.0] * 63
        self.last_valid_right_hand = [0.0] * 63
        self.last_valid_pose = [0.0] * 15
        self.prev_coords = None # Store the 165 coordinate vector of previous frame
        self.last_valid_anchor = np.array([0.0, 0.0, 0.0])
        self.last_valid_scale = 0.5

    def process_frame(self, result):
        """
        Parses MediaPipe result into a normalized, velocity-augmented 333-dim vector.
        """
        # --- 1. Raw Extraction ---
        left_status = [0.0]
        right_status = [0.0]
        pose_status = [0.0]
        
        raw_left = self.last_valid_left_hand
        raw_right = self.last_valid_right_hand
        raw_pose = self.last_valid_pose
        raw_face = [0.0] * 24
        
        # Pose
        if hasattr(result, 'pose_landmarks') and result.pose_landmarks:
            pose_lms = result.pose_landmarks
            if hasattr(pose_lms, 'landmark'):
                pose_lms = pose_lms.landmark
            elif isinstance(pose_lms, list) and len(pose_lms) > 0 and isinstance(pose_lms[0], list):
                pose_lms = pose_lms[0]

            if len(pose_lms) > max(POSE_LANDMARK_INDICES):
                pose_status = [1.0]
                vec = []
                for idx in POSE_LANDMARK_INDICES:
                    lm = pose_lms[idx]
                    vec.extend([lm.x, lm.y, lm.z])
                self.last_valid_pose = vec
                raw_pose = vec

        # Left Hand
        if hasattr(result, 'left_hand_landmarks') and result.left_hand_landmarks:
            lhand_lms = result.left_hand_landmarks
            if hasattr(lhand_lms, 'landmark'): lhand_lms = lhand_lms.landmark
            elif isinstance(lhand_lms, list) and len(lhand_lms) > 0 and isinstance(lhand_lms[0], list): lhand_lms = lhand_lms[0]

            left_status = [1.0]
            vec = []
            for lm in lhand_lms:
                vec.extend([lm.x, lm.y, lm.z])
            self.last_valid_left_hand = vec
            raw_left = vec

        # Right Hand
        if hasattr(result, 'right_hand_landmarks') and result.right_hand_landmarks:
            rhand_lms = result.right_hand_landmarks
            if hasattr(rhand_lms, 'landmark'): rhand_lms = rhand_lms.landmark
            elif isinstance(rhand_lms, list) and len(rhand_lms) > 0 and isinstance(rhand_lms[0], list): rhand_lms = rhand_lms[0]

            right_status = [1.0]
            vec = []
            for lm in rhand_lms:
                vec.extend([lm.x, lm.y, lm.z])
            self.last_valid_right_hand = vec
            raw_right = vec

        # Face
        if hasattr(result, 'face_landmarks') and result.face_landmarks:
            face_lms = result.face_landmarks
            if hasattr(face_lms, 'landmark'): face_lms = face_lms.landmark
            elif isinstance(face_lms, list) and len(face_lms) > 0 and isinstance(face_lms[0], list): face_lms = face_lms[0]
            
            vec = []
            for idx in FACE_ANCHOR_IDS:
                if idx < len(face_lms):
                    lm = face_lms[idx]
                    vec.extend([lm.x, lm.y, lm.z])
                else:
                    vec.extend([0.0, 0.0, 0.0])
            raw_face = vec

        # --- 2. Normalization ---
        pose_ref = None
        if hasattr(result, 'pose_landmarks') and result.pose_landmarks:
             pose_ref = result.pose_landmarks
             if hasattr(pose_ref, 'landmark'): pose_ref = pose_ref.landmark
             elif isinstance(pose_ref, list) and len(pose_ref) > 0 and isinstance(pose_ref[0], list): pose_ref = pose_ref[0]

        anchor, scale, valid = get_pose_anchor_and_scale(pose_ref)
        if valid:
            self.last_valid_anchor = anchor
            self.last_valid_scale = scale
        else:
            anchor = self.last_valid_anchor
            scale = self.last_valid_scale

        norm_left = normalize_landmarks(raw_left, anchor, scale)
        norm_right = normalize_landmarks(raw_right, anchor, scale)
        norm_face = normalize_landmarks(raw_face, anchor, scale)
        norm_pose = normalize_landmarks(raw_pose, anchor, scale)

        current_coords = norm_left + norm_right + norm_face + norm_pose
        
        # --- 3. Velocity Calculation ---
        if self.prev_coords is None:
            velocity = [0.0] * VELOCITY_DIM
        else:
            velocity = (np.array(current_coords) - np.array(self.prev_coords)).tolist()
        
        self.prev_coords = current_coords

        final_vector = left_status + right_status + pose_status + current_coords + velocity

        if len(final_vector) != FEATURE_DIM:
            raise ValueError(f"Feature dimension mismatch. Expected {FEATURE_DIM}, got {len(final_vector)}")

        return final_vector

    def format_for_save(self, final_vector):
        return [str(round(v, 6)) for v in final_vector]
