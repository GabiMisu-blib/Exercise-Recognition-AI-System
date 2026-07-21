import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import argparse
import os
import math

MODELS = {
    "nn":  "deepfit_classifier_v4.h5",
    "svm": "deepfit_svm.joblib",
    "rf":  "deepfit_random_forest.joblib",
}

WINDOW_NAME = "Rep Counter"

# Only these two are counted
ALLOWED_CLASSES = ["pushups", "squats"]

LABELS = [
    "squats", "lunges", "bicep_curls", "situps", "pushups",
    "tricep_extensions", "dumbbell_rows", "jumping_jacks",
    "dumbbell_shoulder_press", "lateral_shoulder_raises",
]

lm_dict = {
    0: 0, 1: 10, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15, 8: 24,
    9: 26, 10: 28, 11: 23, 12: 25, 13: 27, 14: 5, 15: 2, 16: 8, 17: 7,
}

# MediaPipe indices
RHIP, RKNEE, RANKLE = 24, 26, 28
LHIP, LKNEE, LANKLE = 23, 25, 27

#  Rep thresholds 
# Squats (knee angle)
SQUAT_STAND_ANGLE = 155   # "standing / up"
SQUAT_DOWN_ANGLE  = 100   # "down"
SQUAT_UP_CONFIRM  = 155   # confirm fully stood up
# Pushups (elbow / shoulder / hip angles)
PUSHUP_DOWN_ELBOW   = 90
PUSHUP_UP_ELBOW     = 160
PUSHUP_SHOULDER_MIN = 40
PUSHUP_HIP_MIN      = 160


# Normalization (same as training / detector)

def euclidean_dist(a, b):
    try:
        if a.shape[1] == 2 and a.shape == b.shape:
            bol_a = (a[:, 0] != 0).astype(int)
            bol_b = (b[:, 0] != 0).astype(int)
            dist = np.linalg.norm(a - b, axis=1)
            return (dist * bol_a * bol_b).reshape(a.shape[0], 1)
    except Exception:
        return 0


def norm_X(X):
    num_sample = X.shape[0]
    Nose = X[:, 0:2];   Neck = X[:, 2:4]
    RShoulder = X[:, 4:6]; RElbow = X[:, 6:8]; RWrist = X[:, 8:10]
    LShoulder = X[:, 10:12]; LElbow = X[:, 12:14]; LWrist = X[:, 14:16]
    RHip_ = X[:, 16:18]; RKnee_ = X[:, 18:20]; RAnkle_ = X[:, 20:22]
    LHip_ = X[:, 22:24]; LKnee_ = X[:, 24:26]; LAnkle_ = X[:, 26:28]
    REye = X[:, 28:30]; LEye = X[:, 30:32]; REar = X[:, 32:34]; LEar = X[:, 34:36]

    length_head = np.maximum.reduce([
        euclidean_dist(Neck, LEar), euclidean_dist(Neck, REar),
        euclidean_dist(Neck, LEye), euclidean_dist(Neck, REye),
        euclidean_dist(Nose, LEar), euclidean_dist(Nose, REar),
        euclidean_dist(Nose, LEye), euclidean_dist(Nose, REye),
    ])
    length_torso = np.maximum(euclidean_dist(Neck, LHip_), euclidean_dist(Neck, RHip_))
    length_leg = np.maximum(
        euclidean_dist(RHip_, RKnee_) + euclidean_dist(RKnee_, RAnkle_),
        euclidean_dist(LHip_, LKnee_) + euclidean_dist(LKnee_, LAnkle_),
    )
    length_body = length_head + length_torso + length_leg

    length_chk = (length_body > 0).astype(int)
    keypoints_chk = (X > 0).astype(int)
    chk = length_chk * keypoints_chk
    length_body[length_body == 0] = 1

    num_pts = (X[:, 0::2] > 0).sum(1).reshape(num_sample, 1)
    num_pts[num_pts == 0] = 1
    centr_x = X[:, 0::2].sum(1).reshape(num_sample, 1) / num_pts
    centr_y = X[:, 1::2].sum(1).reshape(num_sample, 1) / num_pts

    X_norm_x = (X[:, 0::2] - centr_x) / length_body
    X_norm_y = (X[:, 1::2] - centr_y) / length_body

    X_norm = np.column_stack((X_norm_x[:, :1], X_norm_y[:, :1]))
    for i in range(1, X.shape[1] // 2):
        X_norm = np.column_stack((X_norm, X_norm_x[:, i:i+1], X_norm_y[:, i:i+1]))
    return X_norm * chk


#  Classifier: NN (.h5) / SVM / RF (.joblib) 

class DeepFitClassifier:
    def __init__(self, model_type, model_path):
        self.model_type = model_type
        if model_type == "nn":
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
        elif model_type in ("svm", "rf"):
            import joblib
            self.model = joblib.load(model_path)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def predict(self, X) -> str:
        X_sample = np.array(X, dtype=np.float32).reshape(1, -1)
        X_norm = norm_X(X_sample)
        if self.model_type == "nn":
            probs = self.model.predict(X_norm, verbose=0)[0]
            return LABELS[int(np.argmax(probs))]
        else:
            idx = int(self.model.predict(X_norm)[0])
            return LABELS[idx]


#  Pose helpers 

def set_pose_parameters():
    mpPose = mp.solutions.pose
    return False, 1, True, False, True, 0.5, 0.5, mpPose


def get_position(img, results, draw=True):
    landmark_list = []
    if results.pose_landmarks:
        height, width, c = img.shape
        for id, landmark in enumerate(results.pose_landmarks.landmark):
            px, py = int(landmark.x * width), int(landmark.y * height)
            landmark_list.append([id, px, py])
            if draw:
                cv2.circle(img, (px, py), 5, (255, 0, 0), cv2.FILLED)
    return landmark_list


def draw_skeleton(img, results):
    if results.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            img, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)


def get_angle(img, landmark_list, p1, p2, p3, draw=False):
    x1, y1 = landmark_list[p1][1:]
    x2, y2 = landmark_list[p2][1:]
    x3, y3 = landmark_list[p3][1:]
    angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
    if angle < 0:
        angle += 360
        if angle > 180:
            angle = 360 - angle
    elif angle > 180:
        angle = 360 - angle
    if draw:
        cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.line(img, (x3, y3), (x2, y2), (255, 255, 255), 2)
    return angle


def convert_mediapipe_keypoints_for_model(lm_dict, landmark_list):
    inp = []
    for index in range(0, 36):
        if index < 18:
            inp.append(round(landmark_list[lm_dict[index]][1], 3))
        else:
            inp.append(round(landmark_list[lm_dict[index - 18]][2], 3))
    return inp


def _angle3(a, b, c):
    ang = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0]))
    ang = abs(ang)
    if ang > 180:
        ang = 360 - ang
    return ang


def correct_squat_lunge(workout_name, landmark_list):
    try:
        pts = {lm[0]: (lm[1], lm[2]) for lm in landmark_list}
        r_knee = _angle3(pts[RHIP], pts[RKNEE], pts[RANKLE])
        l_knee = _angle3(pts[LHIP], pts[LKNEE], pts[LANKLE])
    except (KeyError, IndexError):
        return workout_name

    symmetric = abs(r_knee - l_knee) < 25
    both_bent = r_knee < 150 and l_knee < 150   # clearly squatting down

    
    if workout_name == "lunges" and symmetric:
        return "squats"
    
    if symmetric and both_bent and workout_name != "pushups":
        return "squats"
    return workout_name


def set_smoothened_workout_name(frame_queue, clf, landmark_list):
    inp = convert_mediapipe_keypoints_for_model(lm_dict, landmark_list)
    workout_name = clf.predict(inp)
    workout_name = correct_squat_lunge(workout_name, landmark_list)
    if workout_name not in ALLOWED_CLASSES:
        workout_name = "unknown"
    frame_queue.append(workout_name)
    return max(set(frame_queue), key=frame_queue.count)


# Body angles + rep logic 

def set_body_angles(img, landmark_list):
    elbow_angle          = get_angle(img, landmark_list, 11, 13, 15)
    shoulder_angle       = get_angle(img, landmark_list, 13, 11, 23)
    hip_angle            = get_angle(img, landmark_list, 11, 23, 25)
    elbow_angle_right    = get_angle(img, landmark_list, 12, 14, 16)
    shoulder_angle_right = get_angle(img, landmark_list, 14, 12, 24)
    hip_angle_right      = get_angle(img, landmark_list, 12, 24, 26)
    knee_angle           = get_angle(img, landmark_list, 24, 26, 28)
    knee_angle_left      = get_angle(img, landmark_list, 23, 25, 27)
    return (elbow_angle, shoulder_angle, hip_angle, elbow_angle_right,
            shoulder_angle_right, hip_angle_right, knee_angle, knee_angle_left)


def set_percentage_bar(elbow_angle, knee_angle, knee_angle_left, workout_name):
    if workout_name == "pushups":
        pct = np.interp(elbow_angle, (PUSHUP_DOWN_ELBOW, PUSHUP_UP_ELBOW), (0, 100))
    elif workout_name == "squats":
        best_knee = min(knee_angle, knee_angle_left)
        pct = np.interp(best_knee, (SQUAT_DOWN_ANGLE, SQUAT_STAND_ANGLE), (0, 100))
    else:
        pct = 0
    return pct


def check_form(angles, workout_name):
    (elbow_angle, shoulder_angle, hip_angle, elbow_angle_right,
     shoulder_angle_right, hip_angle_right, knee_angle, knee_angle_left) = angles
    if workout_name == "pushups":
        if (elbow_angle > PUSHUP_UP_ELBOW and shoulder_angle > PUSHUP_SHOULDER_MIN and
            hip_angle > PUSHUP_HIP_MIN and elbow_angle_right > PUSHUP_UP_ELBOW and
            shoulder_angle_right > PUSHUP_SHOULDER_MIN and hip_angle_right > PUSHUP_HIP_MIN):
            return 1
    elif workout_name == "squats":
        if max(knee_angle, knee_angle_left) > SQUAT_STAND_ANGLE:
            return 1
    return 0


def run_rep_logic(state, angles, pct, workout_name):
    (elbow_angle, shoulder_angle, hip_angle, elbow_angle_right,
     shoulder_angle_right, hip_angle_right, knee_angle, knee_angle_left) = angles
    feedback = state["feedback"]

    if workout_name == "pushups" and state["form"] == 1:
        if pct == 0:
            if (elbow_angle <= PUSHUP_DOWN_ELBOW and hip_angle > PUSHUP_HIP_MIN and
                elbow_angle_right <= PUSHUP_DOWN_ELBOW and hip_angle_right > PUSHUP_HIP_MIN):
                feedback = "Go Up"
                if state["pushup_dir"] == 0:
                    state["pushup_count"] += 0.5
                    state["pushup_dir"] = 1
            else:
                feedback = "Bad Form"
        if pct == 100:
            if (elbow_angle > PUSHUP_UP_ELBOW and shoulder_angle > PUSHUP_SHOULDER_MIN and
                hip_angle > PUSHUP_HIP_MIN and elbow_angle_right > PUSHUP_UP_ELBOW and
                shoulder_angle_right > PUSHUP_SHOULDER_MIN and hip_angle_right > PUSHUP_HIP_MIN):
                feedback = "Go Down"
                if state["pushup_dir"] == 1:
                    state["pushup_count"] += 0.5
                    state["pushup_dir"] = 0
            else:
                feedback = "Bad Form"

    elif workout_name == "squats" and state["form"] == 1:
        best_knee_down = min(knee_angle, knee_angle_left)
        best_knee_up   = max(knee_angle, knee_angle_left)
        if pct == 0:
            if best_knee_down < SQUAT_DOWN_ANGLE:
                feedback = "Go Up"
                if state["squat_dir"] == 0:
                    state["squat_count"] += 0.5
                    state["squat_dir"] = 1
            else:
                feedback = "Go Lower"
        if pct == 100:
            if best_knee_up > SQUAT_UP_CONFIRM:
                feedback = "Go Down"
                if state["squat_dir"] == 1:
                    state["squat_count"] += 0.5
                    state["squat_dir"] = 0
            else:
                feedback = "Stand Taller"
    elif workout_name == "unknown":
        feedback = "Get into position"

    state["feedback"] = feedback
    return state


#  UI 

def draw_ui(img, model_type, workout_name, state, pct):
    h, w = img.shape[:2]

    # Top bar
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

    label = workout_name.upper() if workout_name != "unknown" else "NO EXERCISE"
    cv2.putText(img, f"Counter  [model: {model_type}]", (20, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(img, label, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)

    # Counts (top-right)
    cv2.putText(img, f"Push-ups: {int(state['pushup_count'])}", (w - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
    cv2.putText(img, f"Squats:   {int(state['squat_count'])}", (w - 260, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)

    # Feedback (just under the top bar)
    cv2.putText(img, "Feedback: " + state["feedback"], (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 220, 255), 2)

    # Progress bar (left side) when actively in an allowed exercise with good form
    if workout_name in ALLOWED_CLASSES:
        bx, by, bw, bh = 15, 140, 28, 320
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (50, 50, 50), -1)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (200, 200, 200), 2)
        fill_h = int(bh * pct / 100)
        cv2.rectangle(img, (bx, by + bh - fill_h), (bx + bw, by + bh), (0, 215, 255), -1)
        cv2.putText(img, f"{int(pct)}%", (bx - 5, by + bh + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)

    # Hints
    cv2.putText(img, "Q = Quit   R = Reset", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)


#  Main 

def parse_args():
    p = argparse.ArgumentParser(description="DeepFit pushup/squat rep counter")
    p.add_argument("--model", default="nn", choices=["nn", "svm", "rf"])
    p.add_argument("--path", default=None, help="Override the model file path")
    return p.parse_args()


def new_state():
    return {
        "pushup_count": 0, "squat_count": 0,
        "pushup_dir": 0, "squat_dir": 0,
        "form": 0, "feedback": "Get into position",
        "active_exercise": None,
    }


def main():
    args = parse_args()
    model_type = args.model
    model_path = args.path if args.path else MODELS[model_type]
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        return

    mode, complexity, sl, es, ss, dc, tc, mpPose = set_pose_parameters()
    pose = mpPose.Pose(mode, complexity, sl, es, ss, dc, tc)

    print(f"Loading {model_type} model: {model_path}")
    clf = DeepFitClassifier(model_type, model_path)

    cap = cv2.VideoCapture(0)
    frame_queue = deque(maxlen=20)
    state = new_state()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)
        cv2.moveWindow(WINDOW_NAME, 0, 0)
    except Exception:
        pass

    workout_name = "unknown"
    pct = 0

    while cap.isOpened():
        ret, img = cap.read()
        if not ret:
            break

        results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw_skeleton(img, results)
        landmark_list = get_position(img, results, draw=True)

        if len(landmark_list) != 0:
            workout_name = set_smoothened_workout_name(frame_queue, clf, landmark_list)
            angles = set_body_angles(img, landmark_list)
            pct = set_percentage_bar(angles[0], angles[6], angles[7], workout_name)

            
            if workout_name != state.get("active_exercise"):
                state["active_exercise"] = workout_name
                state["form"] = 0
            if check_form(angles, workout_name) == 1:
                state["form"] = 1

            state = run_rep_logic(state, angles, pct, workout_name)

        draw_ui(img, model_type, workout_name, state, pct)

        cv2.imshow(WINDOW_NAME, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        if key in (ord('r'), ord('R')):
            state = new_state()
            frame_queue.clear()
            print("Counters reset.")
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()