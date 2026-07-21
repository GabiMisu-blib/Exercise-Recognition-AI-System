import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import argparse
import os

#   nn  -> Keras neural network (.h5)
#   svm -> scikit-learn SVM (.joblib)
#   rf  -> scikit-learn Random Forest (.joblib)

MODELS = {
    "nn":  "deepfit_classifier_v4.h5",
    "svm": "deepfit_svm.joblib",
    "rf":  "deepfit_random_forest.joblib",
}

WINDOW_NAME = "Exercise Detection"


lm_dict = {
  0:0 , 1:10, 2:12, 3:14, 4:16, 5:11, 6:13, 7:15, 8:24, 9:26, 10:28, 11:23, 12:25, 13:27, 14:5, 15:2, 16:8, 17:7,
}

# Label 
LABELS = [
    "squats", "lunges", "bicep_curls", "situps", "pushups",
    "tricep_extensions", "dumbbell_rows", "jumping_jacks",
    "dumbbell_shoulder_press", "lateral_shoulder_raises",
]


# MediaPipe landmark indices 
RHIP, RKNEE, RANKLE = 24, 26, 28
LHIP, LKNEE, LANKLE = 23, 25, 27


def _angle3(a, b, c):
    import math
    ang = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    )
    ang = abs(ang)
    if ang > 180:
        ang = 360 - ang
    return ang


def correct_squat_lunge(workout_name, landmark_list):

    if workout_name != "lunges":
        return workout_name
    try:
        pts = {lm[0]: (lm[1], lm[2]) for lm in landmark_list}
        r_knee = _angle3(pts[RHIP], pts[RKNEE], pts[RANKLE])
        l_knee = _angle3(pts[LHIP], pts[LKNEE], pts[LANKLE])
    except (KeyError, IndexError):
        return workout_name

    knee_diff = abs(r_knee - l_knee)
    both_bent = r_knee < 160 and l_knee < 160

    if both_bent and knee_diff < 25:
        return "squats"
    return workout_name


# Normalization 

def euclidean_dist(a, b):
    try:
        if a.shape[1] == 2 and a.shape == b.shape:
            bol_a = (a[:, 0] != 0).astype(int)
            bol_b = (b[:, 0] != 0).astype(int)
            dist = np.linalg.norm(a - b, axis=1)
            return (dist * bol_a * bol_b).reshape(a.shape[0], 1)
    except Exception:
        print("[Error]: Check dimension of input vector")
        return 0


def norm_X(X):
    num_sample = X.shape[0]
    Nose = X[:, 0*2:0*2+2];   Neck = X[:, 1*2:1*2+2]
    RShoulder = X[:, 2*2:2*2+2]; RElbow = X[:, 3*2:3*2+2]; RWrist = X[:, 4*2:4*2+2]
    LShoulder = X[:, 5*2:5*2+2]; LElbow = X[:, 6*2:6*2+2]; LWrist = X[:, 7*2:7*2+2]
    RHip = X[:, 8*2:8*2+2];   RKnee = X[:, 9*2:9*2+2];  RAnkle = X[:, 10*2:10*2+2]
    LHip = X[:, 11*2:11*2+2]; LKnee = X[:, 12*2:12*2+2]; LAnkle = X[:, 13*2:13*2+2]
    REye = X[:, 14*2:14*2+2]; LEye = X[:, 15*2:15*2+2]; REar = X[:, 16*2:16*2+2]; LEar = X[:, 17*2:17*2+2]

    length_head = np.maximum.reduce([
        euclidean_dist(Neck, LEar), euclidean_dist(Neck, REar),
        euclidean_dist(Neck, LEye), euclidean_dist(Neck, REye),
        euclidean_dist(Nose, LEar), euclidean_dist(Nose, REar),
        euclidean_dist(Nose, LEye), euclidean_dist(Nose, REye),
    ])
    length_torso = np.maximum(euclidean_dist(Neck, LHip), euclidean_dist(Neck, RHip))
    length_leg_right = euclidean_dist(RHip, RKnee) + euclidean_dist(RKnee, RAnkle)
    length_leg_left = euclidean_dist(LHip, LKnee) + euclidean_dist(LKnee, LAnkle)
    length_leg = np.maximum(length_leg_right, length_leg_left)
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


#Classifier: loads NN (.h5), SVM (.joblib) or RF (.joblib) 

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
            # scikit-learn SVM / RF -> predict returns the class index
            idx = int(self.model.predict(X_norm)[0])
            return LABELS[idx]


# Pose helper

def set_pose_parameters():
    mode = False
    complexity = 1
    smooth_landmarks = True
    enable_segmentation = False
    smooth_segmentation = True
    detectionCon = 0.5
    trackCon = 0.5
    mpPose = mp.solutions.pose
    return mode, complexity, smooth_landmarks, enable_segmentation, smooth_segmentation, detectionCon, trackCon, mpPose


def get_position(img, results, draw=True):
    landmark_list = []
    if results.pose_landmarks:
        height, width, c = img.shape
        for id, landmark in enumerate(results.pose_landmarks.landmark):
            landmark_pixel_x, landmark_pixel_y = int(landmark.x * width), int(landmark.y * height)
            landmark_list.append([id, landmark_pixel_x, landmark_pixel_y])
            if draw:
                # Original DeepFit checkpoint: a blue filled dot on each body landmark
                cv2.circle(img, (landmark_pixel_x, landmark_pixel_y), 5, (255, 0, 0), cv2.FILLED)
    return landmark_list


def convert_mediapipe_keypoints_for_model(lm_dict, landmark_list):
    inp = []
    for index in range(0, 36):
        if index < 18:
            inp.append(round(landmark_list[lm_dict[index]][1], 3))
        else:
            inp.append(round(landmark_list[lm_dict[index-18]][2], 3))
    return inp


def draw_skeleton(img, results):
    
    if results.pose_landmarks:
        mpDraw = mp.solutions.drawing_utils
        mpPose = mp.solutions.pose
        mpDraw.draw_landmarks(img, results.pose_landmarks, mpPose.POSE_CONNECTIONS)


def set_smoothened_workout_name(frame_queue, clf, landmark_list):
    inp = convert_mediapipe_keypoints_for_model(lm_dict, landmark_list)
    workout_name = clf.predict(inp)
    # Geometry correction: symmetric "lunges" are really squats
    workout_name = correct_squat_lunge(workout_name, landmark_list)
    frame_queue.append(workout_name)
    return max(set(frame_queue), key=frame_queue.count)


# Main 

def parse_args():
    p = argparse.ArgumentParser(description="DeepFit exercise detection")
    p.add_argument("--model", default="nn", choices=["nn", "svm", "rf"],
                   help="Which trained model to use (nn / svm / rf)")
    p.add_argument("--path", default=None,
                   help="Override the model file path (optional)")
    return p.parse_args()


def main():
    args = parse_args()
    model_type = args.model
    model_path = args.path if args.path else MODELS[model_type]
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        print(f"        Expected the {model_type} model here. Use --path to point elsewhere.")
        return

    mode, complexity, smooth_landmarks, enable_segmentation, smooth_segmentation, \
        detectionCon, trackCon, mpPose = set_pose_parameters()
    pose = mpPose.Pose(mode, complexity, smooth_landmarks,
                       enable_segmentation, smooth_segmentation,
                       detectionCon, trackCon)

    print(f"Loading {model_type} model: {model_path}")
    clf = DeepFitClassifier(model_type, model_path)

    cap = cv2.VideoCapture(0)          # webcam only
    frame_queue = deque(maxlen=20)   

    # Maximized window 
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_AUTOSIZE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)
        cv2.moveWindow(WINDOW_NAME, 0, 0)
    except Exception:
        pass

    while cap.isOpened():
        ret, img = cap.read()
        if not ret:
            break

        results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw_skeleton(img, results)
        landmark_list = get_position(img, results, draw=True)

        workout_name = "..."
        if len(landmark_list) != 0:
            workout_name = set_smoothened_workout_name(frame_queue, clf, landmark_list)

        # Simple interface 
        h, w = img.shape[:2]
        # Top info bar (semi-transparent so it stays light)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

        cv2.putText(img, f"Detection  [model: {model_type}]", (20, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        label = workout_name.replace("_", " ").upper()
        cv2.putText(img, label, (20, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)

        # Quit hint (bottom-left)
        cv2.putText(img, "Press Q to quit", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

        cv2.imshow(WINDOW_NAME, img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        # Stop if the window is closed via the OS
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()