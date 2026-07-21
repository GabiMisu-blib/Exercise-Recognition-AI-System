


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
    Nose = X[:, 0 * 2: 0 * 2 + 2]
    Neck = X[:, 1 * 2: 1 * 2 + 2]
    RShoulder = X[:, 2 * 2: 2 * 2 + 2]
    RElbow = X[:, 3 * 2: 3 * 2 + 2]
    RWrist = X[:, 4 * 2: 4 * 2 + 2]
    LShoulder = X[:, 5 * 2: 5 * 2 + 2]
    LElbow = X[:, 6 * 2: 6 * 2 + 2]
    LWrist = X[:, 7 * 2: 7 * 2 + 2]
    RHip = X[:, 8 * 2: 8 * 2 + 2]
    RKnee = X[:, 9 * 2: 9 * 2 + 2]
    RAnkle = X[:, 10 * 2: 10 * 2 + 2]
    LHip = X[:, 11 * 2: 11 * 2 + 2]
    LKnee = X[:, 12 * 2: 12 * 2 + 2]
    LAnkle = X[:, 13 * 2: 13 * 2 + 2]
    REye = X[:, 14 * 2: 14 * 2 + 2]
    LEye = X[:, 15 * 2: 15 * 2 + 2]
    REar = X[:, 16 * 2: 16 * 2 + 2]
    LEar = X[:, 17 * 2: 17 * 2 + 2]

    length_Neck_LEar = euclidean_dist(Neck, LEar)
    length_Neck_REar = euclidean_dist(Neck, REar)
    length_Neck_LEye = euclidean_dist(Neck, LEye)
    length_Neck_REye = euclidean_dist(Neck, REye)
    length_Nose_LEar = euclidean_dist(Nose, LEar)
    length_Nose_REar = euclidean_dist(Nose, REar)
    length_Nose_LEye = euclidean_dist(Nose, LEye)
    length_Nose_REye = euclidean_dist(Nose, REye)
    length_head = np.maximum.reduce([
        length_Neck_LEar, length_Neck_REar, length_Neck_LEye, length_Neck_REye,
        length_Nose_LEar, length_Nose_REar, length_Nose_LEye, length_Nose_REye,
    ])

    length_Neck_LHip = euclidean_dist(Neck, LHip)
    length_Neck_RHip = euclidean_dist(Neck, RHip)
    length_torso = np.maximum(length_Neck_LHip, length_Neck_RHip)

    length_leg_right = euclidean_dist(RHip, RKnee) + euclidean_dist(RKnee, RAnkle)
    length_leg_left = euclidean_dist(LHip, LKnee) + euclidean_dist(LKnee, LAnkle)
    length_leg = np.maximum(length_leg_right, length_leg_left)

    length_body = length_head + length_torso + length_leg
    length_chk = (length_body > 0).astype(int)
    keypoints_chk = (X > 0).astype(int)
    chk = length_chk * keypoints_chk
    length_body[length_body == 0] = 1

    num_pts = (X[:, 0::2] > 0).sum(1).reshape(num_sample, 1)
    centr_x = X[:, 0::2].sum(1).reshape(num_sample, 1) / num_pts
    centr_y = X[:, 1::2].sum(1).reshape(num_sample, 1) / num_pts

    X_norm_x = (X[:, 0::2] - centr_x) / length_body
    X_norm_y = (X[:, 1::2] - centr_y) / length_body

    X_norm = np.column_stack((X_norm_x[:, :1], X_norm_y[:, :1]))
    for i in range(1, X.shape[1] // 2):
        X_norm = np.column_stack((X_norm, X_norm_x[:, i:i + 1], X_norm_y[:, i:i + 1]))
    X_norm = X_norm * chk
    return X_norm


LABELS = [
    "squats", "lunges", "bicep_curls", "situps", "pushups",
    "tricep_extensions", "dumbbell_rows", "jumping_jacks",
    "dumbbell_shoulder_press", "lateral_shoulder_raises",
]


class BaseClassifier:
    """Common: take 36 raw keypoints -> normalize -> (1,36) float32 array."""
    def _prepare(self, X):
        X_sample = np.array(X, dtype=np.float32).reshape(1, -1)
        X_sample_norm = norm_X(X_sample)
        return np.array(X_sample_norm[0], np.float32).reshape(1, 36)

    def predict(self, X) -> str:
        raise NotImplementedError

    def get_results(self) -> dict:
        return getattr(self, "results", {})


class TFLiteClassifier(BaseClassifier):
    """Neural network exported to TFLite (.tflite)."""
    def __init__(self, model_path):
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.results = {}

    def predict(self, X) -> str:
        input_data = self._prepare(X)
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]["index"])
        champ_idx = int(np.argmax(output_data))
        self.results = dict(zip(LABELS, output_data[0]))
        return LABELS[champ_idx]


class KerasClassifier(BaseClassifier):
    """Neural network kept as a Keras .h5 (no TFLite conversion needed)."""
    def __init__(self, model_path):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        self.results = {}

    def predict(self, X) -> str:
        input_data = self._prepare(X)
        output_data = self.model.predict(input_data, verbose=0)
        champ_idx = int(np.argmax(output_data))
        self.results = dict(zip(LABELS, output_data[0]))
        return LABELS[champ_idx]


class SklearnClassifier(BaseClassifier):
    """scikit-learn SVM or RandomForest loaded from a .joblib file."""
    def __init__(self, model_path):
        import joblib
        self.model = joblib.load(model_path)
        self.results = {}

    def predict(self, X) -> str:
        input_data = self._prepare(X)
        champ_idx = int(self.model.predict(input_data)[0])
        # Probabilities if the model supports them (RF always; SVM only if probability=True)
        if hasattr(self.model, "predict_proba"):
            try:
                proba = self.model.predict_proba(input_data)[0]
                # map by the model's class order
                self.results = {LABELS[c]: p for c, p in zip(self.model.classes_, proba)}
            except Exception:
                self.results = {}
        else:
            self.results = {}
        return LABELS[champ_idx]


def load_classifier(model_type, model_path):
    """
    model_type: 'nn' (tflite), 'keras' (.h5), 'svm' or 'rf' (.joblib)
    """
    model_type = model_type.lower()
    if model_type in ("nn", "tflite"):
        return TFLiteClassifier(model_path)
    elif model_type in ("keras", "h5"):
        return KerasClassifier(model_path)
    elif model_type in ("svm", "rf", "sklearn", "joblib"):
        return SklearnClassifier(model_path)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. Use 'nn', 'keras', 'svm', or 'rf'.")
