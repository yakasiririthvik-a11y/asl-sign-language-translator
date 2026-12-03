"""Train the letter classifier on the downloaded dataset (plus any samples
you recorded yourself with translator.py) and save it to model.joblib."""
import glob
import json
import os

import joblib
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import landmarks_to_array, mirror, normalize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIRS = [os.path.join(HERE, "data", "aslnow"), os.path.join(HERE, "data", "mine")]
MODEL_PATH = os.path.join(HERE, "model.joblib")
rng = np.random.default_rng(0)


def load():
    raw, labels = [], []
    for d in DATA_DIRS:
        for path in glob.glob(os.path.join(d, "*", "*.json")):
            with open(path) as f:
                pts = json.load(f)
            if len(pts) != 21:
                continue
            raw.append(landmarks_to_array(pts))
            labels.append(os.path.basename(os.path.dirname(path)).upper())
    return raw, np.array(labels)


def augment(points, copies=4):
    """Make extra training samples: the mirrored hand (left/right), plus small
    random stretches and tilts so different cameras and angles still work."""
    out = []
    for base in (points, mirror(points)):
        out.append(base)
        for _ in range(copies):
            p = base - base[0]
            p[:, 0] *= rng.uniform(0.8, 1.25)   # camera aspect-ratio differences
            a = np.radians(rng.uniform(-12, 12))  # small wrist tilt
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            p[:, :2] = p[:, :2] @ rot.T
            p += rng.normal(0, 0.004, p.shape)  # landmark jitter
            out.append(p)
    return out


def featurize(raw, labels, aug):
    X, y = [], []
    for pts, lab in zip(raw, labels):
        for p in (augment(pts) if aug else [pts, mirror(pts)]):
            X.append(normalize(p))
            y.append(lab)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    raw, labels = load()
    if not raw:
        raise SystemExit("No data found. Run download_data.py first.")
    letters, counts = np.unique(labels, return_counts=True)
    print(f"{len(raw)} samples across {len(letters)} letters")
    print("  " + "  ".join(f"{l}:{c}" for l, c in zip(letters, counts)))

    idx_train, idx_test = train_test_split(
        np.arange(len(raw)), test_size=0.2, stratify=labels, random_state=0)
    X_train, y_train = featurize([raw[i] for i in idx_train], labels[idx_train], aug=True)
    X_test, y_test = featurize([raw[i] for i in idx_test], labels[idx_test], aug=False)

    def make_model():
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                          max_iter=200, random_state=0))

    model = make_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\nHeld-out accuracy: {accuracy_score(y_test, pred):.1%}\n")
    print(classification_report(y_test, pred, digits=2, zero_division=0))

    # Final model uses all the data.
    X_all, y_all = featurize(raw, labels, aug=True)
    final = make_model().fit(X_all, y_all)
    joblib.dump(final, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
