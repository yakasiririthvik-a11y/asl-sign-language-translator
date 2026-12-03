"""Turn 21 MediaPipe hand landmarks into a feature vector that doesn't
depend on where the hand is in the frame or how big it looks."""
import numpy as np

WRIST, MIDDLE_MCP = 0, 9


def landmarks_to_array(landmarks):
    """Accepts MediaPipe landmark objects or dicts with x/y/z -> (21, 3) array."""
    if isinstance(landmarks[0], dict):
        return np.array([[p["x"], p["y"], p["z"]] for p in landmarks], dtype=np.float32)
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)


def normalize(points):
    """(21, 3) points -> flat 63-value feature vector.

    1. Move the wrist to the origin (position no longer matters).
    2. Divide by the wrist-to-middle-knuckle length (hand size / distance
       from the camera no longer matters).
    Orientation is kept on purpose: some letters (H vs U, G, P vs K) differ
    mainly by which way the hand points.
    """
    pts = points - points[WRIST]
    scale = np.linalg.norm(pts[MIDDLE_MCP, :2])
    if scale < 1e-6:
        scale = 1.0
    return (pts / scale).flatten()


def mirror(points):
    """Flip a hand left<->right so the model works for either hand."""
    out = points.copy()
    out[:, 0] = -out[:, 0]
    return out
