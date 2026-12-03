"""Live ASL fingerspelling translator.

Built on the 21-point MediaPipe hand tracker: each frame the hand's landmarks
go through the trained model, and a letter is typed once you hold it steady.

Keys (translate mode):
  SPACE      add a space            BACKSPACE  delete last character
  C          clear the text         R          switch to record mode
  Q / ESC    quit
Keys (record mode, to teach it your own hands):
  hold A-Z   save samples of the sign you're showing as that letter
  ESC        back to translate mode (then run train.py again)
"""
import json
import os
import time
import uuid
from collections import deque, Counter

import cv2
import joblib
import mediapipe as mp
import numpy as np

from features import landmarks_to_array, normalize

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
MY_DATA = os.path.join(HERE, "data", "mine")

CONFIDENCE = 0.60   # ignore predictions less sure than this
HOLD_FRAMES = 12    # frames a letter must be held before it's typed
SMOOTHING = 7       # frames of majority-vote smoothing

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def draw_text(img, text, org, scale=1.0, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def save_sample(letter, landmarks):
    folder = os.path.join(MY_DATA, letter)
    os.makedirs(folder, exist_ok=True)
    pts = [{"x": p.x, "y": p.y, "z": p.z} for p in landmarks]
    with open(os.path.join(folder, f"{uuid.uuid4()}.json"), "w") as f:
        json.dump(pts, f)
    return len(os.listdir(folder))


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("No model found. Run train.py first.")
    model = joblib.load(MODEL_PATH)

    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Couldn't open the webcam. On macOS, allow camera access for "
                         "your terminal app in System Settings > Privacy & Security > Camera.")

    recent = deque(maxlen=SMOOTHING)
    text = ""
    stable_letter, stable_count, last_typed = None, 0, None
    record_mode, record_msg, record_msg_time = False, "", 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to capture image")
            break
        frame = cv2.flip(frame, 1)  # selfie view, same as the original tracker
        h, w = frame.shape[:2]
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        letter, conf, landmarks = None, 0.0, None
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            landmarks = hand.landmark
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            feats = normalize(landmarks_to_array(landmarks)).reshape(1, -1)
            probs = model.predict_proba(feats)[0]
            best = int(np.argmax(probs))
            if probs[best] >= CONFIDENCE:
                recent.append(model.classes_[best])
            else:
                recent.append(None)
            conf = float(probs[best])
            letter = Counter(recent).most_common(1)[0][0]
        else:
            recent.clear()
            last_typed = None  # dropping your hand lets you repeat a letter

        # Type a letter once it has been held steady.
        if not record_mode:
            if letter is not None and letter == stable_letter:
                stable_count += 1
            else:
                stable_letter, stable_count = letter, 1 if letter else 0
            if letter and stable_count == HOLD_FRAMES and letter != last_typed:
                text += letter
                last_typed = letter

        # --- drawing ---
        if record_mode:
            cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 180), -1)
            draw_text(frame, "RECORD MODE: hold a letter key while signing it  (ESC = done)",
                      (12, 33), 0.65)
            if time.time() - record_msg_time < 1.0:
                draw_text(frame, record_msg, (20, 100), 1.0, (0, 255, 255))
        else:
            shown = letter or "-"
            draw_text(frame, shown, (24, 90), 2.6, (0, 255, 0), 5)
            if letter:
                draw_text(frame, f"{conf:.0%}", (24, 125), 0.7)
                bar = int(min(stable_count / HOLD_FRAMES, 1.0) * 120)
                cv2.rectangle(frame, (24, 140), (144, 152), (80, 80, 80), -1)
                cv2.rectangle(frame, (24, 140), (24 + bar, 152), (0, 255, 0), -1)

        cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
        draw_text(frame, (text[-40:] or "Hold a sign steady to type it") + "_", (16, h - 20), 1.0)
        draw_text(frame, "SPACE  BKSP  C=clear  R=record  Q=quit", (w - 430, h - 70), 0.55, (200, 200, 200), 1)
        cv2.imshow("Sign Language Translator", frame)

        # --- keys ---
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            continue
        if record_mode:
            if key == 27:
                record_mode = False
                print("Recorded samples are in data/mine. Run train.py to retrain with them.")
            elif chr(key).isalpha() and landmarks is not None:
                L = chr(key).upper()
                n = save_sample(L, landmarks)
                record_msg, record_msg_time = f"Saved {L}  ({n} of yours)", time.time()
            elif chr(key).isalpha():
                record_msg, record_msg_time = "No hand detected", time.time()
        else:
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                text += " "
            elif key in (8, 127):
                text = text[:-1]
            elif key == ord("c"):
                text = ""
            elif key == ord("r"):
                record_mode = True

    cap.release()
    cv2.destroyAllWindows()
    if text.strip():
        print("Final text:", text)


if __name__ == "__main__":
    main()
