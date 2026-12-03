# ASL Sign Language Translator

Real-time American Sign Language (ASL) fingerspelling translator that runs on a regular webcam.
Sign a letter, hold it steady, and it's typed on screen, so you can spell out words and sentences.

**Python · OpenCV · MediaPipe · scikit-learn · NumPy**

## Highlights

- **97.6% accuracy** on held-out test samples across all 26 letters
- Runs in real time on a laptop CPU, no GPU needed
- Works with **either hand**, at any distance from the camera
- **Record mode** lets you add samples of your own hands and retrain in about 10 seconds
- Smoothed predictions with a hold-to-type delay, so letters don't flicker or double-type

## How it works

```
Webcam frame → MediaPipe (21 hand landmarks) → normalize → neural network → smoothing → typed text
```

1. **Hand tracking.** MediaPipe Hands finds 21 3D landmarks (wrist, knuckles, fingertips) in each frame.
2. **Feature engineering** (`features.py`). Landmarks are re-centered on the wrist and scaled by palm size.
   The model sees the *shape* of the hand, not where it is in the frame or how close it is.
   Orientation is kept on purpose, because letters like **H/U** and **P/K** differ mainly in which way the hand points.
3. **Classifier** (`train.py`). A multilayer perceptron (256 → 128 hidden units) trained on 63 features (21 points × x, y, z).
   Training data is **augmented**: each sample is mirrored (left/right hand), randomly stretched (different camera aspect ratios),
   tilted ±12°, and given small amounts of noise.
4. **Real-time decoding** (`translator.py`). A majority vote over the last 7 frames removes flicker.
   A letter is typed only after it's held for 12 frames with ≥60% confidence.

## Results

Trained on 2,122 samples from the [ASLNow! fingerspelling dataset](https://huggingface.co/datasets/sid220/asl-now-fingerspelling)
(MIT license), with 80/20 stratified train/test split:

| Metric | Score |
| --- | --- |
| Overall accuracy | **97.6%** |
| Letters at 100% recall | 18 of 26 |
| Hardest letters | E, O (similar closed-hand shapes) |

## Getting started

```bash
git clone https://github.com/yakasiririthvik-a11y/asl-sign-language-translator.git
cd asl-sign-language-translator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python translator.py
```

A trained model (`model.joblib`) is included, so it runs right away.
To retrain from scratch:

```bash
python download_data.py   # downloads ~2,100 landmark samples
python train.py           # trains, prints a per-letter accuracy report, saves model.joblib
```

### Controls

| Key | Action |
| --- | --- |
| *Hold a sign* | Type that letter |
| *Drop your hand* | Lets you type the same letter twice in a row |
| `SPACE` / `BACKSPACE` | Add a space / delete |
| `C` | Clear text |
| `R` | Record mode: hold a letter key while signing to save samples, `ESC` to exit |
| `Q` / `ESC` | Quit |

## Project structure

```
translator.py       Live webcam app (prediction, smoothing, on-screen text, record mode)
train.py            Training, data augmentation and evaluation
features.py         Landmark normalization shared by training and inference
download_data.py    Fetches the dataset from Hugging Face (with rate-limit retries)
finger_counter.py   The original finger-counting hand tracker this project grew from
model.joblib        Pre-trained model
```

## Limitations and next steps

- **J and Z involve motion.** The model classifies single frames, so it only recognizes their final hand shape.
  A sequence model (LSTM or 1D CNN over ~30 frames) would handle them properly.
- **Fingerspelling only.** Full ASL words use motion, two hands and facial expressions.
- The test set comes from the same signers as the training set.
  Accuracy on completely new people is likely lower, which record mode helps with.

## License

MIT
