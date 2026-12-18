# Ichara · إشارة — Tunisian Sign Language recognition

**Ichara** teaches an ordinary webcam to read Tunisian Sign Language (LST) and speak it aloud.
It is also the start of the first open dataset of Tunisian signs, to be built together with the Deaf community.

**Website:** https://raed-brini.github.io/ichara/ (English, French, Arabic)

![A 3D person signing "Asslema" (hello), posed from a real recording](docs/media/person_asslema.webp)

*A real recording of the sign "Asslema" (hello), retargeted onto a 3D person in Blender. Only the landmark numbers are stored, never video.*

## How it works

```
Webcam → MediaPipe Holistic → 333 numbers per frame → 30-frame window → GRU → confidence ≥ 0.5 → speech
```

Each frame becomes 333 numbers: both hands (21 points each), 8 face anchors, shoulders and elbows,
all measured from the middle of the shoulders and divided by shoulder width, plus tracking flags and
frame-to-frame velocity. A small two-layer GRU reads one second (30 frames) and picks the sign.

## Repository

| Path | What it is |
|---|---|
| `app.py` | Recording tool: type a sign and a signer ID, press **x**, 30 frames are saved as one line |
| `feature_utils.py` | The 333-number representation, shared by every other program |
| `train_model.py` | Trains the GRU with a session-grouped split and augmentation |
| `evaluate.py` | Confusion matrix, per-signer accuracy, confidence-threshold analysis |
| `live_translator.py` | Live recognition with text-to-speech |
| `verify_dataset.py` | Replays any recording as a moving skeleton to check its quality |
| `first test.py` | The first, rule-based prototype |
| `dataset/` | 119 recordings of 3 signs (landmark numbers only, no video) |
| `docs/` | The website (served by GitHub Pages) |
| `site_build/` | Scripts that build the website and render the Blender visuals |

## Run it

```bash
pip install mediapipe opencv-python torch scikit-learn numpy customtkinter pyttsx3 pillow
python app.py              # record signs
python train_model.py      # train
python evaluate.py         # evaluate
python live_translator.py  # translate live from the webcam
```

## Current status, honestly

The prototype recognises 3 signs (Asslema, Ça va, El hamdoulillah) recorded by one signer.
Results on this small dataset say nothing yet about other people. The next step is recording sessions
with Deaf signers across Tunisia, with written consent, anonymous IDs and no video stored.

If you are a Deaf signer, an interpreter, a teacher, an association or a researcher and want to help,
use the form on the website.

## Author

Raed Brini, Tunis, Tunisia.

3D human on the website: MakeHuman CC0 assets, rendered in Blender.
