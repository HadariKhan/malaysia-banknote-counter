# Automated Currency Detection and Counting for Malaysian Banknotes

CSC3014 Computer Vision, Part II. Lecturer: Dr Imad Gohar

Group: Abdul Hadari Khan (23092901), Orna Adrianna Samford (23069008), Em Yu Qian (23097322)

The program finds every Malaysian banknote in a photo, recognises its value (RM1 to RM100), counts the notes and adds up the total. It uses classical computer vision only (OpenCV): no training and no graphics card.

Demo video: https://youtu.be/cNkHnBRLgRU

## How it works

1. Detect SIFT keypoints in the photo and match them to 34 reference notes (front and back of every value).
2. Fit a homography with RANSAC and reject impossible shapes.
3. Take the box from the reference's GrabCut outline.
4. Choose the value from the number of matching points and the HSV colours.
5. Remove the keypoints of the note that was found and search again (up to four notes).

The baseline matches ORB keypoints to the same references, fits a homography and returns the single best match.

## What we changed

SIFT, RANSAC, GrabCut and colour histograms are known methods. Our contribution is how we combine them. The baseline is ORB matching that returns one note per photo.

| Change | What it adds | F1-score without it |
|---|---|---|
| SIFT instead of ORB | Finds more notes | 0.745 |
| References for the back of the notes | Recognises notes that show their back | 0.651 |
| GrabCut outline of each reference | Tighter boxes around the notes | 0.606 |
| HSV colour check | Chooses the right value more often | 0.823 |
| Geometric check | Rejects impossible shapes | 0.791 |
| Remove the found note and search again | Counts several notes in one photo | 0.765 |

The full method has an F1-score of 0.843. Each row changes one part and keeps the rest (section 7 of the notebook).

## Files

| File | What it is |
|---|---|
| `banknote_detection.ipynb` | All experiments: tuning, test results, ablation, figures |
| `banknote_core.py` | The detector and the evaluation, used by the other two |
| `live_demo.py` | Counts notes with a laptop camera, or in one photo |
| `banknote_300/` | 300 photos with labels, in tuning, validation and test folders |
| `figures/` | Tables and figures, written by the notebook |
| `settings.json` | Settings chosen by the notebook, read by `live_demo.py` |
| `screenshots/` | 01 to 09: the outputs saved in `banknote_detection.ipynb` from our run on 24 December 2026. 10: the live camera |

## Install

Python 3.11 or newer. Open a terminal in this folder and run:

```
python -m pip install -r requirements.txt
```

## Run

**Experiments:** open `banknote_detection.ipynb` in VS Code or Jupyter and choose *Run All*. It takes roughly 20 to 60 minutes (20 minutes on our laptop). The results appear in the notebook and in `figures/`.

**Live camera:**

```
python live_demo.py
```

Wait until the camera window opens, then hold the notes flat in good light. Press **S** to save a screenshot and **Q** to quit. If the wrong camera opens, add `--camera 1`.

**One photo:**

```
python live_demo.py --image my_photo.jpg
```

## Results on the test set

| | Baseline | Proposed |
|---|---|---|
| Precision | 0.518 | 0.829 |
| Recall | 0.404 | 0.856 |
| F1-score | 0.454 | 0.843 |
| Count accuracy | 0.739 | 0.879 |
| RM total accuracy | 0.614 | 0.845 |

The test photos were taken in 20 places that do not appear in the photos used for the reference notes or the settings.

## Limitations

- Some notes are reported twice or get a badly placed box, and notes that are mostly hidden are missed. RM1 has the lowest recall.
- Photos with two notes of the same value were not available, so that case is untested.
- The camera program was not evaluated, only the photos.

## Problems

| Message | What to do |
|---|---|
| `_annotations.coco.json not found` | Keep `banknote_300` in the same folder as `banknote_core.py` |
| `No module named cv2` | Run the install command with the same Python that runs the notebook |
| `Cannot open the camera` | Close Teams, Zoom or the Camera app, or try `--camera 1` |

## Dataset

"Malaysian Banknote Dataset" by cashreader, Roboflow Universe, CC BY 4.0:
https://universe.roboflow.com/cashreader-pcvwu/malaysian-banknote-mncmv-e4swr
We use 300 of its 3,581 photos, regrouped into our own splits (see `banknote_300/README.txt`).
