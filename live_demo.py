"""
Live Malaysian banknote counter (CSC3014 Computer Vision project)

  python live_demo.py                      laptop camera
  python live_demo.py --camera 1           another camera
  python live_demo.py --image photo.jpg    one photo (saves photo_result.jpg next to it)

Camera window:  Q = quit,  S = save a screenshot into the screenshots folder,  M = mirror on / off.
Uses the same detector and settings as the notebook (banknote_core.py, settings.json).
Extras for video: the counts shown are the median of the last 3 scans, so they do not flicker.
If a scan finds nothing, the middle of the picture is enlarged and scanned again, for notes held far away.
"""
import argparse
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

import banknote_core as bc

SHOTS = os.path.join(bc.HERE, "screenshots")


def scan(frame, refs, settings):
    """Scan the whole frame; if nothing is found, zoom into the middle half and scan again.
    The outlines returned fit the frame resized to the working width."""
    small, s = bc.resize_to_width(frame)
    dets = bc.proposed_detect(small, refs, **settings)
    if dets:
        return dets
    h, w = frame.shape[:2]
    x0, y0 = w // 4, h // 4
    zoom, z = bc.resize_to_width(frame[y0:h - y0, x0:w - x0])
    dets = bc.proposed_detect(zoom, refs, **settings)
    return [dict(d, quad=np.float32((d["quad"] / z + [x0, y0]) * s)) for d in dets]


class Scanner(threading.Thread):
    """Runs the detector in the background, always on the newest camera frame."""

    def __init__(self, refs, settings, smooth=3):
        super().__init__(daemon=True)
        self.refs, self.settings = refs, settings
        self.lock = threading.Lock()
        self.frame, self.dets, self.scan_s, self.scans = None, [], 0.0, 0
        self.history, self.running = deque(maxlen=smooth), True

    def submit(self, frame):
        with self.lock:
            self.frame = frame

    def run(self):
        while self.running:
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is None:
                time.sleep(0.01)
                continue
            t = time.perf_counter()
            dets = scan(frame, self.refs, self.settings)
            with self.lock:
                self.dets, self.scan_s = dets, time.perf_counter() - t
                self.history.append(bc.count_values([d["label"] for d in dets]))
                self.scans += 1

    def state(self):
        with self.lock:
            hist = list(self.history)
            counts = {c: int(np.median([h[c] for h in hist])) if hist else 0 for c in bc.CLASSES}
            note = f"scan {self.scans}, {self.scan_s:.1f} s each" if self.scans else "starting..."
            return list(self.dets), counts, note


def run_photo(path, refs, settings, show=True):
    img, _ = bc.read_resized(path)
    dets = bc.proposed_detect(img, refs, **settings)
    labels = [d["label"] for d in dets]
    print(f"{len(labels)} notes: {' + '.join(labels) or 'none'} = RM {bc.total_rm(labels)}")
    out = bc.draw_panel_view(img, dets, bc.count_values(labels), "photo mode")
    save = os.path.splitext(path)[0] + "_result.jpg"
    cv2.imwrite(save, out)
    print("Saved", save)
    if show:
        cv2.namedWindow("Banknote counter", cv2.WINDOW_NORMAL)
        cv2.imshow("Banknote counter", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def mirror_view(frame, dets):
    """Flip the picture and the outlines left-right, for display only.
    The detector always gets the normal frame, because a mirrored note does not match the references."""
    w = frame.shape[1]
    flipped = [dict(d, quad=np.float32([[w - 1 - x, y] for x, y in d["quad"]])) for d in dets]
    return cv2.flip(frame, 1), flipped


def run_camera(index, refs, settings):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        sys.exit("Cannot open the camera. Close other apps that use it, or try --camera 1.")
    scanner = Scanner(refs, settings)
    scanner.start()
    cv2.namedWindow("Banknote counter", cv2.WINDOW_NORMAL)
    print("Camera on.  Q = quit, S = screenshot, M = mirror on / off")
    mirror = True
    while True:
        ok, frame = cap.read()
        if not ok:
            print("The camera stopped sending pictures.")
            break
        scanner.submit(frame)                             # full detail for the detector
        frame, _ = bc.resize_to_width(frame)
        dets, counts, note = scanner.state()
        if mirror:
            frame, dets = mirror_view(frame, dets)
        out = bc.draw_panel_view(frame, dets, counts, note)
        cv2.imshow("Banknote counter", out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            mirror = not mirror
        if key == ord("s"):
            os.makedirs(SHOTS, exist_ok=True)
            fn = os.path.join(SHOTS, time.strftime("live_demo_%H%M%S.png"))
            cv2.imwrite(fn, out)
            print("Saved", fn)
    scanner.running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Live Malaysian banknote counter")
    ap.add_argument("--image", help="run on one photo instead of the camera")
    ap.add_argument("--camera", type=int, default=0, help="camera number (0 = built-in)")
    ap.add_argument("--no-window", action="store_true", help="photo mode: only save the result picture")
    args = ap.parse_args()
    settings = bc.load_settings()
    print("Preparing reference notes...  settings:", settings)
    references = bc.build_references(bc.load_split("tuning"))
    if args.image:
        run_photo(args.image, references, settings, not args.no_window)
    else:
        run_camera(args.camera, references, settings)
