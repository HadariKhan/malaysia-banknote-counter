"""
Shared code for the Malaysian banknote project (CSC3014 Computer Vision).

Used by banknote_detection.ipynb (experiments) and live_demo.py (application),
so both run exactly the same detector.

Sections:  1. data   2. reference notes   3. matching helpers
           4. baseline   5. proposed method   6. evaluation   7. drawing
"""
import csv
import json
import os
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "banknote_300")
SETTINGS_FILE = os.path.join(HERE, "settings.json")
CLASSES = ["RM 1", "RM 5", "RM 10", "RM 20", "RM 50", "RM 100"]
VALUE = {"RM 1": 1, "RM 5": 5, "RM 10": 10, "RM 20": 20, "RM 50": 50, "RM 100": 100}
COLOUR = {"RM 1": (220, 120, 40), "RM 5": (60, 180, 60), "RM 10": (50, 50, 220),
          "RM 20": (0, 150, 255), "RM 50": (170, 170, 30), "RM 100": (180, 60, 160)}  # BGR
WORK_W = 1100      # every photo is resized to this width
ORB_PHOTO = 5000   # ORB keypoints per photo
ORB_REF = 1000     # ORB keypoints per reference note
SIFT_PHOTO = 5000  # SIFT keypoints per photo
SIFT_REF = 1000    # SIFT keypoints per reference note
SEED = 42

# Reference photos, chosen by hand from the tuning split only: front and back of every note
REF_PHOTOS = {
    "RM 1": {"front": [4715, 5833, 5614, 7167], "back": [2962, 7161]},
    "RM 5": {"front": [5202, 2952, 5821, 7146], "back": [1622]},
    "RM 10": {"front": [5194, 5819, 4709, 5728], "back": [2928, 5714]},
    "RM 20": {"front": [2868, 5814, 7130, 4704], "back": [5675, 5660]},
    "RM 50": {"front": [7621, 2906, 5825, 7635], "back": [5519]},
    "RM 100": {"front": [7602, 2853, 7190, 5793], "back": [7178, 5172]},
}


# ------------------------------------------------------------------ 1. data
def resize_to_width(img, width=WORK_W):
    s = width / img.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=interp), s


def read_resized(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return resize_to_width(img)


def load_split(split):
    """Photos of one split with their true boxes (x1, y1, x2, y2), values and scene."""
    folder = os.path.join(DATA_DIR, split)
    ann = os.path.join(folder, "_annotations.coco.json")
    if not os.path.exists(ann):
        raise FileNotFoundError(f"{ann} not found. Keep the banknote_300 folder next to banknote_core.py.")
    with open(ann) as f:
        d = json.load(f)
    with open(os.path.join(DATA_DIR, "split_list.csv"), newline="") as f:
        scene = {r["file_name"]: r["scene"] for r in csv.DictReader(f)}
    cats = {c["id"]: c["name"] for c in d["categories"]}
    items = {im["id"]: {"path": os.path.join(folder, im["file_name"]), "file": im["file_name"],
                        "scene": scene[im["file_name"]], "boxes": [], "labels": []} for im in d["images"]}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        items[a["image_id"]]["boxes"].append([x, y, x + w, y + h])
        items[a["image_id"]]["labels"].append(cats[a["category_id"]])
    return list(items.values())


# ------------------------------------------------------------------ 2. reference notes
def note_outline(crop, max_side=320):
    """GrabCut inside a reference crop -> rotated rectangle around the note itself.
    Runs on a reduced copy for speed; the outline is scaled back to the crop size."""
    k = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
    h, w = small.shape[:2]
    m = max(2, int(0.03 * min(w, h)))
    mask = np.zeros((h, w), np.uint8)
    cv2.grabCut(small, mask, (m, m, w - 2 * m, h - 2 * m), np.zeros((1, 65)), np.zeros((1, 65)),
                3, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))     # remove specks
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.3 * w * h:
            return (cv2.boxPoints(cv2.minAreaRect(c)) / k).astype(np.float32)
    H, W = crop.shape[:2]                                                    # fall back to the whole crop
    return np.float32([[0, 0], [W, 0], [W, H], [0, H]])


def hs_hist(img, mask=None):
    """Hue-saturation histogram (18 x 8 bins) that sums to 1."""
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1], mask, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h, 1, 0, cv2.NORM_L1)


def build_references(items):
    """Cut the reference notes (REF_PHOTOS) out of the tuning photos and describe them."""
    cv2.setRNGSeed(SEED)
    by_file = {it["file"]: it for it in items}
    refs = []
    for c in CLASSES:
        for side, numbers in REF_PHOTOS[c].items():
            for number in numbers:
                it = by_file[f"IMG_{number}.jpg"]
                assert it["labels"] == [c], it["file"]
                img, s = read_resized(it["path"])
                x1, y1, x2, y2 = [int(v * s) for v in it["boxes"][0]]
                crop = img[max(y1, 0):y2, max(x1, 0):x2]
                outline = note_outline(crop)
                m = np.zeros(crop.shape[:2], np.uint8)
                cv2.fillConvexPoly(m, outline.astype(np.int32), 255)
                h, w = crop.shape[:2]
                refs.append({"label": c, "side": side, "file": it["file"], "img": crop, "outline": outline,
                             "corners": np.float32([[0, 0], [w, 0], [w, h], [0, h]]), "hist": hs_hist(crop, m),
                             "orb": orb_features(crop, ORB_REF), "sift": sift_features(crop, SIFT_REF)})
    return refs


# ------------------------------------------------------------------ 3. matching helpers
_BF = cv2.BFMatcher(cv2.NORM_HAMMING)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def orb_features(img, n=ORB_PHOTO):
    """ORB keypoint positions and binary descriptors."""
    kp, des = cv2.ORB_create(n).detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), des


def sift_features(img, n=SIFT_PHOTO):
    """SIFT keypoint positions and descriptors, normalised as RootSIFT (length 1)."""
    kp, des = cv2.SIFT_create(n).detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    if des is not None:
        des = np.sqrt(des / (des.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), des


def good_matches(des_ref, des_img, ratio=0.75):
    """Lowe's ratio test: keep a match only if it clearly beats the second-best one.
    Returns two index arrays: reference keypoints and the photo keypoints they match."""
    none = np.empty(0, int), np.empty(0, int)
    if des_ref is None or des_img is None or len(des_img) < 2:
        return none
    if des_ref.dtype == np.uint8:                         # ORB: Hamming distance
        m = [p[0] for p in _BF.knnMatch(des_ref, des_img, k=2)
             if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        return (np.array([x.queryIdx for x in m]), np.array([x.trainIdx for x in m])) if m else none
    sim = des_ref @ des_img.T                             # SIFT: for length-1 vectors, distance^2 = 2 - 2 * sim
    rows, best = np.arange(len(sim)), sim.argmax(1)
    d1 = 2 - 2 * sim[rows, best]
    sim[rows, best] = -2
    ok = d1 < ratio ** 2 * (2 - 2 * sim.max(1))
    return rows[ok], best[ok]


def fit_homography(ref_pts, img_pts):
    """RANSAC homography reference -> photo. Returns (H, inlier mask) or (None, None)."""
    if len(ref_pts) < 4:
        return None, None
    H, mask = cv2.findHomography(ref_pts, img_pts, cv2.RANSAC, 5.0)
    return (None, None) if H is None else (H, mask.ravel() == 1)


def project(H, corners, W, Hh):
    """Project corners into the photo -> quadrilateral and its upright box, clipped to the photo."""
    q = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    (x1, y1), (x2, y2) = q.min(0), q.max(0)
    return q, [float(max(0, x1)), float(max(0, y1)), float(min(W, x2)), float(min(Hh, y2))]


# ------------------------------------------------------------------ 4. baseline
def baseline_detect(img, refs, min_inliers=12):
    """ORB-only matching: the single reference with the most inliers wins."""
    H, W = img.shape[:2]
    pts, des = orb_features(img)
    best = None
    for r in refs:
        ref_pts, ref_des = r["orb"]
        i, j = good_matches(ref_des, des)
        M, inl = fit_homography(ref_pts[i], pts[j])
        if M is None or inl.sum() < min_inliers or (best and inl.sum() <= best["score"]):
            continue
        q, box = project(M, r["corners"], W, H)
        best = {"box": box, "quad": q, "label": r["label"], "score": int(inl.sum())}
    return [best] if best else []


# ------------------------------------------------------------------ 5. proposed method
def enhance_if_dark(img, dark_thr=90):
    """CLAHE on the lightness channel, only for dark photos (ablation option)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    if lab[:, :, 0].mean() > dark_thr:
        return img
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def valid_quad(q, W, H):
    """Geometric check: convex, sensible area, opposite sides of similar length."""
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.int32)):
        return False
    if not 0.01 * W * H <= cv2.contourArea(q.astype(np.float32)) <= 1.2 * W * H:
        return False
    s = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    return (min(s) >= 15 and max(s[0], s[2]) <= 2.5 * min(s[0], s[2])
            and max(s[1], s[3]) <= 2.5 * min(s[1], s[3]))


def colour_scores(img, quad_mask, refs):
    """Similarity of the found region to each value's reference colours (0 to 1)."""
    h, out = hs_hist(img, quad_mask), {}
    for r in refs:
        out[r["label"]] = max(out.get(r["label"], 0.0), cv2.compareHist(h, r["hist"], cv2.HISTCMP_INTERSECT))
    return out


def proposed_detect(img, refs, min_inliers=12, colour_w=40.0, max_notes=4, use_clahe=False,
                    use_geo=True, use_outline=True, use_repeat=True, feature="sift", debug=None):
    H, W = img.shape[:2]
    features = sift_features if feature == "sift" else orb_features
    pts, des = features(enhance_if_dark(img) if use_clahe else img)
    if des is None:
        return []
    alive = np.ones(len(pts), bool)                       # keypoints not yet claimed by a found note
    px = np.clip(pts.astype(int), 0, [W - 1, H - 1])
    found = []
    for _ in range(max_notes if use_repeat else 1):
        idx = np.where(alive)[0]
        if len(idx) < min_inliers:
            break
        cands = []
        for r in refs:
            ref_pts, ref_des = r[feature]
            i, j = good_matches(ref_des, des[idx])
            if len(i) < min_inliers:
                continue
            M, inl = fit_homography(ref_pts[i], pts[idx[j]])
            if M is None or inl.sum() < min_inliers:
                continue
            q, box = project(M, r["corners"], W, H)
            if use_geo and not valid_quad(q, W, H):
                continue
            if use_outline:                               # box from the note outline, not the whole crop
                q, box = project(M, r["outline"], W, H)
            cands.append({"label": r["label"], "score": int(inl.sum()), "quad": q, "box": box,
                          "inliers": pts[idx[j]][inl]})
        if not cands:
            break
        best = max(cands, key=lambda c: c["score"])
        region = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(region, best["quad"].astype(np.int32), 255)
        inliers = {}                                      # best inlier count of every value found at this place
        for c in cands:
            if iou(c["box"], best["box"]) > 0.3 or c is best:
                inliers[c["label"]] = max(inliers.get(c["label"], 0), c["score"])
        cs = colour_scores(img, region, refs)
        best = dict(best, label=max(inliers, key=lambda v: inliers[v] + colour_w * cs[v]))
        found.append(best)
        if debug is not None:
            debug.append({"alive": alive.copy(), "best": best, "pts": pts})
        alive &= region[px[:, 1], px[:, 0]] == 0          # mask-and-repeat
    keep = []
    for d in sorted(found, key=lambda d: -d["score"]):
        if all(iou(d["box"], k["box"]) < 0.5 for k in keep):
            keep.append(d)
    return keep


def load_settings():
    """Settings chosen by the notebook (falls back to the defaults)."""
    if os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE) as f:
            return json.load(f)["proposed"]
    return {"min_inliers": 12, "colour_w": 40.0}


# ------------------------------------------------------------------ 6. evaluation
def run(detector, items, refs, **kw):
    out = []
    for it in items:
        img, s = read_resized(it["path"])
        t = time.perf_counter()
        dets = detector(img, refs, **kw)
        t = time.perf_counter() - t
        out.append({"file": it["file"], "scene": it["scene"], "gt_boxes": it["boxes"], "gt_labels": it["labels"],
                    "pred_boxes": [[v / s for v in d["box"]] for d in dets],
                    "pred_labels": [d["label"] for d in dets], "time": t})
    return out


def match_boxes(pred, gt, thr=0.5):
    """Greedy one-to-one matching at IoU >= thr (predictions are sorted by score)."""
    used, pairs = set(), []
    for i, p in enumerate(pred):
        v, j = max(((iou(p, g), j) for j, g in enumerate(gt) if j not in used), default=(0, -1))
        if v >= thr:
            used.add(j)
            pairs.append((i, j, v))
    return pairs


def evaluate(results):
    K, ci = len(CLASSES), {c: i for i, c in enumerate(CLASSES)}
    conf = np.zeros((K + 1, K + 1), int)                  # last row = extra boxes, last column = missed notes
    ious, count_ok, total_ok, err = [], 0, 0, []
    for r in results:
        pairs = match_boxes(r["pred_boxes"], r["gt_boxes"])
        mp, mg = {p[0] for p in pairs}, {p[1] for p in pairs}
        for i, j, v in pairs:
            ious.append(v)
            conf[ci[r["gt_labels"][j]], ci[r["pred_labels"][i]]] += 1
        for i, l in enumerate(r["pred_labels"]):
            if i not in mp:
                conf[K, ci[l]] += 1
        for j, l in enumerate(r["gt_labels"]):
            if j not in mg:
                conf[ci[l], K] += 1
        count_ok += len(r["pred_labels"]) == len(r["gt_labels"])
        diff = sum(VALUE[l] for l in r["pred_labels"]) - sum(VALUE[l] for l in r["gt_labels"])
        total_ok += diff == 0
        err.append(abs(diff))
    TP = int(np.trace(conf[:K, :K]))
    FP, FN = int(conf[:, :K].sum()) - TP, int(conf[:K].sum()) - TP
    P, R, n = TP / max(TP + FP, 1), TP / max(TP + FN, 1), len(results)
    return {"Precision": P, "Recall": R, "F1": 2 * P * R / (P + R) if P + R else 0.0,
            "Mean IoU": float(np.mean(ious)) if ious else 0.0, "Count accuracy": count_ok / n,
            "RM total accuracy": total_ok / n, "RM MAE": float(np.mean(err)),
            "Time per photo (s)": float(np.mean([r["time"] for r in results])),
            "TP": TP, "FP": FP, "FN": FN, "confusion": conf}


def bootstrap_f1(res_a, res_b, n=2000):
    """95% intervals for F1 of a, F1 of b and the difference b - a.
    Whole scenes are resampled, because photos of the same scene are not independent."""
    def counts(r):
        e = evaluate([r])
        return [e["TP"], e["FP"], e["FN"]]
    scenes = sorted({r["scene"] for r in res_a})
    A, B = [np.array([np.sum([counts(r) for r in res if r["scene"] == s], axis=0) for s in scenes])
            for res in (res_a, res_b)]
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(scenes), (n, len(scenes)))
    f1 = lambda c: 2 * c[:, 0] / (2 * c[:, 0] + c[:, 1] + c[:, 2])
    fa, fb = f1(A[pick].sum(1)), f1(B[pick].sum(1))
    return {k: [float(x) for x in np.percentile(v, [2.5, 97.5])]
            for k, v in {"baseline": fa, "proposed": fb, "difference": fb - fa}.items()}


# ------------------------------------------------------------------ 7. drawing
def draw_boxes(img, boxes, labels, colour, scale=1.0):
    for b, l in zip(boxes, labels):
        x1, y1, x2, y2 = [int(v * scale) for v in b]
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 7)
        cv2.putText(img, l, (x1 + 6, max(y1 - 14, 56)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, colour, 6, cv2.LINE_AA)
    return img


def count_values(labels):
    return {c: labels.count(c) for c in CLASSES}


def total_rm(labels):
    return sum(VALUE[l] for l in labels)


def draw_panel_view(frame, dets, counts, note, panel_w=340):
    """Photo or camera frame on the left; notes per value and the RM total on the right."""
    view = frame.copy()
    for d in dets:
        q, col = d["quad"].astype(np.int32), COLOUR[d["label"]]
        cv2.polylines(view, [q], True, col, 4, cv2.LINE_AA)
        x = int(np.clip(q[:, 0].min(), 0, view.shape[1] - 130))
        y = int(np.clip(q[:, 1].min() - 12, 34, view.shape[0] - 10))
        (tw, th), _ = cv2.getTextSize(d["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(view, (x, y - th - 10), (x + tw + 12, y + 6), col, -1)
        cv2.putText(view, d["label"], (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if view.shape[0] < 560:                               # keep room for the panel text
        view = cv2.copyMakeBorder(view, 0, 560 - view.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    p = np.full((view.shape[0], panel_w, 3), (32, 28, 26), np.uint8)

    def put(text, xy, size, col, th=2):
        cv2.putText(p, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, col, th, cv2.LINE_AA)
    put("BANKNOTE COUNTER", (20, 42), 0.8, (255, 255, 255))
    put(note, (20, 72), 0.5, (160, 200, 160), 1)
    y = 118
    for c in CLASSES:
        n = counts.get(c, 0)
        col = (255, 255, 255) if n else (120, 120, 120)
        cv2.rectangle(p, (20, y - 20), (34, y), COLOUR[c], -1 if n else 1)
        put(c, (48, y), 0.7, col)
        put(f"x {n}", (150, y), 0.7, col)
        put(f"RM {n * VALUE[c]}", (225, y), 0.7, col)
        y += 48
    cv2.line(p, (20, y - 24), (panel_w - 20, y - 24), (90, 90, 90), 1)
    put(f"Notes: {sum(counts.values())}", (20, y + 6), 0.7, (220, 220, 220))
    put(f"RM {sum(n * VALUE[c] for c, n in counts.items())}", (20, y + 70), 1.6, (80, 220, 255), 3)
    return np.hstack([view, p])
