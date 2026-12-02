#!/usr/bin/env python3
"""
SAM 3 auto-annotation for a vehicle dataset, with truck axle classification.

Classes (YOLO ids):
  0 bike                      (motorcycle / scooter)
  1 car
  2 bus
  3 lcv                       (pickup truck)
  4 van
  5 truck_axle_unclassified   (front view, oblique, truncated, wheels hidden)
  6 truck_2_axle
  7 truck_3_axle
  8 truck_4_axle
  9 truck_multi_axle          (5+ axles)

Axle rule: from a clean SIDE view you see one wheel per axle on the near side
(dual tyres on one axle look like one wheel), so visible wheel count = axle count.
Anything that isn't a clean side view -> truck_axle_unclassified.

Input layout (splits are the first folder level; an "images" folder inside is optional):
  dataset/images/{test,train,val}/images/*.jpg

Output layout:
  OUT/
    classes.yaml
    meta_shard0.jsonl, errors_shard0.log, review_trucks.tsv
    test/
      labels/<name>.txt                    every image, ALL objects (use this for training)
      by_class/<class>/images/<name>.jpg   each image in ONE folder: the class of its
                                           largest object (a tiny background bike does not
                                           pull a truck photo into bike/)
      by_class/<class>/labels/<name>.txt   only that class's boxes
      by_class/_background/...             images with no vehicle
  Labels are YOLO boxes "class cx cy w h" (normalized). --format seg writes polygons instead.
    train/ ...
    val/ ...
  Images in by_class are NTFS hard links (no extra disk space) when OUT is on the same
  drive as the images, otherwise copies. Use --by-class copy to force real copies.

Usage
-----
  # 1) all splits, labels + class folders (resumable: re-run the same command after a crash)
  python annotate_sam3.py --images dataset/images --out dataset/auto_labels --vis 300

  # 2) one split only
  python annotate_sam3.py --images dataset/images --out dataset/auto_labels --splits val

  # 3) two GPUs: run one process per GPU
  CUDA_VISIBLE_DEVICES=0 python annotate_sam3.py ... --shard 0 --num-shards 2
  CUDA_VISIBLE_DEVICES=1 python annotate_sam3.py ... --shard 1 --num-shards 2

  # 4) class counts per split + list of trucks to review
  python annotate_sam3.py --out dataset/auto_labels --summarize

  # 5) rebuild labels (as boxes) + by_class folders from meta_shard*.jsonl (no GPU, fast)
  python annotate_sam3.py --images dataset/images --out dataset/auto_labels --organize
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Classes and prompts  (edit here)
# ----------------------------------------------------------------------------
CLASS_NAMES = [
    "bike",
    "car",
    "bus",
    "lcv",
    "van",
    "truck_axle_unclassified",
    "truck_2_axle",
    "truck_3_axle",
    "truck_4_axle",
    "truck_multi_axle",
]
CLASS_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
UNCLASSIFIED = "truck_axle_unclassified"

# text prompt -> base class. "truck" is resolved to an axle class later.
VEHICLE_PROMPTS = {
    "motorcycle": "bike",
    "scooter": "bike",
    "car": "car",
    "bus": "bus",
    "pickup truck": "lcv",
    "van": "van",
    "truck": "truck",
}
WHEEL_PROMPTS = ["wheel"]
# things SAM 3 confuses with vehicles. They are never labelled; a low-confidence vehicle
# that is mostly one of these (e.g. a parking boom arm read as "truck") is dropped.
DISTRACTOR_PROMPTS = ["boom barrier", "railing"]
DISTRACTOR_CHECK_BELOW = 0.80   # only vehicles scoring below this are checked (saves a query)

# per-base-class minimum score (applied after SAM 3's own conf threshold)
MIN_SCORE = {"bike": 0.30, "car": 0.30, "bus": 0.35, "lcv": 0.35, "van": 0.35, "truck": 0.35}

# min fraction of the box covered by the object's own mask. Real vehicles fill most of
# their box; SAM 3 false positives on barrier arms, poles, railings, shadows don't.
MIN_FILL = {"bike": 0.20, "car": 0.40, "bus": 0.40, "lcv": 0.40, "van": 0.40, "truck": 0.30}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class AxleCfg:
    edge_margin: float = 4.0        # px; truck box touching left/right/bottom edge -> truncated
    min_side_aspect: float = 1.15   # truck box w/h below this looks like a front/rear view
    wheel_in_truck: float = 0.6     # fraction of wheel box area that must lie inside truck box
    wheel_min_rel_y: float = 0.45   # wheel centre must be in the lower part of the truck box
    wheel_min_rel_h: float = 0.06   # wheel height relative to truck height (drops noise)
    wheel_max_rel_h: float = 0.65
    wheel_nms_iou: float = 0.4      # merge duplicate wheel detections
    wheel_contained: float = 0.7    # drop a wheel box lying mostly inside another (hub, rim)
    # near-side wheel row: in 3/4 views the near-side wheels sit on one ground line and
    # shrink smoothly with distance; far-side wheels sit ABOVE that line and are smaller.
    line_tol: float = 0.25          # max distance of a wheel bottom from the line, in wheel heights
    near_min_h: float = 0.7         # near-side wheel height vs. the perspective height model
    big_outlier_h: float = 0.8      # an off-line wheel this big is ambiguous -> unclassified
    max_pair_ratio: float = 2.4     # max height ratio of the two wheels seeding a row hypothesis
    min_wheel_aspect: float = 0.45  # side/3-4 view wheels are roundish; head-on wheels are thin
    max_wheel_overlap: float = 0.3  # horizontal overlap between neighbouring near-side wheels
    max_wheel_aspect: float = 1.25  # wider than tall = top hidden by bumper/body (often a far-side wheel)
    min_wheelbase_angled: float = 1.0  # wheelbase (in wheel heights) for 2 wheels in an angled view
    min_wheelbase: float = 2.0      # first->last near wheel distance, in wheel heights
                                    # (front-view wheel pairs are ~1-1.7 apart, wheelbases 2.5+)
    trust_row_from: int = 3         # a consistent row of >= 3 near-side wheels is trusted even in
                                    # steep front/rear-3/4 views (box shape / thin wheels ignored)
    oblique_ratio: float = 1.25     # nearest/farthest wheel height ratio that marks a perspective view
    persp_tol: float = 0.04         # in such a view wheels must shrink with distance; a wheel shorter
                                    # than the one behind it is a hidden inner tyre / clutter -> dropped
    multi_axle_from: int = 5        # >= this many axles -> truck_multi_axle


# ----------------------------------------------------------------------------
# Geometry helpers (pure numpy, unit-testable without a GPU)
# ----------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Returns kept indices, highest score first."""
    order = np.argsort(-np.asarray(scores, float))
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=int)


def resolve_overlaps(dets: list[dict], iou_thr: float = 0.6) -> list[dict]:
    """
    SAM 3 runs each text prompt independently, so one vehicle can come back as
    'truck' AND 'pickup truck', or 'car' AND 'van'. Keep the highest-scoring
    label per physical object.
    """
    if len(dets) < 2:
        return dets
    boxes = np.array([d["box"] for d in dets], float)
    scores = np.array([d["score"] for d in dets], float)
    return [dets[i] for i in nms(boxes, scores, iou_thr)]


def wheels_inside(truck_box, wheel_boxes) -> np.ndarray:
    """Fraction of each wheel box's area lying inside the truck box."""
    x1, y1, x2, y2 = map(float, truck_box)
    wb = np.asarray(wheel_boxes, float).reshape(-1, 4)
    ix = np.clip(np.minimum(wb[:, 2], x2) - np.maximum(wb[:, 0], x1), 0, None)
    iy = np.clip(np.minimum(wb[:, 3], y2) - np.maximum(wb[:, 1], y1), 0, None)
    area = (wb[:, 2] - wb[:, 0]) * (wb[:, 3] - wb[:, 1])
    return (ix * iy) / np.maximum(area, 1e-9)


def drop_contained(wb: np.ndarray, thr: float) -> np.ndarray:
    """Remove boxes that lie mostly inside a bigger box (hub/rim detected as a 2nd wheel)."""
    if len(wb) < 2:
        return wb
    area = (wb[:, 2] - wb[:, 0]) * (wb[:, 3] - wb[:, 1])
    keep = np.ones(len(wb), bool)
    for i in range(len(wb)):
        for j in range(len(wb)):
            if i != j and keep[j] and area[j] > area[i] and wheels_inside(wb[j], wb[i:i + 1])[0] >= thr:
                keep[i] = False
                break
    return wb[keep]


def fit_near_side(wb: np.ndarray, cfg: AxleCfg):
    """
    Find the near-side wheel row. Every pair of wheels seeds a hypothesis: a ground
    line through their bottom-centres plus a linear perspective model of wheel height
    along x. Other wheels are inliers if they sit on that line at the expected size.
    Best = most inliers, ties broken by total height (the near side is the bigger side).
    Returns (inlier_mask, ambiguous_flag).
    """
    n = len(wb)
    cx = (wb[:, 0] + wb[:, 2]) / 2
    bot = wb[:, 3]
    h = wb[:, 3] - wb[:, 1]
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            if abs(cx[j] - cx[i]) < 1e-6:
                continue
            if max(h[i], h[j]) / max(min(h[i], h[j]), 1e-9) > cfg.max_pair_ratio:
                continue
            t = (cx - cx[i]) / (cx[j] - cx[i])
            line = bot[i] + t * (bot[j] - bot[i])
            hm = np.clip(h[i] + t * (h[j] - h[i]), 0.3 * min(h[i], h[j]), 3.0 * max(h[i], h[j]))
            on_line = np.abs(bot - line) <= cfg.line_tol * hm
            inl = on_line & (h >= cfg.near_min_h * hm) & (h <= hm / cfg.near_min_h)
            # a near-side-sized wheel that is NOT on the row (at or below the line) means
            # we can't tell which side we're counting -> ambiguous
            big_off = (~inl) & (h >= cfg.big_outlier_h * hm) & (bot >= line - cfg.line_tol * hm)
            key = (int(inl.sum()), float(h[inl].sum()))
            if best is None or key > best[0]:
                best = (key, inl, bool(big_off.any()))
    if best is None:
        return np.zeros(n, bool), False
    return best[1], best[2]


def drop_perspective_violations(near: np.ndarray, cfg: AxleCfg) -> np.ndarray:
    """
    In an angled view, near-side wheels get smaller the farther they are from the
    camera. Walking from the nearest wheel outwards, a wheel that is SHORTER than the
    next one behind it can't be a separate near-side axle (usually an inner dual tyre
    or a wheel peeking past the fuel tank), so it is dropped. Straight side views
    (no clear perspective) are left untouched.
    """
    if len(near) < 3:
        return near
    h = near[:, 3] - near[:, 1]
    if h.max() / max(h.min(), 1e-9) < cfg.oblique_ratio:
        return near
    order = list(range(len(near))) if h[0] >= h[-1] else list(range(len(near)))[::-1]
    changed = True
    while changed and len(order) >= 3:
        changed = False
        for a, b in zip(order[:-1], order[1:]):
            if h[b] > h[a] * (1 + cfg.persp_tol):
                order.remove(a)
                changed = True
                break
    return near[sorted(order)]


def classify_truck(truck_box, wheel_boxes, wheel_scores, img_w, img_h, cfg: AxleCfg = AxleCfg()):
    """
    Returns (class_name, reason, n_axles_counted, wheel_boxes_for_display).
    Axles are counted from the near-side wheel row, so side and 3/4 views both work;
    far-side wheels (smaller, higher) are ignored. Front/rear views, truncated trucks
    and ambiguous rows -> truck_axle_unclassified.
    """
    x1, y1, x2, y2 = map(float, truck_box)
    tw, th = x2 - x1, y2 - y1
    none = np.zeros((0, 4))

    # 1. truncated by the image border -> can't know all wheels are visible
    m = cfg.edge_margin
    if x1 <= m or x2 >= img_w - m or y2 >= img_h - m:
        return UNCLASSIFIED, "truncated_at_image_edge", 0, none

    # 2. candidate wheels belonging to this truck
    wb = np.asarray(wheel_boxes, float).reshape(-1, 4)
    ws = np.asarray(wheel_scores, float).reshape(-1)
    if len(wb):
        wh = wb[:, 3] - wb[:, 1]
        cy = (wb[:, 1] + wb[:, 3]) / 2
        sel = (
            (wheels_inside(truck_box, wb) >= cfg.wheel_in_truck)
            & (cy >= y1 + cfg.wheel_min_rel_y * th)
            & (wh >= cfg.wheel_min_rel_h * th)
            & (wh <= cfg.wheel_max_rel_h * th)
        )
        wb, ws = wb[sel], ws[sel]
    if len(wb):
        wb = wb[nms(wb, ws, cfg.wheel_nms_iou)]
        wb = drop_contained(wb, cfg.wheel_contained)

    if len(wb) < 2:
        return UNCLASSIFIED, f"only_{len(wb)}_wheel_visible", len(wb), wb

    # 3. near-side wheel row
    inl, ambiguous = fit_near_side(wb, cfg)
    near = wb[inl]
    near = near[np.argsort((near[:, 0] + near[:, 2]) / 2)]
    near = drop_perspective_violations(near, cfg)
    n = len(near)
    if n < 2:
        return UNCLASSIFIED, "no_consistent_wheel_row", n, wb
    if ambiguous:
        return UNCLASSIFIED, "ambiguous_wheel_row_both_sides", n, wb

    ww, wh = near[:, 2] - near[:, 0], near[:, 3] - near[:, 1]
    cx = (near[:, 0] + near[:, 2]) / 2

    # 4. near-side neighbours shouldn't stack on top of each other
    overlap = np.clip(near[:-1, 2] - near[1:, 0], 0, None) / np.minimum(ww[:-1], ww[1:])
    if overlap.max() > cfg.max_wheel_overlap:
        return UNCLASSIFIED, "wheels_overlap", n, near

    # 5. only 2 wheels: could be the left+right front wheels of a head-on view, so the
    #    side-view checks apply. 3+ wheels in one perspective-consistent row are trusted.
    if n < cfg.trust_row_from:
        asp = ww / wh
        if float(asp.min()) < cfg.min_wheel_aspect:
            return UNCLASSIFIED, "wheels_not_round_front_or_rear_view", n, near
        if float(asp.max()) > cfg.max_wheel_aspect:
            return UNCLASSIFIED, "wheel_partly_hidden", n, near
        gap = (cx[-1] - cx[0]) / float(np.median(wh))
        # angled view: the two wheels are at clearly different distances (one much bigger),
        # so they can't be the left+right wheels of one axle seen head-on
        angled = wh.max() / wh.min() >= cfg.oblique_ratio and gap >= cfg.min_wheelbase_angled
        if not angled:
            if tw / max(th, 1e-9) < cfg.min_side_aspect:
                return UNCLASSIFIED, "box_not_elongated_front_or_rear_view", n, near
            if gap < cfg.min_wheelbase:
                return UNCLASSIFIED, "wheelbase_too_short_front_or_rear_view", n, near

    if n >= cfg.multi_axle_from:
        return "truck_multi_axle", "side_view", n, near
    return f"truck_{n}_axle", "side_view", n, near


# ----------------------------------------------------------------------------
# Output formatting
# ----------------------------------------------------------------------------
def box_to_poly(box, w, h):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float) / [w, h]


def simplify_poly(poly: np.ndarray, eps: float = 0.0015) -> np.ndarray:
    """Douglas-Peucker on normalized coords; keeps label files small."""
    try:
        import cv2

        p = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
        return p if len(p) >= 3 else poly
    except Exception:
        return poly


def yolo_line(cls_id, det, w, h, fmt):
    if fmt == "det":
        x1, y1, x2, y2 = det["box"]
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
    poly = det.get("poly")
    if poly is None or len(poly) < 3:
        poly = box_to_poly(det["box"], w, h)
    poly = np.clip(simplify_poly(np.asarray(poly, float)), 0, 1)
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1))


# ----------------------------------------------------------------------------
# SAM 3 wrapper
# ----------------------------------------------------------------------------
MASK_GRID = 256  # coarse mask resolution used for overlap tests


def box_mask_coverage(mask, box, w, h) -> float:
    """Fraction of the box area covered by a coarse (MASK_GRID x MASK_GRID) mask."""
    g = MASK_GRID
    x1, y1, x2, y2 = box
    c1, r1 = int(np.floor(x1 / w * g)), int(np.floor(y1 / h * g))
    c2, r2 = max(int(np.ceil(x2 / w * g)), c1 + 1), max(int(np.ceil(y2 / h * g)), r1 + 1)
    patch = mask[max(r1, 0):min(r2, g), max(c1, 0):min(c2, g)]
    return float(patch.mean()) if patch.size else 0.0


def suppress_parts(dets, thr: float = 0.7):
    """
    Drop a detection whose MASK lies mostly inside a bigger same-type detection's mask
    (a truck cab inside the full truck). Box containment alone can't be used: a separate
    truck parked behind a big one is also inside its box, but not inside its mask.
    """
    keep = []
    for d in sorted(dets, key=lambda d: -(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])):
        part = False
        if d.get("mask") is not None and d["mask"].any():
            for k in keep:
                if k["base"] == d["base"] and k.get("mask") is not None:
                    if (d["mask"] & k["mask"]).sum() / d["mask"].sum() >= thr:
                        part = True
                        break
        if not part:
            keep.append(d)
    return keep


def assign_wheels(trucks, wheels, w, h, cfg: AxleCfg) -> np.ndarray:
    """Each wheel belongs to at most one vehicle: the one whose mask covers it most."""
    owner = np.full(len(wheels), -1)
    for wi, wbox in enumerate(wheels):
        best = None
        for ti, t in enumerate(trucks):
            inside = wheels_inside(t["box"], wbox[None])[0]
            if inside < cfg.wheel_in_truck:
                continue
            cov = box_mask_coverage(t["mask"], wbox, w, h) if t.get("mask") is not None else inside
            area = (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1])
            key = (cov, -area)
            if best is None or key > best[0]:
                best = (key, ti)
        if best is not None:
            owner[wi] = best[1]
    return owner


_PREDICTORS = {}


def build_predictor(model_path: str, conf: float, imgsz: int = 1008):
    """Load SAM 3 once per process (pipeline.py runs many folders with the same model)."""
    key = (model_path, conf, imgsz)
    if key not in _PREDICTORS:
        _PREDICTORS[key] = _build_predictor(model_path, conf, imgsz)
    return _PREDICTORS[key]


def _build_predictor(model_path: str, conf: float, imgsz: int = 1008):
    import ultralytics
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.models.sam import SAM3SemanticPredictor

    v = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
    if v < (8, 3, 237):
        sys.exit(f"ultralytics {ultralytics.__version__} is too old for SAM 3; run: pip install -U ultralytics")

    overrides = dict(conf=conf, task="segment", mode="predict", model=model_path, imgsz=imgsz, verbose=False, save=False)
    # newer releases renamed half=True -> quantize=16
    if "quantize" in DEFAULT_CFG_DICT:
        overrides["quantize"] = 16
    else:
        overrides["half"] = True
    return SAM3SemanticPredictor(overrides=overrides)


def extract(res, prompts):
    """Results -> list of dicts {prompt, box, score, poly}."""
    out = []
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    names = res.names if isinstance(getattr(res, "names", None), dict) else {}
    polys = res.masks.xyn if getattr(res, "masks", None) is not None else [None] * len(xyxy)
    grids = [None] * len(xyxy)
    try:  # coarse masks for "is this a part of that?" and "whose wheel is this?" tests
        import cv2

        data = res.masks.data
        data = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
        grids = [cv2.resize(m.astype(np.float32), (MASK_GRID, MASK_GRID), interpolation=cv2.INTER_AREA) > 0.5 for m in data]
    except Exception:
        pass
    for i in range(len(xyxy)):
        name = names.get(int(cls[i]))
        if name not in prompts:
            name = prompts[cls[i]] if 0 <= cls[i] < len(prompts) else None
        if name is None:
            continue
        out.append(dict(prompt=name, box=xyxy[i].tolist(), score=float(conf[i]), poly=polys[i], mask=grids[i]))
    return out


def image_size(res, path):
    if res is not None and getattr(res, "orig_shape", None) is not None:
        h, w = res.orig_shape[:2]
        return int(w), int(h)
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def mask_overlap(a, b):
    """(|a&b| / |a|, |a&b| / |b|) for two coarse masks."""
    inter = float((a & b).sum())
    return inter / max(float(a.sum()), 1.0), inter / max(float(b.sum()), 1.0)


def drop_confusions(dets):
    """
    A lower-scoring detection whose box swallows a higher-scoring detection of another
    type, and whose mask covers most of it, is SAM 3 merging that object with clutter
    (boom arm + the car under it -> "truck"). Keep the confident one.
    """
    drop = set()
    for i, lo in enumerate(dets):
        for j, hi in enumerate(dets):
            if i == j or hi["score"] <= lo["score"] or hi["base"] == lo["base"]:
                continue
            if wheels_inside(lo["box"], np.array(hi["box"])[None])[0] < 0.9:
                continue
            if lo.get("mask") is None or hi.get("mask") is None:
                continue
            if mask_overlap(hi["mask"], lo["mask"])[0] >= 0.5:
                drop.add(i)
    return [d for k, d in enumerate(dets) if k not in drop]


def drop_distractors(dets, distractors):
    """Drop a vehicle that is mostly a barrier/railing SAM 3 also found (with similar confidence)."""
    keep = []
    for d in dets:
        bad = False
        for x in distractors:
            if x["score"] < 0.8 * d["score"]:
                continue
            if d.get("mask") is not None and x.get("mask") is not None:
                of_vehicle, of_distractor = mask_overlap(d["mask"], x["mask"])
                bad = of_distractor >= 0.5 and of_vehicle >= 0.3
            else:
                bad = box_iou(d["box"], x["box"])[0, 0] >= 0.5
            if bad:
                break
        if not bad:
            keep.append(d)
    return keep


def is_edge_sliver(box, w, h, frac, margin=2.0):
    """Small box cut off by the image border: a sliver of something, not a usable label."""
    x1, y1, x2, y2 = box
    touches = x1 <= margin or y1 <= margin or x2 >= w - margin or y2 >= h - margin
    return touches and (x2 - x1) * (y2 - y1) < frac * w * h


# Prompts per SAM 3 call. All 7 vehicle prompts in one call needs ~7.7 GB of GPU memory; on an
# 8 GB card Windows then spills into system RAM and a call takes ~6 s instead of ~0.15 s per prompt.
PROMPT_CHUNK = 1
MAX_CONSECUTIVE_FAILS = 20   # this many images failing in a row = something is broken, stop the run


def query(predictor, prompts, chunk=None):
    """Run SAM 3 on `prompts`, `chunk` prompts per call. Returns (detections, first result)."""
    chunk = chunk or PROMPT_CHUNK or len(prompts)
    dets, first = [], None
    for i in range(0, len(prompts), chunk):
        part = list(prompts[i:i + chunk])
        res = predictor(text=part)
        res = res[0] if res else None
        if first is None and res is not None:
            first = res
        dets += extract(res, part)
    return dets, first


def annotate_image(predictor, path: Path, axle_cfg: AxleCfg, wheel_conf: float, min_size: float = 10,
                   edge_sliver: float = 0.01):
    predictor.set_image(str(path))  # backbone features computed once, reused per prompt call
    vprompts = list(VEHICLE_PROMPTS)
    vdets, vres = query(predictor, vprompts)
    w, h = image_size(vres, path)

    dets = []
    for d in vdets:
        base = VEHICLE_PROMPTS[d["prompt"]]
        bw, bh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
        if d["score"] < MIN_SCORE.get(base, 0.3) or min(bw, bh) < min_size:
            continue
        if is_edge_sliver(d["box"], w, h, edge_sliver):
            continue
        if d.get("mask") is not None:
            d["fill"] = box_mask_coverage(d["mask"], d["box"], w, h)
            if d["fill"] < MIN_FILL.get(base, 0.3):
                continue  # thin stripe in a big box: barrier arm, pole, railing...
        d["base"] = base
        dets.append(d)
    dets = resolve_overlaps(dets)
    dets = suppress_parts(dets)  # e.g. a mixer's cab detected as a 2nd truck
    dets = drop_confusions(dets)  # e.g. boom arm + car merged into one "truck"
    if DISTRACTOR_PROMPTS and any(d["score"] < DISTRACTOR_CHECK_BELOW for d in dets):
        dets = drop_distractors(dets, query(predictor, DISTRACTOR_PROMPTS)[0])

    wheels, wscores = np.zeros((0, 4)), np.zeros(0)
    if any(d["base"] == "truck" for d in dets):  # only pay for the wheel query when needed
        wd = [x for x in query(predictor, WHEEL_PROMPTS)[0] if x["score"] >= wheel_conf]
        if wd:
            wheels = np.array([x["box"] for x in wd])
            wscores = np.array([x["score"] for x in wd])

    owner = assign_wheels(dets, wheels, w, h, axle_cfg)  # a car's wheel stays with the car
    for di, d in enumerate(dets):
        if d["base"] == "truck":
            mine = owner == di
            cls, reason, n, kept = classify_truck(d["box"], wheels[mine], wscores[mine], w, h, axle_cfg)
            d.update(cls=cls, axle_reason=reason, n_wheels=n, wheel_boxes=kept.tolist())
        else:
            d["cls"] = d["base"]
    return dets, (w, h)


def draw_vis(path, dets, out_path):
    import cv2

    im = cv2.imread(str(path))
    if im is None:
        return
    rng = np.random.default_rng(7)
    palette = {n: tuple(int(c) for c in rng.integers(60, 255, 3)) for n in CLASS_NAMES}
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        col = palette[d["cls"]]
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
        label = f'{d["cls"]} {d["score"]:.2f}'
        if "axle_reason" in d:
            label += f' [{d["axle_reason"]}]'
        cv2.putText(im, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        for wx1, wy1, wx2, wy2 in d.get("wheel_boxes", []):
            cv2.rectangle(im, (int(wx1), int(wy1)), (int(wx2), int(wy2)), (0, 255, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), im)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
BACKGROUND = "_background"


def list_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def split_layout(rel: Path):
    """
    Path relative to --images -> (split, name inside the split).
      test/images/a.jpg     -> ("test", "a.jpg")
      train/sub/a.jpg       -> ("train", "sub/a.jpg")
      a.jpg                 -> ("", "a.jpg")      (--images pointed at a single folder)
    """
    parts = rel.parts
    if len(parts) == 1:
        return "", Path(parts[0])
    rest = list(parts[1:])
    if len(rest) > 1 and rest[0].lower() == "images":
        rest = rest[1:]
    return parts[0], Path(*rest)


def label_path_for(out: Path, rel: Path) -> Path:
    split, name = split_layout(rel)
    return (out / split / "labels" / name).with_suffix(".txt")


def link_or_copy(src: Path, dst: Path, mode: str):
    if dst.exists():
        return
    if mode == "link":
        try:
            os.link(src, dst)  # hard link: same file, no extra space (same drive only)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def place_by_class(out: Path, rel: Path, img_path: Path, lines, classes, areas, link: str, mode: str):
    """
    Copy/link the image into OUT/<split>/by_class/<class>/ with a label file holding ONLY
    that class's lines.
      mode "primary": one folder per image, the class of its largest object (default)
      mode "every"  : one folder per class present in the image
    """
    split, name = split_layout(rel)
    root = out / split / "by_class"
    if not classes:
        targets = [BACKGROUND]
    elif mode == "every":
        targets = sorted(set(classes))
    else:
        targets = [classes[int(np.argmax(areas))]]
    for c in targets:
        dst_img = root / c / "images" / name
        dst_lbl = (root / c / "labels" / name).with_suffix(".txt")
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(img_path, dst_img, link)
        mine = [ln for ln, k in zip(lines, classes) if k == c]
        dst_lbl.write_text("\n".join(mine) + ("\n" if mine else ""))


def box_area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def write_data_yaml(out: Path):
    lines = ["# class names for YOLO training", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (out / "classes.yaml").write_text("\n".join(lines) + "\n")


def select_images(images_root: Path, splits):
    images = list_images(images_root)
    if splits:
        order = {s.lower(): i for i, s in enumerate(splits)}
        images = [p for p in images if split_layout(p.relative_to(images_root))[0].lower() in order]
        images.sort(key=lambda p: (order[split_layout(p.relative_to(images_root))[0].lower()], str(p)))
    return images


def run(args):
    images_root, out = Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_data_yaml(out)

    images = select_images(images_root, args.splits)
    if args.num_shards > 1:
        images = images[args.shard :: args.num_shards]
    todo = [p for p in images if not label_path_for(out, p.relative_to(images_root)).exists()]
    if args.limit:
        todo = todo[: args.limit]

    per_split = {}
    for p in images:
        s = split_layout(p.relative_to(images_root))[0] or "(no split)"
        per_split[s] = per_split.get(s, 0) + 1
    print("images per split: " + ", ".join(f"{s}={n}" for s, n in per_split.items()))
    print(f"{len(images)} images in shard, {len(images) - len(todo)} already labelled, {len(todo)} to do")
    if not todo:
        return

    predictor = build_predictor(args.model, args.conf, args.imgsz)
    axle_cfg = AxleCfg()
    meta_f = open(out / f"meta_shard{args.shard}.jsonl", "a")
    err_f = open(out / f"errors_shard{args.shard}.log", "a")

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x  # noqa: E731

    # spread the preview images over the whole run (all splits), not just the first N
    vis_every = max(1, len(todo) // args.vis) if args.vis else 0
    t0, done, n_vis, fails = time.time(), 0, 0, 0
    for i, p in enumerate(tqdm(todo, desc="SAM3", unit="img")):
        rel = p.relative_to(images_root)
        label_path = label_path_for(out, rel)
        try:
            dets, (w, h) = annotate_image(predictor, p, axle_cfg, args.wheel_conf, args.min_size, args.edge_sliver)
            lines = [yolo_line(CLASS_ID[d["cls"]], d, w, h, args.format) for d in dets]
            label_text = "\n".join(lines) + ("\n" if lines else "")  # empty file = background image

            meta = {
                "image": rel.as_posix(),
                "size": [w, h],
                "objects": [
                    {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k not in ("poly", "wheel_boxes", "mask")}
                    for d in dets
                ],
            }
            meta_f.write(json.dumps(meta) + "\n")
            meta_f.flush()

            if args.by_class != "off":
                place_by_class(out, rel, p, lines, [d["cls"] for d in dets], [box_area(d["box"]) for d in dets],
                               args.by_class, args.class_folders)

            label_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = label_path.with_suffix(".tmp")
            tmp.write_text(label_text)
            tmp.replace(label_path)  # atomic, and written LAST: it marks the image as done

            if vis_every and i % vis_every == 0 and n_vis < args.vis:
                split, name = split_layout(rel)
                draw_vis(p, dets, out / split / "_vis" / name.with_suffix(".jpg"))
                n_vis += 1
            done += 1
        except Exception as e:  # keep going on bad images / OOM
            err_f.write(f"{rel}\t{type(e).__name__}: {e}\n{traceback.format_exc()}\n")
            err_f.flush()
            fails += 1
            msg = str(e)
            # a dead GPU context ("CUDA error: unknown error", device-side assert, ...) fails every
            # later image too: stop now so a re-run resumes cleanly instead of burning the whole list
            gpu_dead = "CUDA error" in msg or "cuDNN error" in msg or "CUBLAS_STATUS" in msg
            if gpu_dead or fails >= MAX_CONSECUTIVE_FAILS:
                meta_f.close()
                err_f.close()
                why = "GPU error" if gpu_dead else f"{fails} images failed in a row"
                sys.exit(f"\nSTOPPED ({why}) after {done} images: {type(e).__name__}: {msg[:200]}\n"
                         f"Nothing is lost. Run the SAME command again to resume. Details: {err_f.name}")
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        else:
            fails = 0

    dt = time.time() - t0
    print(f"done {done}/{len(todo)} in {dt/60:.1f} min ({dt/max(done,1):.2f} s/img). Errors -> {err_f.name}")
    meta_f.close()
    err_f.close()


def load_meta(out: Path):
    latest = {}
    for f in sorted(out.glob("meta_shard*.jsonl")):
        for line in f.open():
            try:
                m = json.loads(line)
                latest[Path(m["image"]).as_posix()] = m  # last write wins after resumes
            except json.JSONDecodeError:
                continue
    return latest


def organize(images_root: Path, out: Path, fmt: str, link: str, mode: str):
    """
    Rebuild from meta_shard*.jsonl (no GPU): rewrite OUT/<split>/labels in the chosen format
    (boxes are stored in the meta, so seg -> det is lossless) and recreate by_class from scratch.
    """
    latest = load_meta(out)
    for split_dir in sorted({(out / split_layout(Path(k))[0]) for k in latest}):
        bc = split_dir / "by_class"
        if bc.exists():
            print(f"removing old {bc}  (only generated links/copies; your original images are untouched)")
            shutil.rmtree(bc)
    n = missing = 0
    for rel_s, m in latest.items():
        rel = Path(rel_s)
        lbl, img = label_path_for(out, rel), images_root / rel
        if not lbl.exists() or not img.exists():
            missing += 1
            continue
        w, h = m["size"]
        objs = m["objects"]
        if fmt == "det":
            lines = [yolo_line(CLASS_ID[o["cls"]], o, w, h, "det") for o in objs]
            lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        else:  # polygons are only in the label file; its lines are in the same order as the meta objects
            lines = [ln for ln in lbl.read_text().splitlines() if ln.strip()]
            if len(lines) != len(objs):
                missing += 1
                continue
        place_by_class(out, rel, img, lines, [o["cls"] for o in objs], [box_area(o["box"]) for o in objs], link, mode)
        n += 1
    print(f"organized {n} images ({fmt} labels) into {out}/<split>/by_class/" + (f", skipped {missing}" if missing else ""))


def summarize(out: Path):
    latest = load_meta(out)
    splits = sorted({split_layout(Path(k))[0] or "-" for k in latest})
    obj = {s: {n: 0 for n in CLASS_NAMES} for s in splits}   # objects per class
    img = {s: {n: 0 for n in CLASS_NAMES} for s in splits}   # images containing the class
    n_img, reasons, review = {s: 0 for s in splits}, {}, []
    for k, m in latest.items():
        s = split_layout(Path(k))[0] or "-"
        n_img[s] += 1
        for c in {o["cls"] for o in m["objects"]}:
            img[s][c] += 1
        for o in m["objects"]:
            obj[s][o["cls"]] += 1
            if o.get("base") == "truck":
                reasons[o["axle_reason"]] = reasons.get(o["axle_reason"], 0) + 1
                review.append(f'{k}\t{o["cls"]}\t{o["axle_reason"]}\t{o["n_wheels"]}\t{o["score"]}\t{o.get("fill", "")}')

    print(f"images annotated: {len(latest)}  (" + ", ".join(f"{s}={n_img[s]}" for s in splits) + ")\n")
    head = "".join(f"{s:>16}" for s in splits)
    print(f"  {'class':<28}{head}{'total':>16}      (objects / images)")
    for c in CLASS_NAMES:
        cells = "".join(f"{f'{obj[s][c]} / {img[s][c]}':>16}" for s in splits)
        tot = f"{sum(obj[s][c] for s in splits)} / {sum(img[s][c] for s in splits)}"
        print(f"  {CLASS_ID[c]:>2} {c:<25}{cells}{tot:>16}")
    print("\ntruck decisions:")
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {r:<45} {c}")
    (out / "review_trucks.tsv").write_text("image\tclass\treason\twheels\tscore\tfill\n" + "\n".join(review) + "\n")
    print(f"\ntruck review list -> {out / 'review_trucks.tsv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="root folder of images, e.g. dataset/images (contains test/train/val)")
    ap.add_argument("--out", required=True, help="output folder (see layout above)")
    ap.add_argument("--splits", nargs="*", default=None,
                    help="only these splits, in this order (default: every folder under --images)")
    ap.add_argument("--by-class", choices=["link", "copy", "off"], default="link",
                    help="class folders: hard-link images (no extra space), copy them, or skip")
    ap.add_argument("--class-folders", choices=["primary", "every"], default="primary",
                    help="primary: each image in the folder of its largest object only; every: in each class it contains")
    ap.add_argument("--organize", action="store_true", help="rebuild by_class folders from existing labels and exit")
    ap.add_argument("--model", default="sam3.pt", help="sam3.pt or sam3.1_multiplex.pt")
    ap.add_argument("--format", choices=["det", "seg"], default="det", help="YOLO boxes (default) or YOLO polygons")
    ap.add_argument("--conf", type=float, default=0.25, help="SAM 3 detection threshold")
    ap.add_argument("--wheel-conf", type=float, default=0.30)
    ap.add_argument("--prompt-chunk", type=int, default=1,
                    help="text prompts per SAM 3 call; 1 fits an 8 GB GPU, raise it on bigger GPUs")
    ap.add_argument("--imgsz", type=int, default=1008, help="SAM 3 input size; 1008 is its native size (multiple of 14)")
    ap.add_argument("--edge-sliver", type=float, default=0.01,
                    help="drop vehicles cut by the image border whose box is below this fraction of the image")
    ap.add_argument("--min-size", type=float, default=10, help="drop vehicles whose box is smaller than this (px)")
    ap.add_argument("--limit", type=int, default=0, help="only process N images (pilot runs)")
    ap.add_argument("--vis", type=int, default=0, help="save N preview images (spread over the run) to OUT/<split>/_vis")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--summarize", action="store_true", help="print class counts per split from meta files and exit")
    args = ap.parse_args()

    global PROMPT_CHUNK
    PROMPT_CHUNK = args.prompt_chunk
    if args.summarize:
        summarize(Path(args.out))
        return
    if not args.images:
        ap.error("--images is required")
    if args.organize:
        organize(Path(args.images), Path(args.out), args.format, "copy" if args.by_class == "copy" else "link",
                 args.class_folders)
    else:
        run(args)


if __name__ == "__main__":
    main()