#!/usr/bin/env python3
"""
Auto-annotate a traffic video with SAM 3 (annotate_sam3.py pipeline) for YOLO training.

Three phases (default: all three)
  detect  GPU. SAM 3 on a keyframe every --every s (motion-gated), raw detections ->
          OUT/keyframes.jsonl, candidate training frames (one per --save-every s) -> OUT/_cand/.
          Resumable: re-run the same command and finished keyframes are skipped.
  build   CPU, seconds. Links keyframe detections into tracks using the WHOLE track (past and
          future), votes one class per vehicle (a truck that entered the frame as "bike" becomes
          truck), and writes only trustworthy training data:
            * vehicle on a good track -> labelled with the track's class
            * uncertain vehicle (seen once / class vote split / low score) -> greyed out in the
              training image and not labelled (no wrong label, no unlabelled vehicle)
            * uncertain vehicle overlapping a good one -> frame skipped
          Parked vehicles ARE labelled (leaving them out would teach the model they are background).
  render  CPU. Smooth preview video at full fps from confirmed tracks only: boxes interpolated
          between keyframes, never extrapolated, hidden when they sit on non-moving road.

Outputs (OUT = dataset/video_auto/<video name>)
  images/*.jpg, labels/*.txt, classes.yaml   training data (YOLO det, or --format seg)
  <video>_preview.mp4                        preview video
  keyframes.jsonl, report.json, _cand/       raw detections, stats, candidate frames

Usage
  # 60 s test
  python video_sam3.py VIDEO --start 5990 --duration 60
  # dataset from a long video: 30 s every 5 min (diverse scenes, ~1/10 of the GPU time)
  python video_sam3.py VIDEO --window 30 --window-every 300
  # re-run build/render with other settings (no GPU)
  python video_sam3.py VIDEO --start 5990 --duration 60 --phase build render --min-share 0.8
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import annotate_sam3 as A

RICKSHAW = "auto_rickshaw"   # appended as id 10, ids 0-9 unchanged

SHORT = {"bike": "bike", "car": "car", "bus": "bus", "lcv": "LCV", "van": "van",
         "truck_axle_unclassified": "truck", "truck_2_axle": "truck 2-axle", "truck_3_axle": "truck 3-axle",
         "truck_4_axle": "truck 4-axle", "truck_multi_axle": "truck 5+axle", RICKSHAW: "auto"}
COLORS = {  # BGR
    "bike": (255, 200, 0), "car": (0, 220, 0), "bus": (0, 140, 255), "lcv": (255, 0, 200), "van": (200, 255, 0),
    "truck_axle_unclassified": (0, 0, 255), "truck_2_axle": (60, 60, 255), "truck_3_axle": (0, 80, 230),
    "truck_4_axle": (40, 0, 200), "truck_multi_axle": (120, 0, 160), RICKSHAW: (0, 255, 255),
}
GREY = 114  # YOLO letterbox grey, used to blank out uncertain vehicles
# asked only on keyframes that contain a 'bike'; any overlap = evidence the two-wheeler is a bicycle
CYCLE_PROMPTS = ["bicycle", "person riding a bicycle"]


def add_rickshaw_class():
    if RICKSHAW in A.CLASS_NAMES:
        return
    A.CLASS_NAMES.append(RICKSHAW)
    A.CLASS_ID[RICKSHAW] = len(A.CLASS_NAMES) - 1
    A.VEHICLE_PROMPTS["auto rickshaw"] = RICKSHAW
    A.MIN_SCORE[RICKSHAW] = 0.35
    A.MIN_FILL[RICKSHAW] = 0.35


def family(cls):
    return "truck" if cls.startswith("truck") else cls


def group(cls):
    return 0 if cls == "bike" else 1


def area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def inside(a, b):
    """Fraction of box a lying inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(area(a), 1e-9)


def touches_edge(box, W, H, m=0.01):
    x1, y1, x2, y2 = box
    return x1 <= m * W or y1 <= m * H or x2 >= (1 - m) * W or y2 >= (1 - m) * H


# ---------------------------------------------------------------------------- motion
class Motion:
    def __init__(self, w, h, small_w=480):
        self.s = small_w / w
        self.size = (small_w, max(1, round(h * self.s)))
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.fg = None

    def update(self, frame):
        g = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fg = self.bg.apply(cv2.GaussianBlur(g, (5, 5), 0))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        self.fg = cv2.dilate(fg, self.kernel, iterations=2) > 0

    def active(self, min_blob):
        n, _, stats, _ = cv2.connectedComponentsWithStats(self.fg.astype(np.uint8), connectivity=8)
        return n > 1 and stats[1:, cv2.CC_STAT_AREA].max() >= min_blob

    def moving_frac(self, box):
        x1, y1, x2, y2 = (int(round(v * self.s)) for v in box)
        patch = self.fg[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
        return float(patch.mean()) if patch.size else 0.0


# ---------------------------------------------------------------------------- video helpers
class Video:
    def __init__(self, path):
        self.path = Path(path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.W, self.H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def frames(self, f0, f1, warm=0):
        """Yield (idx, frame) for f0-warm .. f1-1, reading sequentially (no per-frame seeking)."""
        cap = cv2.VideoCapture(str(self.path))
        s = max(0, f0 - warm)
        if s:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        idx, bad = s, 0
        while idx < f1:
            ok, fr = cap.read()
            if not ok:
                bad += 1
                if bad > 50:
                    break
                idx += 1
                continue
            bad = 0
            yield idx, fr
            idx += 1
        cap.release()


def windows(args, v: Video):
    f0 = int(args.start * v.fps)
    f1 = v.n if not args.duration else min(v.n, f0 + int(args.duration * v.fps))
    if not args.window:
        return [(f0, f1)]
    L, E = int(args.window * v.fps), int(args.window_every * v.fps)
    return [(s, min(s + L, f1)) for s in range(f0, f1, E)]


def progress(total, desc):
    try:
        from tqdm import tqdm
        return tqdm(total=total, desc=desc, unit="fr", smoothing=0.05)
    except ImportError:
        class _B:
            def update(self, n): pass
            def set_postfix(self, **k): pass
            def close(self): pass
        return _B()


# ---------------------------------------------------------------------------- phase 1: detect
def run_detect(args, out, v: Video, step):
    kf_path = out / "keyframes.jsonl"
    done = set()
    if kf_path.exists():
        for line in kf_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["frame"])
    wins = windows(args, v)
    todo = sum(1 for f0, f1 in wins for f in range(f0, f1, step) if f not in done)
    print(f"detect: {len(wins)} window(s), {todo} keyframes to do ({len(done)} already done)")
    if not todo:
        return
    (out / "_cand").mkdir(parents=True, exist_ok=True)
    kf = open(kf_path, "a")
    err = open(out / "errors.log", "a")
    tmp = out / "_keyframe.jpg"
    predictor, cfg = None, A.AxleCfg()
    warm = int(3 * v.fps)  # let the background model settle before the window starts
    bar = progress(sum(f1 - max(0, f0 - warm) for f0, f1 in wins), "detect")
    t0, n_sam, last_save = time.time(), 0, -1e9

    for f0, f1 in wins:
        if all(f in done for f in range(f0, f1, step)):
            bar.update(f1 - max(0, f0 - warm))
            continue
        motion = Motion(v.W, v.H)
        for idx, frame in v.frames(f0, f1, warm):
            motion.update(frame)
            bar.update(1)
            if idx < f0 or (idx - f0) % step or idx in done:
                continue
            rec = {"frame": idx, "t": round(idx / v.fps, 2), "objects": []}
            if not motion.active(args.min_blob):
                rec["gated"] = True
            else:
                if predictor is None:
                    predictor = A.build_predictor(args.model, args.conf, args.imgsz)
                cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                try:
                    dets, _ = A.annotate_image(predictor, tmp, cfg, args.wheel_conf, 10, 0.01)
                    cyc = []
                    if any(d["cls"] == "bike" for d in dets):  # image features are still loaded
                        cyc = A.query(predictor, CYCLE_PROMPTS)[0]
                    rec["objects"] = clean_dets(dets, cyc, motion, v, args)
                    n_sam += 1
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                    err.write(f"frame {idx}\t{rec['error']}\n{traceback.format_exc()}\n"); err.flush()
                    try:
                        import torch; torch.cuda.empty_cache()
                    except Exception:
                        pass
                if rec["objects"] and args.save_every and rec["t"] - last_save >= args.save_every:
                    rec["cand"] = f"{stem_of(v)}_f{idx:06d}"
                    cv2.imwrite(str(out / "_cand" / f"{rec['cand']}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    last_save = rec["t"]
            kf.write(json.dumps(rec) + "\n"); kf.flush()
            if n_sam % 20 == 0:
                bar.set_postfix(sam=n_sam, s_per_kf=f"{(time.time() - t0) / max(n_sam, 1):.1f}")
    bar.close()
    kf.close()
    tmp.unlink(missing_ok=True)
    dt = time.time() - t0
    print(f"detect: SAM 3 on {n_sam} keyframes in {dt/60:.1f} min ({dt/max(n_sam,1):.2f} s each)")


def clean_dets(dets, cyc, motion, v, args):
    dets = [d for d in dets if d["box"][3] - d["box"][1] >= args.min_rel_size * v.H]
    # one physical object, two labels (a 'bike' box inside an 'auto'): drop the smaller one when its
    # MASK lies inside the bigger one's mask (a bike in FRONT of a truck has its own pixels -> kept)
    dets.sort(key=lambda d: -area(d["box"]))
    keep = []
    for d in dets:
        m = d.get("mask")
        if m is not None and m.any() and any(
                k.get("mask") is not None and A.mask_overlap(m, k["mask"])[0] >= 0.7 for k in keep):
            continue
        keep.append(d)
    objs = []
    for d in keep:
        o = {"box": [round(float(x), 1) for x in d["box"]], "score": round(d["score"], 3), "cls": d["cls"],
             "moving": round(motion.moving_frac(d["box"]), 3), "edge": touches_edge(d["box"], v.W, v.H)}
        if d["cls"] == "bike":
            o["cyc"] = round(max([c["score"] for c in cyc if A.box_iou(d["box"], c["box"])[0, 0] > 0.3
                                  or inside(c["box"], d["box"]) >= 0.6 or inside(d["box"], c["box"]) >= 0.6],
                                 default=0.0), 3)
        if family(d["cls"]) == "truck":
            wb = d.get("wheel_boxes") or []
            o["n_wheels"] = int(d.get("n_wheels", 0) or 0)
            o["wheel_h"] = round(float(np.median([w[3] - w[1] for w in wb])), 1) if len(wb) else 0.0
            o["axle_reason"] = d.get("axle_reason", "")
        if args.format == "seg" and d.get("poly") is not None:
            o["poly"] = np.round(np.asarray(d["poly"], float), 5).tolist()
        objs.append(o)
    return objs


def stem_of(v: Video):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in v.path.stem)


# ---------------------------------------------------------------------------- phase 2: tracks
class Tracker:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.next_id = 0

    def match(self, prev, cur, gap):
        """Greedy prev -> cur matching at velocity-predicted positions; sets tid and v on cur."""
        used_p, used_c = set(), set()
        if prev and cur:
            P = np.array([d["box"] for d in prev], float)
            V = np.array([d.get("v") or [0, 0, 0, 0] for d in prev], float)
            known = np.array([d.get("v") is not None for d in prev])
            Pp = P + V * gap
            C = np.array([d["box"] for d in cur], float)
            iou = A.box_iou(Pp, C)
            pc, cc = (Pp[:, :2] + Pp[:, 2:]) / 2, (C[:, :2] + C[:, 2:]) / 2
            diag = np.hypot(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])[:, None]
            dist = np.linalg.norm(pc[:, None] - cc[None], axis=2) / np.maximum(diag, 1)
            cands = []
            for i in range(len(prev)):
                lim = 1.0 if known[i] else 2.0
                for j in range(len(cur)):
                    if group(prev[i]["cls"]) != group(cur[j]["cls"]):
                        # only allowed for a vehicle entering/leaving the frame: the partial view
                        # (e.g. truck front read as 'bike') lies inside the full one
                        a, b = Pp[i].tolist(), C[j].tolist()
                        small, big = (a, b) if area(a) < area(b) else (b, a)
                        if not ((prev[i]["edge"] or cur[j]["edge"]) and inside(small, big) >= 0.6):
                            continue
                        cands.append((0.5 + iou[i, j], i, j))
                        continue
                    if iou[i, j] > 0.1 or dist[i, j] < lim:
                        cands.append((iou[i, j] - 0.5 * dist[i, j] / lim, i, j))
            for _, i, j in sorted(cands, reverse=True):
                if i in used_p or j in used_c:
                    continue
                used_p.add(i); used_c.add(j)
                cur[j]["tid"] = prev[i]["tid"]
                vel = (C[j] - P[i]) / max(gap, 1)
                cur[j]["v"] = (0.5 * vel + 0.5 * V[i] if known[i] else vel).tolist()
        for j, d in enumerate(cur):
            if j not in used_c:
                d["tid"] = self.next_id
                self.next_id += 1


def load_keyframes(out):
    recs = {}
    for line in (out / "keyframes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["frame"]] = r
    return [recs[f] for f in sorted(recs)]


def build_tracks(recs, step, v: Video, args):
    tr = Tracker(v.W, v.H)
    tracks = defaultdict(list)
    prev, prev_f = [], None
    for r in recs:
        cur = r["objects"]
        for o in cur:
            o.pop("v", None)
        if prev_f is None or r["frame"] - prev_f > 1.5 * step or r.get("error"):
            prev = []
        tr.match(prev, cur, (r["frame"] - prev_f) if prev_f is not None else step)
        for o in cur:
            o["frame"] = r["frame"]
            tracks[o["tid"]].append(o)
        prev, prev_f = cur, r["frame"]

    # per-observation centre speed (px/frame) from neighbouring keyframes of the same track
    for obs in tracks.values():
        obs.sort(key=lambda o: o["frame"])
        c = [((o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2) for o in obs]
        seg = [np.hypot(c[k + 1][0] - c[k][0], c[k + 1][1] - c[k][1]) / max(obs[k + 1]["frame"] - obs[k]["frame"], 1)
               for k in range(len(obs) - 1)]
        for k, o in enumerate(obs):
            near = seg[max(k - 1, 0):k + 1]
            o["px_speed"] = float(np.mean(near)) if near else None

    info = {}
    for tid, obs in tracks.items():
        votes = defaultdict(float)
        for o in obs:
            votes[family(o["cls"])] += o["score"] * (0.5 if o["edge"] else 1.0)  # partial views count less
        fam = max(votes, key=votes.get)
        share = votes[fam] / sum(votes.values())
        best = max(o["score"] for o in obs)
        sp = [o["px_speed"] / max(o["box"][2] - o["box"][0], 1) * v.fps for o in obs if o["px_speed"] is not None]
        speed = float(np.median(sp)) if sp else None   # box widths per second
        reasons = []
        if len(obs) < args.min_hits:
            reasons.append("seen_once")
        if share < args.min_share:
            reasons.append("class_vote_split")
        if best < args.min_best:
            reasons.append("low_score")
        axle = None
        if fam == "bike":
            if max(o.get("cyc", 0.0) for o in obs) >= args.cyc_thr:
                reasons.append("maybe_bicycle")
            if speed is not None and speed < args.min_bike_speed:
                reasons.append("slow_two_wheeler")
        if fam == "truck":
            valid = [o for o in obs if axle_ok(o, args)]
            if valid:
                cnt = defaultdict(int)
                for o in valid:
                    cnt[o["cls"]] += 1
                top = max(cnt, key=cnt.get)
                if len(valid) >= 2 and cnt[top] / len(valid) >= args.axle_share:
                    axle = top
                else:
                    reasons.append("axle_count_unsure")
        label = (axle or A.UNCLASSIFIED) if fam == "truck" else fam
        info[tid] = dict(family=fam, label=label, axle=axle, share=share, hits=len(obs), best=best, speed=speed,
                         moving=max(o["moving"] for o in obs),
                         corrected=any(family(o["cls"]) != fam for o in obs),
                         reasons=reasons, good=not reasons)
    return tracks, info


def axle_ok(o, args):
    """Is this single axle reading trustworthy? Needs a side-view count, wheels big enough to
    see, and no motion blur (truck moving less than max_blur wheel heights per frame)."""
    if family(o["cls"]) != "truck" or o["cls"] == A.UNCLASSIFIED:
        return False
    wh = o.get("wheel_h", 0.0)
    if wh < args.min_wheel_px:
        return False
    return o.get("px_speed") is None or o["px_speed"] / wh <= args.max_blur


def final_cls(o, inf):
    """Class written to the label: the track's vote; trucks keep this frame's own axle reading
    (a front view stays truck_axle_unclassified, as in annotate_sam3.py)."""
    if inf["family"] != "truck":
        return inf["family"]
    if axle_ok(o, ARGS) and inf["axle"]:
        return inf["axle"]          # consensus of the track's trustworthy readings
    return A.UNCLASSIFIED           # front view / small / blurred / partial


def run_build(args, out, v: Video, recs, info):
    (out / "images").mkdir(exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    A.write_data_yaml(out)
    stats = defaultdict(int)
    per_cls = defaultdict(int)
    review = defaultdict(list)   # class or "_greyed" -> tiles
    for r in recs:
        name = r.get("cand")
        if not name:
            continue
        src = out / "_cand" / f"{name}.jpg"
        img_p, lab_p = out / "images" / f"{name}.jpg", out / "labels" / f"{name}.txt"
        good = [o for o in r["objects"] if info[o["tid"]]["good"] and o["score"] >= args.min_score]
        cand_img = cv2.imread(str(src)) if src.exists() else None
        bad = [o for o in r["objects"] if o not in good]
        clash = any(inside(g["box"], b["box"]) > 0.15 or inside(b["box"], g["box"]) > 0.15 for g in good for b in bad)
        if not good or clash or not src.exists():
            stats["frames_skipped"] += 1
            img_p.unlink(missing_ok=True); lab_p.unlink(missing_ok=True)  # stale output of an earlier build
            continue
        img = cand_img.copy()
        for b in bad:
            why = ",".join(info[b["tid"]]["reasons"]) or "low_score"
            review["_greyed"].append(tile(cand_img, b["box"], f"{r['frame']} {SHORT.get(b['cls'], b['cls'])}", why))
            x1, y1, x2, y2 = (int(round(c)) for c in b["box"])
            img[max(y1, 0):y2, max(x1, 0):x2] = GREY
            stats["vehicles_greyed"] += 1
        cv2.imwrite(str(img_p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for o in good:
            c = final_cls(o, info[o["tid"]])
            per_cls[c] += 1
            review[c].append(tile(cand_img, o["box"], f"{r['frame']} {SHORT.get(c, c)}"))
            stats["labels_corrected"] += c != o["cls"]
            lines.append(A.yolo_line(A.CLASS_ID[c], o, v.W, v.H, args.format))
        lab_p.write_text("\n".join(lines) + "\n")
        stats["frames_saved"] += 1
        stats["labels"] += len(lines)

    write_review(out, review)
    conf = [i for i in info.values() if i["hits"] >= args.min_hits]
    rep = dict(stats, tracks=len(info), tracks_confirmed=len(conf), tracks_good=sum(i["good"] for i in info.values()),
               tracks_class_corrected=sum(i["corrected"] and i["good"] for i in info.values()),
               labels_per_class=dict(sorted(per_cls.items(), key=lambda x: -x[1])),
               vehicles_per_class={k: sum(1 for i in info.values() if i["good"] and i["label"] == k)
                                   for k in A.CLASS_NAMES})
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"build: {rep['tracks_good']} good vehicle tracks ({rep['tracks_class_corrected']} had their class corrected "
          f"by the vote), {stats['frames_saved']} training frames saved, {stats['frames_skipped']} skipped, "
          f"{stats['vehicles_greyed']} uncertain vehicles greyed out, {stats['labels']} labels "
          f"({stats['labels_corrected']} fixed vs. raw SAM 3)")
    print("labels per class: " + ", ".join(f"{k}={n}" for k, n in rep["labels_per_class"].items()))
    why = defaultdict(int)
    for i in info.values():
        for x in i["reasons"]:
            why[x] += 1
    print("tracks not trusted: " + ", ".join(f"{k}={n}" for k, n in sorted(why.items(), key=lambda x: -x[1])))
    print(f"review sheets -> {out / 'review'}  (check every class sheet before training)")


def tile(img, box, text, why="", size=200):
    x1, y1, x2, y2 = box
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.8 + 10
    H, W = img.shape[:2]
    a, b, c, d = int(max(cx - s, 0)), int(max(cy - s, 0)), int(min(cx + s, W)), int(min(cy + s, H))
    crop = img[b:d, a:c].copy()
    cv2.rectangle(crop, (int(x1) - a, int(y1) - b), (int(x2) - a, int(y2) - b), (0, 255, 0), 2)
    t = cv2.resize(crop, (size, size))
    for k, line in enumerate([text, why]):
        if line:
            cv2.putText(t, line[:30], (3, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, line[:30], (3, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def write_review(out, review, cols=8, rows=6):
    d = out / "review"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.jpg"):   # sheets of an earlier build
        old.unlink()
    for name, tiles in review.items():
        n = cols * rows
        for k in range(0, len(tiles), n):
            part = tiles[k:k + n]
            part += [np.zeros_like(part[0])] * (-len(part) % cols)
            sheet = np.vstack([np.hstack(part[i:i + cols]) for i in range(0, len(part), cols)])
            cv2.imwrite(str(d / f"{name}_{k // n + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---------------------------------------------------------------------------- phase 3: render
def run_render(args, out, v: Video, step, tracks, info):
    show = {}
    for tid, inf in info.items():
        if inf["hits"] < args.min_hits or (not inf["good"] and not args.show_uncertain):
            continue
        if not args.all_vehicles and inf["moving"] < args.moving_min:
            continue
        show[tid] = inf
    items = defaultdict(list)  # frame -> [(box, tid, check_motion)]
    for tid in show:
        obs = sorted(tracks[tid], key=lambda o: o["frame"])
        for o in obs:
            items[o["frame"]].append((o["box"], tid, False))
        for a, b in zip(obs, obs[1:]):
            g = b["frame"] - a["frame"]
            if g > 1.5 * step:
                continue
            chk = a["moving"] >= args.moving_min and b["moving"] >= args.moving_min
            pa, pb = np.array(a["box"]), np.array(b["box"])
            for f in range(a["frame"] + 1, b["frame"]):
                t = (f - a["frame"]) / g
                items[f].append((((1 - t) * pa + t * pb).tolist(), tid, chk))

    ow = args.out_width or v.W
    scale = ow / v.W
    oh = round(v.H * scale) // 2 * 2
    tag = f"_{int(args.start)}s" if (args.start or args.duration) else ""
    mp4 = out / f"{stem_of(v)}{tag}_preview.mp4"
    wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), v.fps, (ow, oh))
    th = max(2, round(oh / 400))
    fs = max(0.45, oh / 1300)
    wins = windows(args, v)
    bar = progress(sum(f1 - f0 for f0, f1 in wins), "render")
    for f0, f1 in wins:
        motion = Motion(v.W, v.H)
        for idx, frame in v.frames(f0, f1, int(3 * v.fps)):
            motion.update(frame)
            if idx < f0:
                continue
            bar.update(1)
            todo = [(b, t) for b, t, chk in items.get(idx, []) if not chk or motion.moving_frac(b) >= 0.02]
            if args.skip_idle and not todo:
                continue
            im = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA) if scale != 1 else frame
            for box, tid in todo:
                inf = show[tid]
                col = COLORS.get(inf["label"], (255, 255, 255)) if inf["good"] else (160, 160, 160)
                text = SHORT.get(inf["label"], inf["label"]) + ("" if inf["good"] else " ?")
                x1, y1, x2, y2 = (int(c * scale) for c in box)
                cv2.rectangle(im, (x1, y1), (x2, y2), col, th)
                (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                ty = y1 - 4 if y1 - tht - 8 > 0 else y1 + tht + 8
                cv2.rectangle(im, (x1, ty - tht - 4), (x1 + tw + 6, ty + base - 2), col, -1)
                cv2.putText(im, text, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
            wr.write(im)
    bar.close()
    wr.release()
    print(f"render: preview -> {mp4}")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="output folder (default: dataset/video_auto/<video name>)")
    ap.add_argument("--phase", nargs="+", choices=["detect", "build", "render"], default=["detect", "build", "render"])
    # what to process
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to process (0 = to the end)")
    ap.add_argument("--window", type=float, default=0.0, help="only process WINDOW s out of every --window-every s")
    ap.add_argument("--window-every", type=float, default=300.0)
    ap.add_argument("--every", type=float, default=0.5, help="seconds between SAM 3 keyframes")
    ap.add_argument("--min-blob", type=int, default=120, help="motion blob (px at 480 wide) needed to run SAM 3")
    # detection
    ap.add_argument("--model", default="sam3.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--wheel-conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=1008)
    ap.add_argument("--min-rel-size", type=float, default=0.03, help="ignore boxes shorter than this x frame height")
    ap.add_argument("--no-rickshaw", action="store_true", help="do not add the auto_rickshaw class (id 10)")
    ap.add_argument("--distractors", nargs="*", default=[],
                    help="never labelled; a vehicle that is mostly one of these is dropped")
    # training-data quality
    ap.add_argument("--save-every", type=float, default=2.0, help="candidate training frame every N s")
    ap.add_argument("--format", choices=["det", "seg"], default="det")
    ap.add_argument("--min-hits", type=int, default=2, help="keyframes a vehicle must be seen on")
    ap.add_argument("--min-share", type=float, default=0.7, help="class vote share needed to trust a track")
    ap.add_argument("--min-best", type=float, default=0.5, help="best SAM 3 score a track needs")
    ap.add_argument("--min-score", type=float, default=0.3, help="min score of the single detection to label it")
    ap.add_argument("--cyc-thr", type=float, default=0.25,
                    help="bike track is greyed if any keyframe has bicycle evidence >= this")
    ap.add_argument("--min-bike-speed", type=float, default=1.2,
                    help="two-wheelers slower than this (box widths/s: walking, pushed, parked) are greyed")
    ap.add_argument("--min-wheel-px", type=float, default=40, help="axle count needs wheels at least this tall (px)")
    ap.add_argument("--max-blur", type=float, default=0.2,
                    help="axle count needs truck motion <= this many wheel heights per frame")
    ap.add_argument("--axle-share", type=float, default=0.8, help="agreement needed among a truck's axle readings")
    # preview
    ap.add_argument("--out-width", type=int, default=1280, help="preview width (0 = original)")
    ap.add_argument("--skip-idle", action="store_true", help="leave frames without vehicles out of the preview")
    ap.add_argument("--all-vehicles", action="store_true", help="also draw parked vehicles in the preview")
    ap.add_argument("--show-uncertain", action="store_true", help="draw uncertain tracks in grey with '?'")
    ap.add_argument("--moving-min", type=float, default=0.08)
    args = ap.parse_args()
    global ARGS
    ARGS = args

    if not args.no_rickshaw:
        add_rickshaw_class()
    A.DISTRACTOR_PROMPTS = list(args.distractors)
    A.DISTRACTOR_CHECK_BELOW = 1.01  # always check: a confident 'motorcycle' can still be a bicycle

    v = Video(args.video)
    out = Path(args.out) if args.out else Path("dataset/video_auto") / stem_of(v)
    out.mkdir(parents=True, exist_ok=True)
    step = max(1, round(args.every * v.fps))
    print(f"{v.path.name}: {v.W}x{v.H} @ {v.fps:.2f} fps, {v.n/v.fps/3600:.2f} h; keyframe every {step} frames -> {out}")

    t0 = time.time()
    if "detect" in args.phase:
        run_detect(args, out, v, step)
    if "build" in args.phase or "render" in args.phase:
        lo, hi = windows(args, v)[0][0], windows(args, v)[-1][1]
        recs = [r for r in load_keyframes(out) if lo <= r["frame"] < hi]
        tracks, info = build_tracks(recs, step, v, args)
        if "build" in args.phase:
            run_build(args, out, v, recs, info)
        if "render" in args.phase:
            run_render(args, out, v, step, tracks, info)
    print(f"total {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
