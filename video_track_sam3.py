#!/usr/bin/env python3
"""
Auto-annotate traffic video for YOLO training with SAM 3 VIDEO tracking.

Why this design: SAM 3 tracks every vehicle on EVERY frame (exact boxes, stable IDs, fast bikes
included). The class is decided once per vehicle from many frames, so a partial / blurred view
can't give it a wrong label.

Phases (default: all)
  track     GPU  SAM3VideoSemanticPredictor, prompt "vehicle", every frame of each clip
                 -> OUT/clips/<clip>/tracks.jsonl, frames every --label-every s -> frames/*.jpg
  classify  GPU  on those frames: annotate_sam3 image pipeline (classes + truck axle logic) and
                 a bicycle check -> classify.jsonl
  build     CPU  per track: class vote, bicycle vs motorbike, truck axle consensus, duplicate IDs
                 merged. Writes labels for trusted vehicles; uncertain ones are greyed out in the
                 image (no wrong label, no unlabelled vehicle). Review sheets per class.
  render    CPU  preview video: every tracked vehicle on every frame (trusted = colour,
                 uncertain = grey with '?')

Classes: annotate_sam3 ids 0-9, + 10 auto_rickshaw, + 11 bicycle.

Usage
  # test one 30 s clip
  python video_track_sam3.py VIDEO --start 5990 --duration 30
  # dataset: a 30 s clip every 10 min over the whole video (resumable: re-run the same command)
  python video_track_sam3.py VIDEO --clip 30 --clip-every 600
  # change trust settings and rebuild in seconds (no GPU)
  python video_track_sam3.py VIDEO --clip 30 --clip-every 600 --phase build render --min-share 0.8
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import annotate_sam3 as A
import video_sam3 as V   # shared helpers: Video, tile/write_review, SHORT, COLORS, geometry

BICYCLE = "bicycle"
CYCLE_PROMPTS = ["bicycle", "person riding a bicycle"]
V.SHORT[BICYCLE] = "cycle"
V.COLORS[BICYCLE] = (180, 105, 255)


def add_classes():
    V.add_rickshaw_class()                      # id 10
    if BICYCLE not in A.CLASS_NAMES:            # id 11 (decided from bicycle evidence, not a prompt)
        A.CLASS_NAMES.append(BICYCLE)
        A.CLASS_ID[BICYCLE] = len(A.CLASS_NAMES) - 1


def clips(args, v):
    f0 = int(args.start * v.fps)
    f1 = v.n if not args.duration else min(v.n, f0 + int(args.duration * v.fps))
    L = int(args.clip * v.fps)
    E = int(args.clip_every * v.fps) if args.clip_every else L
    return [(s, min(s + L, f1)) for s in range(f0, f1, E)]


def clip_dir(out, f0):
    return out / "clips" / f"c{f0:07d}"


# ---------------------------------------------------------------------------- phase: track
def run_track(args, out, v, todo, label_step):
    todo = [c for c in todo if not (clip_dir(out, c[0]) / "tracks.jsonl").exists()]
    print(f"track: {len(todo)} clip(s) to do")
    if not todo:
        return
    import torch
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.models.sam import SAM3VideoSemanticPredictor

    ov = dict(conf=args.conf, task="segment", mode="predict", model=args.model, imgsz=args.imgsz, verbose=False, save=False)
    if "quantize" in DEFAULT_CFG_DICT:
        ov["quantize"] = 16
    else:
        ov["half"] = True
    pred = SAM3VideoSemanticPredictor(overrides=ov)
    for ci, (f0, f1) in enumerate(todo, 1):
        cd = clip_dir(out, f0)
        (cd / "frames").mkdir(parents=True, exist_ok=True)
        clip = cd / "clip.avi"   # near-lossless MJPG copy of the clip, deleted afterwards
        wr = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), v.fps, (v.W, v.H))
        wr.set(cv2.VIDEOWRITER_PROP_QUALITY, 97)
        for _, fr in v.frames(f0, f1):
            wr.write(fr)
        wr.release()

        t0, k = time.time(), 0
        torch.cuda.reset_peak_memory_stats()
        tmp = cd / "tracks.tmp"
        try:
            with open(tmp, "w") as f:
                for r in pred(source=str(clip), text=list(args.track_prompt), stream=True):
                    fi = f0 + k
                    objs = []
                    b = r.boxes
                    if b is not None and len(b) and b.id is not None:
                        for (x1, y1, x2, y2), i, c in zip(b.xyxy.cpu().numpy(), b.id.cpu().numpy(), b.conf.cpu().numpy()):
                            objs.append([int(i), round(float(x1), 1), round(float(y1), 1), round(float(x2), 1),
                                         round(float(y2), 1), round(float(c), 3)])
                    f.write(json.dumps({"f": fi, "o": objs}) + "\n")
                    if k % label_step == 0:
                        cv2.imwrite(str(cd / "frames" / f"{fi:07d}.jpg"), r.orig_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    k += 1
                    if k % 50 == 0:
                        print(f"  clip {ci}/{len(todo)} @ {f0/v.fps/60:.1f} min: {k}/{f1-f0} frames, "
                              f"{(time.time()-t0)/k:.2f} s/frame, GPU peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB",
                              flush=True)
            tmp.replace(cd / "tracks.jsonl")
        except Exception as e:
            (out / "errors.log").open("a").write(f"track clip {f0}: {type(e).__name__}: {e}\n{traceback.format_exc()}\n")
            print(f"  clip {f0} FAILED: {e} (see errors.log); continuing")
            torch.cuda.empty_cache()
        finally:
            clip.unlink(missing_ok=True)
        print(f"  clip {ci}/{len(todo)} done: {k} frames in {(time.time()-t0)/60:.1f} min")
    del pred
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------- phase: classify
def run_classify(args, out, v, todo):
    jobs = []
    for f0, _ in todo:
        cd = clip_dir(out, f0)
        if not (cd / "tracks.jsonl").exists():
            continue
        done = set()
        cf = cd / "classify.jsonl"
        if cf.exists():
            done = {json.loads(l)["f"] for l in cf.read_text().splitlines() if l.strip()}
        for p in sorted((cd / "frames").glob("*.jpg")):
            if int(p.stem) not in done:
                jobs.append((cd, p))
    print(f"classify: {len(jobs)} frame(s) to do")
    if not jobs:
        return
    pred, cfg = A.build_predictor(args.model, args.conf, args.imgsz), A.AxleCfg()
    t0 = time.time()
    for k, (cd, p) in enumerate(jobs, 1):
        try:
            dets, _ = A.annotate_image(pred, p, cfg, args.wheel_conf, 10, 0.01)
            cyc = A.query(pred, CYCLE_PROMPTS)[0]
        except Exception as e:
            (out / "errors.log").open("a").write(f"classify {p}: {type(e).__name__}: {e}\n")
            continue
        rec = {"f": int(p.stem), "dets": [], "cyc": [[round(float(x), 1) for x in c["box"]] + [round(c["score"], 3)] for c in cyc]}
        for d in dets:
            o = {"box": [round(float(x), 1) for x in d["box"]], "score": round(d["score"], 3), "cls": d["cls"]}
            if V.family(d["cls"]) == "truck":
                wb = d.get("wheel_boxes") or []
                o["wheel_h"] = round(float(np.median([w[3] - w[1] for w in wb])), 1) if len(wb) else 0.0
                o["axle_reason"] = d.get("axle_reason", "")
            rec["dets"].append(o)
        with open(cd / "classify.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if k % 20 == 0 or k == len(jobs):
            el = time.time() - t0
            print(f"  classify {k}/{len(jobs)}  {el/k:.2f} s/frame, ~{el/k*(len(jobs)-k)/60:.0f} min left", flush=True)
    del pred
    gc.collect()


# ---------------------------------------------------------------------------- phase: build
def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def load_clip(cd):
    T = defaultdict(dict)   # tid -> {frame: (box, conf)}
    for line in (cd / "tracks.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            for o in r["o"]:
                T[o[0]][r["f"]] = (o[1:5], o[5])
    C = {}
    if (cd / "classify.jsonl").exists():
        for line in (cd / "classify.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                C[r["f"]] = r
    return T, C


def px_speed(tr, f):
    """Centre motion in px/frame around frame f."""
    c = center(tr[f][0])
    s = [np.hypot(*(np.subtract(center(tr[g][0]), c))) / abs(g - f) for g in (f - 2, f - 1, f + 1, f + 2) if g in tr]
    return float(np.mean(s)) if s else None


def find_duplicates(T):
    """Two IDs on one vehicle: boxes overlap (IoU >= 0.5) on most shared frames -> drop the weaker."""
    dup, ids = set(), sorted(T)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            co = T[a].keys() & T[b].keys()
            if len(co) < 3:
                continue
            hit = sum(A.box_iou(T[a][f][0], T[b][f][0])[0, 0] >= 0.5 for f in co)
            if hit / len(co) >= 0.5:
                sa = len(T[a]) * np.mean([c for _, c in T[a].values()])
                sb = len(T[b]) * np.mean([c for _, c in T[b].values()])
                dup.add(b if sa >= sb else a)
    return dup


def best_match(box, dets, thr=0.4):
    best, bi = None, thr
    for d in dets:
        iou = A.box_iou(box, d["box"])[0, 0]
        if iou >= bi:
            best, bi = d, iou
    return best


def cyc_evidence(box, cyc):
    s = 0.0
    for c in cyc:
        cb = c[:4]
        if A.box_iou(box, cb)[0, 0] > 0.3 or V.inside(cb, box) >= 0.6 or V.inside(box, cb) >= 0.6:
            s = max(s, c[4])
    return s


def axle_ok(reading, speed, args):
    if not reading or V.family(reading["cls"]) != "truck" or reading["cls"] == A.UNCLASSIFIED:
        return False
    wh = reading.get("wheel_h", 0.0)
    return wh >= args.min_wheel_px and (speed is None or speed / wh <= args.max_blur)


def judge_tracks(T, C, dup, v, args):
    info = {}
    for tid, tr in T.items():
        if tid in dup:
            continue
        reasons, votes = [], defaultdict(float)
        readings = {}           # frame -> matched image-pipeline det
        n_c = n_bic = 0
        for f, (box, _) in tr.items():
            if f not in C or box[3] - box[1] < args.min_rel_size * v.H:
                continue
            n_c += 1
            d = best_match(box, C[f]["dets"])
            if d:
                readings[f] = d
                votes[V.family(d["cls"])] += d["score"] * (0.5 if V.touches_edge(box, v.W, v.H) else 1.0)
            if cyc_evidence(box, C[f]["cyc"]) >= args.cyc_thr:
                n_bic += 1
        sp = [px_speed(tr, f) / max(tr[f][0][2] - tr[f][0][0], 1) * v.fps for f in tr if px_speed(tr, f) is not None]
        speed = float(np.median(sp)) if sp else 0.0       # box widths per second
        fam = max(votes, key=votes.get) if votes else None
        share = votes[fam] / sum(votes.values()) if votes else 0.0
        bic_frac = n_bic / n_c if n_c else 0.0
        label, axle = fam, None

        if len(tr) < args.min_frames:
            reasons.append("short_track")
        if n_c == 0:
            reasons.append("never_classified")
        elif fam in (None, "bike") and bic_frac >= args.bicycle_frac:
            label = BICYCLE                                   # cyclist (ridden or pushed)
        elif fam is None:
            reasons.append("no_class")
        else:
            if len(readings) < 2:
                reasons.append("too_few_class_frames")
            if share < args.min_share:
                reasons.append("class_vote_split")
            if fam == "bike":
                if bic_frac > args.moto_max_bic:
                    reasons.append("bike_or_bicycle")
                if speed < args.min_bike_speed:
                    reasons.append("slow_two_wheeler")        # pushed cycle / walking / parked
            if fam == "truck":
                ok = [d["cls"] for f, d in readings.items() if axle_ok(d, px_speed(tr, f), args)]
                if ok:
                    top = max(set(ok), key=ok.count)
                    if len(ok) >= 2 and ok.count(top) / len(ok) >= args.axle_share:
                        axle = top
                    else:
                        reasons.append("axle_count_unsure")
                label = axle or A.UNCLASSIFIED
        top = [d["score"] for d in readings.values() if V.family(d["cls"]) == fam]
        info[tid] = dict(label=label or "vehicle", family=fam, axle=axle, readings=readings, share=round(share, 2),
                         bic_frac=round(bic_frac, 2), speed=round(speed, 2), frames=len(tr), n_c=n_c,
                         n_top=len(top), top_mean=round(float(np.mean(top)), 3) if top else 0.0,
                         reasons=reasons, good=not reasons)
    return info


# ---------------------------------------------------------------------------- "sure only" annotation
def track_sharpness(cd, T, v, f0, f1):
    """Edge sharpness (Laplacian variance of a 96x96 crop) of every tracked box; cached per clip.
    Separates readable vehicles (~40-100) from headlight glare / motion-blur smears (~10-25)."""
    cache = cd / "sharpness.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return {int(t): {int(f): x for f, x in d.items()} for t, d in raw.items()}
    per_f = defaultdict(list)
    for tid, tr in T.items():
        for f, (b, _) in tr.items():
            per_f[f].append((tid, b))
    out = defaultdict(dict)
    for f, fr in v.frames(f0, f1):
        if f not in per_f:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        for tid, b in per_f[f]:
            x1, y1, x2, y2 = (int(max(0, c)) for c in b)
            patch = g[y1:y2, x1:x2]
            if patch.size < 64:
                out[tid][f] = 0.0
                continue
            out[tid][f] = round(float(cv2.Laplacian(cv2.resize(patch, (96, 96)), cv2.CV_64F).var()), 1)
    cache.write_text(json.dumps({str(t): {str(f): x for f, x in d.items()} for t, d in out.items()}))
    return out


def judge_sure(T, C, v, args, label_step, sharp=None):
    """
    Label a vehicle ONLY on frames where every check is passed; everything else is left for human
    annotators (todo). Returns (info, sure) with sure[tid] = {frame: class}.
    """
    dup = find_duplicates(T)
    info = judge_tracks(T, C, dup, v, args)
    per_f = defaultdict(list)                       # frame -> [(tid, box)] of all kept tracks
    for tid in info:
        for f, (b, _) in T[tid].items():
            per_f[f].append((tid, b))
    cframes = np.array(sorted(C)) if C else np.array([], int)

    def nearest_cf(f):
        if not len(cframes):
            return None
        g = int(cframes[np.argmin(np.abs(cframes - f))])
        return g if abs(g - f) <= label_step else None

    sure = {}
    for tid, inf in info.items():
        tr, fam, lab = T[tid], inf["family"], inf["label"]
        why = list(inf["reasons"])
        if lab == BICYCLE:
            if inf["bic_frac"] < args.sure_bic or inf["n_c"] < args.sure_readings:
                why.append("bicycle_not_certain")
        else:
            if inf["share"] < args.sure_share:
                why.append("class_not_certain")
            if inf["n_top"] < args.sure_readings:
                why.append("too_few_class_checks")
            if inf["top_mean"] < args.sure_score:
                why.append("low_class_score")
            if fam == "bike" and inf["bic_frac"] > 0.0:
                why.append("maybe_bicycle")
            if fam == "truck" and not inf["axle"]:
                why.append("axle_count_needs_human")
        sh = (sharp or {}).get(tid, {})
        if sh and np.median(list(sh.values())) < args.sure_sharp:
            why.append("blurred_or_glare")
        inf["sure_reasons"] = why
        if why:
            sure[tid] = {}
            continue

        ok_frames = {}
        for f in sorted(tr):
            box, conf = tr[f]
            if conf < args.sure_conf or V.touches_edge(box, v.W, v.H, 0.01):
                continue
            if sh.get(f, 0.0) < args.sure_sharp_frame:
                continue                                          # this frame is a smear / glare
            if box[3] - box[1] < args.min_rel_size * v.H:
                continue
            if (f - 1) not in tr or (f + 1) not in tr:          # first/last frame of a track
                continue
            a0 = V.area(box)
            if any(not (1 / args.sure_size_jump <= V.area(tr[g][0]) / max(a0, 1) <= args.sure_size_jump) for g in (f - 1, f + 1)):
                continue                                          # box jumped / drifted
            if any(t != tid and (A.box_iou(box, b)[0, 0] > 0.1 or V.inside(b, box) > 0.3 or V.inside(box, b) > 0.3)
                   for t, b in per_f[f]):
                continue                                          # overlapping another vehicle
            g = nearest_cf(f)
            if g is None or g not in tr:
                continue
            if lab == BICYCLE:
                if cyc_evidence(tr[g][0], C[g]["cyc"]) < args.cyc_thr:
                    continue
                d = inf["readings"].get(g)
                if d and V.family(d["cls"]) != "bike":
                    continue
                cls = BICYCLE
            else:
                d = inf["readings"].get(g)
                if not d or V.family(d["cls"]) != fam or d["score"] < args.sure_score:
                    continue                                      # this view didn't confirm the class
                if fam == "truck":
                    if not axle_ok(d, px_speed(tr, g), args) or d["cls"] != inf["axle"]:
                        continue                                  # axles not countable in this view
                    cls = inf["axle"]
                else:
                    cls = fam
            ok_frames[f] = cls
        # keep only runs of >= sure_run consecutive sure frames
        keep, run = {}, []
        for f in sorted(ok_frames) + [None]:
            if run and (f is None or f != run[-1] + 1):
                if len(run) >= args.sure_run:
                    keep.update({x: ok_frames[x] for x in run})
                run = []
            if f is not None:
                run.append(f)
        sure[tid] = keep
        if not keep:
            inf["sure_reasons"] = ["no_stable_frames"]
    return info, sure


def todo_ranges(tr, sure_frames):
    """Contiguous frame ranges of a track that are NOT auto-labelled."""
    rng, cur = [], None
    for f in sorted(tr):
        if f in sure_frames:
            cur = None
            continue
        if cur and f == cur[1] + 1:
            cur[1] = f
        else:
            cur = [f, f]
            rng.append(cur)
    return rng


def run_export(args, out, v, todo, label_step):
    """Every frame + YOLO labels of SURE boxes only; todo.csv lists what annotators must do."""
    ex = out / "export"
    stats, per_cls = defaultdict(int), defaultdict(int)
    stem = V.stem_of(v)
    names = "\n".join(A.CLASS_NAMES) + "\n"
    rows = ["clip,track_id,first_frame,last_frame,first_time_s,last_time_s,n_frames,suggested_class,reason"]
    for f0, f1 in todo:
        cd = clip_dir(out, f0)
        if not (cd / "tracks.jsonl").exists():
            continue
        T, C = load_clip(cd)
        info, sure = judge_sure(T, C, v, args, label_step, track_sharpness(cd, T, v, f0, f1))
        ed = ex / cd.name
        (ed / "images").mkdir(parents=True, exist_ok=True)
        (ed / "labels").mkdir(parents=True, exist_ok=True)
        (ed / "classes.txt").write_text(names)
        A.write_data_yaml(ed)
        per_f = defaultdict(list)
        for tid, s in sure.items():
            for f, c in s.items():
                per_f[f].append((T[tid][f][0], c))
        for tid, inf in info.items():
            for a, b in todo_ranges(T[tid], sure[tid]):
                reason = ";".join(inf["sure_reasons"]) or "unstable_or_partial_view"
                rows.append(f"{cd.name},{tid},{a},{b},{a/v.fps:.2f},{b/v.fps:.2f},{b-a+1},{inf['label']},{reason}")
                stats["todo_box_frames"] += b - a + 1
        for f, fr in v.frames(f0, f1):
            if (f - f0) % args.export_step:
                continue
            name = f"{stem}_f{f:07d}"
            cv2.imwrite(str(ed / "images" / f"{name}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [A.yolo_line(A.CLASS_ID[c], {"box": b}, v.W, v.H, "det") for b, c in per_f.get(f, [])]
            for _, c in per_f.get(f, []):
                per_cls[c] += 1
            (ed / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats["frames"] += 1
            stats["sure_boxes"] += len(lines)
        stats["tracks"] += len(info)
        stats["tracks_with_auto_labels"] += sum(1 for s in sure.values() if s)
    (ex / "todo.csv").write_text("\n".join(rows) + "\n")
    print(f"export: {stats['frames']} frames, {stats['sure_boxes']} auto labels (sure only) on "
          f"{stats['tracks_with_auto_labels']}/{stats['tracks']} vehicles; "
          f"{stats['todo_box_frames']} vehicle-frames left for annotators -> {ex / 'todo.csv'}")
    print("auto labels per class: " + ", ".join(f"{k}={n}" for k, n in sorted(per_cls.items(), key=lambda x: -x[1])))


def dashed_rect(im, p1, p2, col, th, dash=10):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // dash))
        for k in range(0, n, 2):
            s = (int(a[0] + (b[0] - a[0]) * k / n), int(a[1] + (b[1] - a[1]) * k / n))
            e = (int(a[0] + (b[0] - a[0]) * min(k + 1, n) / n), int(a[1] + (b[1] - a[1]) * min(k + 1, n) / n))
            cv2.line(im, s, e, col, th)


def frame_cls(inf, tr, f, args):
    """Class written for this vehicle on frame f."""
    if inf["family"] != "truck" or inf["label"] == BICYCLE:
        return inf["label"]
    d = inf["readings"].get(f)
    if inf["axle"] and axle_ok(d, px_speed(tr, f), args):
        return inf["axle"]
    return A.UNCLASSIFIED      # front view / small / blurred / partial / no reading on this frame


def run_build(args, out, v, todo):
    (out / "images").mkdir(exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    A.write_data_yaml(out)
    stats, per_cls, why = defaultdict(int), defaultdict(int), defaultdict(int)
    review = defaultdict(list)
    stem = V.stem_of(v)
    for f0, _ in todo:
        cd = clip_dir(out, f0)
        if not (cd / "tracks.jsonl").exists():
            continue
        T, C = load_clip(cd)
        dup = find_duplicates(T)
        info = judge_tracks(T, C, dup, v, args)
        (cd / "tracks_judged.json").write_text(json.dumps(
            {str(k): {x: y for x, y in i.items() if x != "readings"} for k, i in info.items()}, indent=1))
        stats["tracks"] += len(info)
        stats["tracks_trusted"] += sum(i["good"] for i in info.values())
        stats["duplicate_ids_merged"] += len(dup)
        for i in info.values():
            for x in i["reasons"]:
                why[x] += 1
        for f in sorted(C):
            src = cd / "frames" / f"{f:07d}.jpg"
            name = f"{stem}_f{f:07d}"
            img_p, lab_p = out / "images" / f"{name}.jpg", out / "labels" / f"{name}.txt"
            img = cv2.imread(str(src))
            if img is None:
                continue
            good, bad = [], []
            for tid, inf in info.items():
                if f not in T[tid]:
                    continue
                box = T[tid][f][0]
                if box[3] - box[1] < args.min_rel_size * v.H:
                    bad.append((box, "too_small", tid))
                elif inf["good"]:
                    good.append((box, frame_cls(inf, T[tid], f, args), tid))
                else:
                    bad.append((box, ",".join(inf["reasons"]), tid))
            tracked = [b for b, _, _ in good + bad]
            for d in C[f]["dets"]:   # seen by the image pipeline but not tracked -> can't trust it
                if not any(A.box_iou(d["box"], b)[0, 0] > 0.3 or V.inside(d["box"], b) > 0.6 for b in tracked):
                    bad.append((d["box"], "untracked", None))
            clash = any(V.inside(g, b) > 0.15 or V.inside(b, g) > 0.15 for g, _, _ in good for b, r, _ in bad
                        if r != "too_small")
            if not good or clash:
                stats["frames_skipped_clash" if clash else "frames_skipped_empty"] += 1
                img_p.unlink(missing_ok=True); lab_p.unlink(missing_ok=True)
                continue
            clean = img.copy()
            for b, r, tid in bad:
                x1, y1, x2, y2 = (int(round(c)) for c in b)
                clean[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = V.GREY
                stats["vehicles_greyed"] += 1
                if r != "too_small":
                    review["_greyed"].append(V.tile(img, b, f"{f} id{tid}", r))
            lines = []
            for b, c, tid in good:
                per_cls[c] += 1
                lines.append(A.yolo_line(A.CLASS_ID[c], {"box": b}, v.W, v.H, "det"))
                review[c].append(V.tile(img, b, f"{f} id{tid} {V.SHORT.get(c, c)}"))
            cv2.imwrite(str(img_p), clean, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lab_p.write_text("\n".join(lines) + "\n")
            stats["frames_saved"] += 1
            stats["labels"] += len(lines)
    V.write_review(out, review)
    rep = dict(stats, labels_per_class=dict(sorted(per_cls.items(), key=lambda x: -x[1])),
               untrusted_reasons=dict(sorted(why.items(), key=lambda x: -x[1])))
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"build: {stats['tracks_trusted']}/{stats['tracks']} vehicle tracks trusted "
          f"({stats['duplicate_ids_merged']} duplicate IDs merged); {stats['frames_saved']} frames saved, "
          f"{stats['frames_skipped_clash']} skipped (uncertain vehicle overlapping a labelled one); "
          f"{stats['labels']} labels, {stats['vehicles_greyed']} greyed")
    print("labels per class: " + ", ".join(f"{k}={n}" for k, n in rep["labels_per_class"].items()))
    print("untrusted tracks: " + ", ".join(f"{k}={n}" for k, n in rep["untrusted_reasons"].items()))
    print(f"review sheets -> {out / 'review'}")


# ---------------------------------------------------------------------------- phase: render
def run_render(args, out, v, todo, label_step):
    """Preview: auto labels (sure) = solid colour; everything else = grey dashed 'TODO' for annotators."""
    ow = args.out_width or v.W
    s = ow / v.W
    oh = round(v.H * s) // 2 * 2
    mp4 = out / f"{V.stem_of(v)}_preview.mp4"
    wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), v.fps, (ow, oh))
    th, fs = max(2, round(oh / 400)), max(0.45, oh / 1300)
    for f0, f1 in todo:
        cd = clip_dir(out, f0)
        if not (cd / "tracks.jsonl").exists():
            continue
        T, C = load_clip(cd)
        info, sure = judge_sure(T, C, v, args, label_step, track_sharpness(cd, T, v, f0, f1))
        per_f = defaultdict(list)
        for tid in info:
            for f, (b, _) in T[tid].items():
                per_f[f].append((b, tid))
        for f, fr in v.frames(f0, f1):
            im = cv2.resize(fr, (ow, oh), interpolation=cv2.INTER_AREA) if s != 1 else fr
            for b, tid in per_f.get(f, []):
                c = sure[tid].get(f)
                x1, y1, x2, y2 = (int(q * s) for q in b)
                if c:
                    col, text = V.COLORS.get(c, (255, 255, 255)), V.SHORT.get(c, c)
                    cv2.rectangle(im, (x1, y1), (x2, y2), col, th)
                else:
                    col, text = (150, 150, 150), "TODO " + V.SHORT.get(info[tid]["label"], info[tid]["label"])
                    dashed_rect(im, (x1, y1), (x2, y2), col, max(1, th - 1))
                (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                ty = y1 - 4 if y1 - tht - 8 > 0 else y1 + tht + 8
                cv2.rectangle(im, (x1, ty - tht - 4), (x1 + tw + 6, ty + base - 2), col, -1)
                cv2.putText(im, text, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
            wr.write(im)
    wr.release()
    print(f"render: preview -> {mp4}  (solid colour = auto label, grey dashed TODO = for annotators)")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="default: dataset/video_track/<video name>")
    ap.add_argument("--phase", nargs="+", choices=["track", "classify", "export", "build", "render"],
                    default=["track", "classify", "export", "render"],
                    help="export = sure-only labels for annotators (default); build = old greyed training set")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0, help="0 = to the end")
    ap.add_argument("--clip", type=float, default=30.0, help="clip length (s)")
    ap.add_argument("--clip-every", type=float, default=0.0, help="start a clip every N s (0 = back to back)")
    ap.add_argument("--label-every", type=float, default=0.5, help="training frame (and class check) every N s")
    ap.add_argument("--track-prompt", nargs="+", default=["vehicle"])
    ap.add_argument("--model", default="sam3.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--wheel-conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=1008)
    # trust rules
    ap.add_argument("--min-frames", type=int, default=7, help="track must live this many frames")
    ap.add_argument("--min-rel-size", type=float, default=0.03, help="boxes shorter than this x frame height are greyed")
    ap.add_argument("--min-share", type=float, default=0.7, help="class vote share needed")
    ap.add_argument("--cyc-thr", type=float, default=0.3, help="bicycle-evidence score")
    ap.add_argument("--bicycle-frac", type=float, default=0.7, help="share of frames with bicycle evidence -> bicycle")
    ap.add_argument("--moto-max-bic", type=float, default=0.2, help="motorbike needs bicycle evidence on <= this share")
    ap.add_argument("--min-bike-speed", type=float, default=1.2, help="slower two-wheelers (box widths/s) are greyed")
    ap.add_argument("--min-wheel-px", type=float, default=40)
    ap.add_argument("--max-blur", type=float, default=0.2, help="max truck motion in wheel heights per frame for axle count")
    ap.add_argument("--axle-share", type=float, default=0.8)
    # "sure only" rules (export / render)
    ap.add_argument("--sure-conf", type=float, default=0.6, help="min tracker confidence on the frame")
    ap.add_argument("--sure-share", type=float, default=0.9, help="class vote share for the vehicle")
    ap.add_argument("--sure-readings", type=int, default=3, help="class checks that must agree")
    ap.add_argument("--sure-score", type=float, default=0.6, help="min class score (mean and on the nearest check)")
    ap.add_argument("--sure-bic", type=float, default=0.9, help="bicycle: share of checks with bicycle evidence")
    ap.add_argument("--sure-size-jump", type=float, default=1.25, help="max box area change frame to frame")
    ap.add_argument("--sure-run", type=int, default=7, help="min consecutive sure frames")
    ap.add_argument("--sure-sharp", type=float, default=35, help="min median box sharpness of the vehicle")
    ap.add_argument("--sure-sharp-frame", type=float, default=25, help="min box sharpness on a labelled frame")
    ap.add_argument("--export-step", type=int, default=1, help="export every Nth frame (1 = all)")
    ap.add_argument("--out-width", type=int, default=1280)
    args = ap.parse_args()

    add_classes()
    A.DISTRACTOR_PROMPTS = []
    v = V.Video(args.video)
    out = Path(args.out) if args.out else Path("dataset/video_track") / V.stem_of(v)
    out.mkdir(parents=True, exist_ok=True)
    todo = clips(args, v)
    label_step = max(1, round(args.label_every * v.fps))
    print(f"{v.path.name}: {v.W}x{v.H} @ {v.fps:.2f} fps; {len(todo)} clip(s) of {args.clip:.0f} s -> {out}")
    t0 = time.time()
    if "track" in args.phase:
        run_track(args, out, v, todo, label_step)
    if "classify" in args.phase:
        run_classify(args, out, v, todo)
    if "build" in args.phase:
        run_build(args, out, v, todo)
    if "export" in args.phase:
        run_export(args, out, v, todo, label_step)
    if "render" in args.phase:
        run_render(args, out, v, todo, label_step)
    print(f"total {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
