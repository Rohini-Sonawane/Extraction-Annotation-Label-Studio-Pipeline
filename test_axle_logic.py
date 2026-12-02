"""Sanity tests for the axle logic (no GPU / SAM 3 needed): python test_axle_logic.py"""
import numpy as np

from annotate_sam3 import classify_truck, resolve_overlaps, yolo_line

W, H = 1280, 720
TRUCK = (100, 200, 700, 450)  # side view, w/h = 2.4


def wheels(xs, y=380, size=70):
    return np.array([[x, y, x + size, y + size] for x in xs], float)


def run(name, truck, wb, expect_cls, expect_reason=None):
    cls, reason, n, _ = classify_truck(truck, wb, np.full(len(wb), 0.8), W, H)
    ok = cls == expect_cls and (expect_reason is None or reason == expect_reason)
    print(f"{'PASS' if ok else 'FAIL'}  {name:<40} -> {cls:<24} {reason} (n={n})")
    return ok


results = [
    run("side view, 2 wheels", TRUCK, wheels([130, 560]), "truck_2_axle"),
    run("side view, 3 wheels (tandem rear)", TRUCK, wheels([130, 480, 560]), "truck_3_axle"),
    run("side view, 4 wheels", TRUCK, wheels([130, 210, 480, 560]), "truck_4_axle"),
    run("side view, 6 wheels trailer", (50, 150, 1200, 450), wheels([80, 160, 600, 900, 980, 1060]), "truck_multi_axle"),
    run("duplicate wheel detections merged", TRUCK,
        np.vstack([wheels([130, 560]), wheels([133], y=382)]), "truck_2_axle"),
    run("front view (square box, thin wheels)", (500, 200, 750, 450),
        np.array([[505, 390, 530, 450], [720, 390, 745, 450]], float), "truck_axle_unclassified"),
    run("front view wheels in wide box", TRUCK,
        np.array([[110, 380, 135, 450], [665, 380, 690, 450]], float), "truck_axle_unclassified",
        "wheels_not_round_front_or_rear_view"),
    run("truncated at left edge", (0, 200, 600, 450), wheels([30, 480]), "truck_axle_unclassified",
        "truncated_at_image_edge"),
    run("only one wheel visible", TRUCK, wheels([560]), "truck_axle_unclassified"),
    run("3/4 view: far-side wheel ignored", TRUCK,
        np.vstack([wheels([130, 560]), wheels([330], y=330, size=35)]), "truck_2_axle"),
    run("front pair only (near+far front wheel)", TRUCK,
        np.array([[480, 300, 600, 450], [640, 360, 690, 420]], float), "truck_axle_unclassified"),
    run("full-size wheel above the row (far side)", TRUCK,
        np.vstack([wheels([130, 560]), wheels([330], y=300, size=70)]), "truck_2_axle"),
    run("wheel outside truck ignored", TRUCK, np.vstack([wheels([130, 560]), wheels([900])]), "truck_2_axle"),
    run("no wheels", TRUCK, np.zeros((0, 4)), "truck_axle_unclassified", "only_0_wheel_visible"),
]

# --- real geometry from the pilot images (coordinates read off the _vis output) ---
import annotate_sam3 as A
def real(name, W_, H_, truck, wb, expect):
    cls, reason, n, _ = classify_truck(truck, np.array(wb, float), np.full(len(wb), 0.8), W_, H_)
    ok = cls == expect
    print(f"{'PASS' if ok else 'FAIL'}  {name:<40} -> {cls:<24} {reason} (n={n})")
    return ok
results += [
    real("pilot: mixer front-3/4 (3 axles)", 2000, 1500, (287, 462, 1597, 1193),
         [[412, 928, 518, 1093], [540, 928, 660, 1113], [661, 1045, 717, 1108],
          [1035, 953, 1228, 1192], [1333, 1047, 1490, 1137]], "truck_3_axle"),
    real("pilot: mixer rear-3/4 (3 axles)", 1443, 1080, (99, 0, 1422, 849),
         [[136, 582, 222, 701], [428, 615, 555, 793], [577, 636, 730, 845], [815, 711, 929, 798]], "truck_3_axle"),
    real("pilot: mixer front-left steep angle", 1920, 1920, (304, 177, 1754, 1552),
         [[648, 1137, 869, 1550], [361, 1041, 445, 1275], [311, 1032, 356, 1235]], "truck_3_axle"),
    real("pilot: Cat tractor, tyre behind tank", 416, 416, (18, 10, 372, 388),
         [[183, 268, 241, 390], [304, 236, 321, 306], [321, 236, 347, 310], [345, 232, 368, 297]], "truck_3_axle"),
    real("head-on, only the 2 front wheels", 1920, 1920, (304, 177, 1754, 1552),
         [[648, 1137, 869, 1550], [1310, 1350, 1540, 1450]], "truck_axle_unclassified"),
    real("straight side view, 3 equal wheels", 1280, 720, (100, 200, 700, 450),
         [[130, 380, 200, 450], [480, 381, 550, 450], [560, 380, 628, 449]], "truck_3_axle"),
]

# cab mask inside the mixer mask is dropped; a separate truck behind (inside the box,
# outside the mask) is kept
g = A.MASK_GRID
big = np.zeros((g, g), bool); big[50:200, 20:240] = True; big[60:120, 150:200] = False
cab = np.zeros((g, g), bool); cab[80:150, 20:60] = True
behind = np.zeros((g, g), bool); behind[62:118, 155:195] = True
d = [dict(box=[10, 10, 250, 210], base="truck", mask=big, score=.9),
     dict(box=[15, 70, 65, 160], base="truck", mask=cab, score=.7),
     dict(box=[150, 55, 200, 125], base="truck", mask=behind, score=.8)]
kept = A.suppress_parts(d)
ok = len(kept) == 2 and all(k["mask"] is not cab for k in kept)
print(f"{'PASS' if ok else 'FAIL'}  cab dropped, truck behind kept -> {len(kept)} trucks")
results.append(ok)

# a wheel of the truck behind goes to that truck, not the big one
own = A.assign_wheels([d[0], d[2]], np.array([[160., 105., 175., 120.]]), 256, 256, A.AxleCfg())
ok = list(own) == [1]
print(f"{'PASS' if ok else 'FAIL'}  wheel assigned to truck whose mask covers it -> {list(own)}")
results.append(ok)

# --- the parking-barrier frame: boom arm detected as "truck" (0.61) + a car ---
results.append(real("barrier: bumper corner + gate post as wheels", 1280, 720, (75, 0, 1262, 272),
                    [[909, 231, 980, 285], [1058, 124, 1080, 195]], "truck_axle_unclassified"))

class _T(np.ndarray):
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
def _t(a): return np.asarray(a, float).view(_T)
class _Boxes:
    def __init__(s, b, c, f): s.xyxy, s.cls, s.conf, s.n = _t(b), _t(c), _t(f), len(b)
    def __len__(s): return s.n
class _R:
    def __init__(s, boxes, cls, conf, names, masks, shape):
        s.boxes = _Boxes(boxes, cls, conf)
        s.masks = type("M", (), {"data": _t(np.stack(masks)), "xyn": [None] * len(boxes)})()
        s.names, s.orig_shape = names, shape
def _mask(shape, *rects):
    m = np.zeros(shape)
    for x1, y1, x2, y2 in rects: m[y1:y2, x1:x2] = 1
    return m
class _BarrierPred:
    S = (720, 1280)
    def set_image(self, p): pass
    def __call__(self, text):
        if text == A.WHEEL_PROMPTS:
            wb = [[909, 231, 980, 285], [1058, 124, 1080, 195]]
            return [_R(wb, [0, 0], [0.5, 0.4], {0: "wheel"}, [_mask(self.S, b) for b in wb], self.S)]
        arm = _mask(self.S, (75, 100, 1262, 160))           # thin stripe across a wide box
        car = _mask(self.S, (530, 10, 985, 278))
        return [_R([[75, 0, 1262, 272], [526, 0, 988, 278]], [6, 2], [0.61, 0.88],
                   {i: x for i, x in enumerate(text)}, [arm, car], self.S)]
from pathlib import Path
A.PROMPT_CHUNK = 0  # this fake only answers the full prompt list
dets, _ = A.annotate_image(_BarrierPred(), Path("x.jpg"), A.AxleCfg(), 0.3)
ok = [d["cls"] for d in dets] == ["car"]
print(f"{'PASS' if ok else 'FAIL'}  barrier frame end-to-end -> {[(d['cls'], round(d.get('fill', 0), 2)) for d in dets]}")
results.append(ok)

# --- round 3 screenshots ---
results.append(real("mixer rear-3/4, 2 axles (angled)", 1440, 1080, (170, 98, 1170, 924),
                    [[785, 698, 910, 920], [1058, 663, 1135, 810]], "truck_2_axle"))

class _Scene:
    """Fake SAM 3: vehicles / wheels / distractors per prompt list."""
    def __init__(s, shape, veh, wheels=(), distractors=()):
        s.S, s.veh, s.wh, s.dis = shape, veh, list(wheels), list(distractors)
    def set_image(s, p): pass
    def _r(s, items, names):
        if not items:
            return [None]
        b = [i[0] for i in items]
        return [_R(b, [i[1] for i in items], [i[2] for i in items], names, [i[3] for i in items], s.S)]
    def _sub(s, items, full, text):
        """answer only the prompts asked for (SAM 3 is queried a few prompts at a time)"""
        keep = [(b, text.index(full[c]), sc, m) for b, c, sc, m in items if full[c] in text]
        return s._r(keep, {i: x for i, x in enumerate(text)})
    def __call__(s, text):
        if text == A.WHEEL_PROMPTS:
            return s._r([(b, 0, .6, _mask(s.S, b)) for b in s.wh], {0: "wheel"})
        if set(text) <= set(A.DISTRACTOR_PROMPTS):
            return s._sub(s.dis, A.DISTRACTOR_PROMPTS, text)
        return s._sub(s.veh, list(A.VEHICLE_PROMPTS), text)

def scene_test(name, scene, expect):
    for chunk in (0, 1, 2):  # all prompts in one call, one per call, two per call
        A.PROMPT_CHUNK = chunk
        dets, _ = A.annotate_image(scene, Path("x.jpg"), A.AxleCfg(), 0.3)
        got = sorted(d["cls"] for d in dets)
        ok = got == sorted(expect)
        print(f"{'PASS' if ok else 'FAIL'}  {name:<34} chunk={chunk} -> {got}")
        results.append(ok)
    A.PROMPT_CHUNK = 1

S = (720, 1280)
TRUCK, CAR = 6, 2  # prompt indices of "truck" and "car" in VEHICLE_PROMPTS
car_box, arm_box = [526, 0, 988, 278], [75, 0, 1262, 272]
car_mask = _mask(S, (530, 10, 985, 278))
# SAM 3 merged arm + car into one "truck" mask (so its fill is high)
scene_test("barrier: arm+car merged into 'truck'",
           _Scene(S, [(arm_box, TRUCK, .61, _mask(S, (75, 40, 1262, 150), (530, 10, 985, 278))),
                      (car_box, CAR, .88, car_mask)]), ["car"])
# 'truck' mask is a thick arm (passes fill); SAM 3 also finds it as "boom barrier"
thick_arm = _mask(S, (75, 30, 1262, 160))
scene_test("barrier: arm also found as 'boom barrier'",
           _Scene(S, [(arm_box, TRUCK, .61, thick_arm), (car_box, CAR, .88, car_mask)],
                  distractors=[(arm_box, 0, .7, thick_arm)]), ["car"])
# dark sliver cut by the top border
scene_test("dark sliver at top edge dropped",
           _Scene(S, [([226, 0, 319, 45], CAR, .87, _mask(S, (226, 0, 319, 45))),
                      ([368, 0, 940, 297], CAR, .95, _mask(S, (370, 5, 935, 297)))]), ["car"])
# a real car parked in FRONT of a real truck: car hides part of the truck, truck kept
tr_mask = _mask(S, (100, 100, 900, 500)); tr_mask[300:500, 300:600] = 0
scene_test("car in front of truck: both kept",
           _Scene(S, [([100, 100, 900, 500], TRUCK, .70, tr_mask),
                      ([300, 300, 600, 500], CAR, .92, _mask(S, (300, 300, 600, 500)))],
                  wheels=[[150, 420, 230, 500], [700, 420, 780, 500]]),
           ["car", "truck_2_axle"])

# overlapping labels on one object -> keep best
dets = [
    dict(box=[100, 100, 400, 300], score=0.62, base="truck"),
    dict(box=[105, 102, 398, 305], score=0.81, base="lcv"),
    dict(box=[600, 100, 800, 250], score=0.70, base="car"),
]
kept = resolve_overlaps(dets)
ok = sorted(d["base"] for d in kept) == ["car", "lcv"]
print(f"{'PASS' if ok else 'FAIL'}  truck+pickup on same object -> {[d['base'] for d in kept]}")
results.append(ok)

line = yolo_line(1, dict(box=[100, 100, 300, 200], poly=None), 1000, 500, "det")
ok = line == "1 0.200000 0.300000 0.200000 0.200000"
print(f"{'PASS' if ok else 'FAIL'}  YOLO det line: {line}")
results.append(ok)

print(f"\n{sum(results)}/{len(results)} passed")
assert all(results)