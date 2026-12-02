#!/usr/bin/env python3
"""
Label Studio admin + pilot test, run ON THE SERVER with Label Studio's own Python:
    ~/label-studio/env/bin/python ls_admin.py pilot      # end-to-end test as a separate "intern" account
Talks to http://127.0.0.1:8093 (the server's Label Studio). Account passwords are generated here and
kept in ~/label-studio/.accounts.json (chmod 600); they are never printed.
"""
import io
import json
import os
import re
import secrets
import sys
import time
import zipfile
from pathlib import Path

import requests

LS = os.environ.get("LS_URL", "http://127.0.0.1:8093")
HOME = Path.home()
ROOT = HOME / "extractions"
ACCOUNTS = HOME / "label-studio" / ".accounts.json"
# The team's 14 classes (order = class ids 0..13), their keys and colours. Same as ls_classes.py.
CLASS_KEYS = [("2 Axle", "1", "#e6194b"), ("2 wheelers", "2", "#3cb44b"), ("3 Axle", "3", "#4363d8"),
              ("4 Axle", "4", "#f58231"), ("Car", "5", "#911eb4"), ("LCV", "6", "#42d4f4"),
              ("Multi Axle", "7", "#f032e6"), ("auto-rickshaw", "a", "#bfef45"), ("bicycle", "b", "#fabed4"),
              ("jcb", "j", "#469990"), ("Bus", "8", "#9a6324"), ("tractor", "t", "#800000"),
              ("Unclassified_axle_truck", "9", "#808000"), ("Van", "0", "#000075")]
CLASSES = [c[0] for c in CLASS_KEYS]
# SAM 3 label files use annotate_sam3.py ids 0..9 -> the team's class names
SAM3_TO_CLASS = ["2 wheelers", "Car", "Bus", "LCV", "Van", "Unclassified_axle_truck",
                 "2 Axle", "3 Axle", "4 Axle", "Multi Axle"]
LABEL_CONFIG = ('<View>\n  <Image name="image" value="$image" zoom="true" zoomControl="true"/>\n'
                '  <RectangleLabels name="label" toName="image">\n'
                + "\n".join(f'    <Label value="{n}" hotkey="{k}" background="{c}"/>' for n, k, c in CLASS_KEYS)
                + "\n  </RectangleLabels>\n</View>\n")
INSTRUCTIONS = (Path(__file__).with_name("ls_classes.py").read_text().split('INSTRUCTIONS = """')[1].split('"""')[0]
                if Path(__file__).with_name("ls_classes.py").exists() else "")


def accounts():
    acc = json.loads(ACCOUNTS.read_text()) if ACCOUNTS.exists() else {}
    changed = False
    for role, email in (("setup", "pipeline-setup@labelstudio.local"), ("intern_test", "annotator-test@labelstudio.local")):
        if role not in acc:
            acc[role] = {"email": email, "password": secrets.token_urlsafe(18)}
            changed = True
    if changed:
        ACCOUNTS.write_text(json.dumps(acc))
        ACCOUNTS.chmod(0o600)
    return acc


class Session:
    """Browser-like login (cookie + CSRF): works whatever the API-token settings are."""

    def __init__(self, email, password):
        self.s = requests.Session()
        self.email = email
        for path in ("/user/login/", "/user/signup/"):
            self.s.get(LS + path)
            r = self.s.post(LS + path, data={"email": email, "password": password,
                                             "csrfmiddlewaretoken": self.s.cookies.get("csrftoken")},
                            headers={"Referer": LS + path}, allow_redirects=True)
            if self.s.get(LS + "/api/current-user/whoami").status_code == 200:
                self.how = "logged in" if path == "/user/login/" else "signed up"
                return
        raise SystemExit(f"could not log in or sign up as {email} (HTTP {r.status_code})")

    def h(self):
        return {"X-CSRFToken": self.s.cookies.get("csrftoken"), "Referer": LS}

    def get(self, p, **k):
        r = self.s.get(LS + p, headers=self.h(), **k)
        r.raise_for_status()
        return r

    def post(self, p, js=None, **k):
        r = self.s.post(LS + p, json=js, headers=self.h(), **k)
        if r.status_code >= 400:
            raise SystemExit(f"POST {p}: HTTP {r.status_code} {r.text[:300]}")
        return r

    def delete(self, p):
        return self.s.delete(LS + p, headers=self.h())


def make_project(s: Session, title, desc, images_dir: Path):
    p = s.post("/api/projects", {"title": title, "description": desc, "label_config": LABEL_CONFIG,
                                 "show_collab_predictions": True}).json()
    st = s.post("/api/storages/localfiles", {"project": p["id"], "title": images_dir.parent.parent.name,
                                             "path": str(images_dir), "regex_filter": r".*\.jpg$",
                                             "use_blob_urls": True}).json()
    s.post(f"/api/storages/localfiles/{st['id']}/sync")
    for _ in range(60):
        n = s.get(f"/api/projects/{p['id']}").json().get("task_number", 0)
        if n >= len(list(images_dir.glob("*.jpg"))):
            break
        time.sleep(1)
    return p["id"], n


def check(label, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + label + (f" | {detail}" if detail else ""), flush=True)
    return ok


def pilot():
    acc = accounts()
    setup = Session(acc["setup"]["email"], acc["setup"]["password"])
    check(f"setup account {setup.how}", True)
    # two extractions from different video folders (first and last by name), batch_001 of each
    done = sorted(d for d in ROOT.iterdir() if (d / "_extract.json").exists() and (d / "batch_001" / "images").is_dir())
    tests = [(f"TEST {k}", d / "batch_001" / "images") for k, d in enumerate(dict.fromkeys([done[0], done[-1]]), 1)]
    pids = []
    try:
        for title, d in tests:
            pid, n = make_project(setup, title, f"{d.parent.parent.name} / {d.parent.name} (pilot test)", d)
            pids.append(pid)
            check(f"{title}: project {pid} created with tasks from {d.parent.parent.name}/{d.parent.name}", n == 50, f"{n} tasks")

        intern = Session(acc["intern_test"]["email"], acc["intern_test"]["password"])
        check(f"second account (intern) {intern.how}", True)
        seen = {p["id"]: p["title"] for p in intern.get("/api/projects", params={"page_size": 1000}).json()["results"]}
        check("intern sees the TEST projects", all(p in seen for p in pids), ", ".join(seen.get(p, "?") for p in pids))

        for pid in pids:
            tasks = intern.get("/api/tasks", params={"project": pid, "page_size": 100}).json()["tasks"]
            t = tasks[0]
            img = intern.s.get(LS + t["data"]["image"])
            check(f"project {pid}: intern opens an image", img.status_code == 200 and img.content[:2] == b"\xff\xd8",
                  f"HTTP {img.status_code}, {len(img.content)} bytes, {t['data']['image'][:70]}")
            boxes = [("car", 10, 20, 15, 12), ("truck_3_axle", 50, 40, 30, 25)]
            res = [{"id": f"r{k}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                    "value": {"x": x, "y": y, "width": w, "height": h, "rotation": 0, "rectanglelabels": [c]}}
                   for k, (c, x, y, w, h) in enumerate(boxes)]
            a = intern.post(f"/api/tasks/{t['id']}/annotations", {"result": res, "lead_time": 5}).json()
            check(f"project {pid}: intern submits an annotation (2 boxes)", "id" in a, f"annotation {a.get('id')}")
            stem = Path(re.sub(r".*[/=]", "", t["data"]["image"])).stem

            z = intern.get(f"/api/projects/{pid}/export", params={"exportType": "YOLO_WITH_IMAGES"}, timeout=300)
            zf = zipfile.ZipFile(io.BytesIO(z.content))
            names = zf.namelist()
            imgs = [n for n in names if n.lower().endswith(".jpg")]
            labs = [n for n in names if n.endswith(".txt") and "/labels/" in "/" + n]
            check(f"project {pid}: export 'YOLO with images' downloads", z.status_code == 200 and names,
                  f"{len(z.content) // 1024} KB zip, {len(imgs)} images, {len(labs)} label files, "
                  f"other: {[n for n in names if n not in imgs + labs][:6]}")
            pairs = {Path(n).stem for n in imgs} & {Path(n).stem for n in labs}
            check(f"project {pid}: every exported image has its label file (same name)",
                  imgs and len(pairs) == len(imgs) == len(labs), f"{len(pairs)} matching pairs")
            lab = next((n for n in labs if stem in n), labs[0] if labs else None)
            txt = zf.read(lab).decode() if lab else ""
            classes_file = next((n for n in names if n.endswith("classes.txt")), None)
            order = zf.read(classes_file).decode().split() if classes_file else []
            got = sorted(order[int(l.split()[0])] if order else l.split()[0] for l in txt.splitlines() if l.strip())
            check(f"project {pid}: label file has the intern's boxes with the right classes",
                  got == sorted(b[0] for b in boxes), f"{lab}: {txt.strip()!r} classes={got}")
            exp_img = next((n for n in imgs if Path(n).stem == Path(lab).stem), None) if lab else None
            src = next(Path(t["data"]["image"].split("?d=")[-1]).name for _ in [0]) if "?d=" in t["data"]["image"] else None
            check(f"project {pid}: exported image is the real frame", exp_img is not None and
                  len(zf.read(exp_img)) > 10000, f"{exp_img}")
    finally:
        if "--keep" not in sys.argv:
            for pid in pids:
                r = setup.delete(f"/api/projects/{pid}")
                print(f"cleanup: deleted TEST project {pid} (HTTP {r.status_code})", flush=True)


def hms(x):
    x = int(round(x or 0))
    return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}"


def all_projects(s: Session):
    out, page = {}, 1
    while True:
        r = s.s.get(LS + "/api/projects", params={"page": page, "page_size": 500}, headers=s.h())
        if r.status_code != 200:
            break
        js = r.json()
        for p in js["results"]:
            out[p["title"]] = p
        if not js.get("next"):
            break
        page += 1
    return out


def batch_tasks(batch_dir: Path):
    """Tasks for one batch folder: image URL (local files, relative to ROOT) + SAM 3 boxes as a prediction."""
    from PIL import Image
    tasks, times = [], []
    for img in sorted((batch_dir / "images").glob("*.jpg")):
        with Image.open(img) as im:
            w, h = im.size
        res = []
        lab = batch_dir / "labels" / (img.stem + ".txt")
        lines = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        for k, v in enumerate(lines):
            c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
            res.append({"id": f"s{k}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                        "original_width": w, "original_height": h, "image_rotation": 0,
                        "value": {"x": (cx - bw / 2) * 100, "y": (cy - bh / 2) * 100, "width": bw * 100,
                                  "height": bh * 100, "rotation": 0, "rectanglelabels": [SAM3_TO_CLASS[c]]}})
        res.sort(key=lambda x: x["value"]["width"] * x["value"]["height"])   # small boxes on top: all clickable
        m = re.search(r"_t(\d+)(s|ms)\.jpg$", img.name)
        times.append(int(m.group(1)) / (1000 if m.group(2) == "ms" else 1) if m else 0)
        tasks.append({"data": {"image": "/data/local-files/?d=" + img.relative_to(ROOT).as_posix(),
                               "source": f"{batch_dir.parent.name}/{batch_dir.name}/{img.name}"},
                      "predictions": [{"model_version": "sam3-auto", "result": res}]})
    return tasks, times


def projects(prefix: str, title: str, limit: int = 0):
    """One project per batch of every <ROOT>/<prefix>* folder, numbered in order: '<title> 1', '<title> 2', ...
    Re-runnable: titles that already exist are skipped."""
    acc = accounts()
    s = Session(acc["setup"]["email"], acc["setup"]["password"])
    have = all_projects(s)
    batches = [b for d in sorted(ROOT.glob(prefix + "*")) if (d / "_extract.json").exists()
               for b in sorted(d.glob("batch_*")) if (b / "images").is_dir()]
    print(f"{len(batches)} batches -> projects '{title} 1' .. '{title} {len(batches)}' ({len(have)} projects exist)", flush=True)
    made = skipped = 0
    t0 = time.time()
    for k, b in enumerate(batches, 1):
        if limit and made >= limit:
            break
        name = f"{title} {k}"
        if name in have:
            skipped += 1
            continue
        tasks, times = batch_tasks(b)
        n_box = sum(len(t["predictions"][0]["result"]) for t in tasks)
        desc = (f"{b.parent.name} / {b.name} · {hms(min(times))}–{hms(max(times))} of the video · "
                f"{len(tasks)} frames · {n_box} SAM 3 boxes to check")
        p = s.post("/api/projects", {"title": name, "description": desc, "label_config": LABEL_CONFIG,
                                     "show_collab_predictions": True, "model_version": "sam3-auto",
                                     "expert_instruction": INSTRUCTIONS, "show_instruction": True}).json()
        s.post("/api/storages/localfiles", {"project": p["id"], "title": f"{b.parent.name}/{b.name}",
                                            "path": str(b / "images"), "regex_filter": r".*\.jpg$", "use_blob_urls": True})
        s.post(f"/api/projects/{p['id']}/import", tasks)
        n = s.get(f"/api/projects/{p['id']}").json().get("task_number")
        if n != len(tasks):
            print(f"!! {name}: {n} tasks imported, expected {len(tasks)}", flush=True)
        made += 1
        if made % 25 == 0 or made <= 3:
            el = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {name} (id {p['id']}): {desc}  [{made} made, {el / made:.1f} s each]", flush=True)
    print(f"{time.strftime('%H:%M:%S')} done: {made} created, {skipped} already existed", flush=True)


def verify(title: str, k: int):
    """As the intern-test account: project '<title> k' shows, image loads, every task has its SAM 3 boxes."""
    acc = accounts()
    s = Session(acc["intern_test"]["email"], acc["intern_test"]["password"])
    p = all_projects(s).get(f"{title} {k}")
    if not check(f"intern sees '{title} {k}'", p is not None):
        return
    tasks = s.get("/api/tasks", params={"project": p["id"], "page_size": 100, "fields": "all"}).json()["tasks"]
    src = [t["data"]["source"] for t in tasks]
    lab_lines = []
    for t in tasks:
        folder, batch, img = t["data"]["source"].split("/")
        f = ROOT / folder / batch / "labels" / (Path(img).stem + ".txt")
        lab_lines.append(len([l for l in f.read_text().splitlines() if l.strip()]) if f.exists() else -1)
    preds = [len(t["predictions"][0]["result"]) if t.get("predictions") else 0 for t in tasks]
    img = s.s.get(LS + tasks[0]["data"]["image"])
    check(f"'{title} {k}': {len(tasks)} tasks", len(tasks) == 50 or len(tasks) == len(set(src)))
    check(f"'{title} {k}': image loads", img.status_code == 200 and img.content[:2] == b"\xff\xd8", f"{len(img.content)} bytes")
    check(f"'{title} {k}': every task has exactly its SAM 3 boxes", preds == lab_lines, f"{sum(preds)} boxes in {len(tasks)} tasks")
    print(f"description: {p.get('description')}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        pilot()
    elif cmd == "projects":                    # projects <folder prefix> <title> [limit]
        projects(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif cmd == "verify":                      # verify <title> <number>
        verify(sys.argv[2], int(sys.argv[3]))
