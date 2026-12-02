#!/usr/bin/env python3
"""
Turn YOLO labels (images/ + labels/) into a Label Studio import, so the SAM 3 boxes show up as
pre-annotations that annotators only check and correct. pipeline.py calls this for every batch;
run it by hand only for a folder you annotated some other way:

  python to_label_studio.py FOLDER --root DOCUMENT_ROOT

FOLDER has images/ and labels/ (and classes.yaml or classes.txt, here or in its parent).
Writes  FOLDER/tasks.json            import this into a Label Studio project
        FOLDER/label_config.xml      paste into Settings > Labeling Interface > Code
Images are linked through Label Studio's local file serving, relative to DOCUMENT_ROOT, which
must equal LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT of the Label Studio server.
"""
import argparse
import json
import re
from pathlib import Path
from urllib.parse import quote

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
          "#bfef45", "#fabed4", "#469990", "#9a6324", "#800000", "#808000", "#000075"]


def read_classes(d: Path):
    for folder in (d, d.parent):
        y = folder / "classes.yaml"
        if y.exists():
            found = re.findall(r"^\s*(\d+):\s*(\S+)", y.read_text(), re.M)
            return [n for _, n in sorted(found, key=lambda t: int(t[0]))]
        t = folder / "classes.txt"
        if t.exists():
            return [l.strip() for l in t.read_text().splitlines() if l.strip()]
    raise SystemExit(f"no classes.yaml / classes.txt in {d} or its parent")


def label_config(names) -> str:
    labels = "\n".join(f'    <Label value="{n}" background="{COLORS[i % len(COLORS)]}"/>' for i, n in enumerate(names))
    return ('<View>\n  <Image name="image" value="$image" zoom="true" zoomControl="true"/>\n'
            f'  <RectangleLabels name="label" toName="image">\n{labels}\n  </RectangleLabels>\n</View>\n')


def yolo_to_results(lbl: Path, names, w, h, uid):
    results = []
    lines = [l for l in lbl.read_text().split("\n") if l.strip()] if lbl.exists() else []
    for k, ln in enumerate(lines):
        v = ln.split()
        c, xs = int(v[0]), list(map(float, v[1:]))
        if len(xs) == 4:                                  # box: cx cy w h
            cx, cy, bw, bh = xs
            x0, y0 = cx - bw / 2, cy - bh / 2
        else:                                             # polygon -> its bounding box
            x0, y0 = min(xs[0::2]), min(xs[1::2])
            bw, bh = max(xs[0::2]) - x0, max(xs[1::2]) - y0
        results.append({
            "id": f"{uid}_{k}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
            "original_width": w, "original_height": h, "image_rotation": 0,
            "value": {"x": x0 * 100, "y": y0 * 100, "width": bw * 100, "height": bh * 100,
                      "rotation": 0, "rectanglelabels": [names[c]]},
        })
    return results


def convert(folder: Path, root: Path, names=None) -> int:
    """Write folder/tasks.json + folder/label_config.xml. Returns the number of boxes."""
    folder, root = folder.resolve(), root.resolve()
    names = names or read_classes(folder)
    tasks, n_boxes = [], 0
    for img in sorted(p for p in (folder / "images").iterdir() if p.suffix.lower() in IMG_EXTS):
        with Image.open(img) as im:          # reads the header only, fast
            w, h = im.size
        results = yolo_to_results(folder / "labels" / (img.stem + ".txt"), names, w, h, img.stem)
        n_boxes += len(results)
        tasks.append({"data": {"image": "/data/local-files/?d=" + quote(img.relative_to(root).as_posix())},
                      "predictions": [{"model_version": "sam3-auto", "result": results}]})
    (folder / "tasks.json").write_text(json.dumps(tasks))
    (folder / "label_config.xml").write_text(label_config(names))
    return n_boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with images/ and labels/")
    ap.add_argument("--root", required=True, help="Label Studio document root (a parent of FOLDER)")
    a = ap.parse_args()
    n = convert(Path(a.folder), Path(a.root))
    print(f"{n} boxes -> {Path(a.folder) / 'tasks.json'}")


if __name__ == "__main__":
    main()
