"""
Switch every Label Studio project to the team's 14 classes and keep all existing work.
Run ON THE SERVER inside Label Studio's Django (see `label_studio.sh classes`). The database is
backed up first. For every project: new labeling config + instructions; in every prediction,
annotation and draft the old SAM 3 class names are renamed to the new ones.
"""
import shutil
import time
from collections import Counter
from pathlib import Path

from django.db import transaction
from projects.models import Project
from tasks.models import Annotation, AnnotationDraft, Prediction

# name, hotkey, colour   (order = class ids 0..13 for training)
CLASSES = [("2 Axle", "1", "#e6194b"), ("2 wheelers", "2", "#3cb44b"), ("3 Axle", "3", "#4363d8"),
           ("4 Axle", "4", "#f58231"), ("Car", "5", "#911eb4"), ("LCV", "6", "#42d4f4"),
           ("Multi Axle", "7", "#f032e6"), ("auto-rickshaw", "a", "#bfef45"), ("bicycle", "b", "#fabed4"),
           ("jcb", "j", "#469990"), ("Bus", "8", "#9a6324"), ("tractor", "t", "#800000"),
           ("Unclassified_axle_truck", "9", "#808000"), ("Van", "0", "#000075")]
RENAME = {"bike": "2 wheelers", "car": "Car", "bus": "Bus", "lcv": "LCV", "van": "Van",
          "truck_axle_unclassified": "Unclassified_axle_truck", "truck_2_axle": "2 Axle",
          "truck_3_axle": "3 Axle", "truck_4_axle": "4 Axle", "truck_multi_axle": "Multi Axle"}
NEW = {c[0] for c in CLASSES}
LABEL_CONFIG = ('<View>\n  <Image name="image" value="$image" zoom="true" zoomControl="true"/>\n'
                '  <RectangleLabels name="label" toName="image">\n'
                + "\n".join(f'    <Label value="{n}" hotkey="{k}" background="{c}"/>' for n, k, c in CLASSES)
                + "\n  </RectangleLabels>\n</View>\n")
INSTRUCTIONS = """
<h3>How to review a frame</h3>
<ol>
<li>SAM 3 has already drawn boxes. Your job: <b>fix them</b>, do not start from zero.</li>
<li><b>Click a box</b> to select it. <b>Backspace</b> deletes it.</li>
<li><b>Move / resize</b>: drag the box or its corners.</li>
<li><b>Wrong class</b>: select the box, press the class key.</li>
<li><b>Missed vehicle</b>: press the class key, then drag a box around it.</li>
<li>Press <b>Submit</b> (Ctrl+Enter) &rarr; next frame.</li>
</ol>
<p>Keys: 1 = 2 Axle, 2 = 2 wheelers, 3 = 3 Axle, 4 = 4 Axle, 5 = Car, 6 = LCV, 7 = Multi Axle, 8 = Bus,
9 = Unclassified_axle_truck, 0 = Van, a = auto-rickshaw, b = bicycle, j = jcb, t = tractor</p>
<p>Axles: count the wheels on one side of a truck seen from the side (dual tyres count as one).
Front view / hidden wheels &rarr; Unclassified_axle_truck.</p>
"""


def rename(result):
    changed = 0
    for r in result or []:
        labels = (r.get("value") or {}).get("rectanglelabels")
        if labels:
            new = [RENAME.get(l, l) for l in labels]
            if new != labels:
                r["value"]["rectanglelabels"] = new
                changed += 1
    return changed


def run():
    db = Path.home() / "label-studio" / "data" / "label_studio.sqlite3"
    backup = db.with_name(f"label_studio.sqlite3.backup-{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(db, backup)
    print("database backed up to", backup, flush=True)

    with transaction.atomic():
        n_proj = 0
        for p in Project.objects.all():
            p.label_config = LABEL_CONFIG
            p.expert_instruction = INSTRUCTIONS
            p.show_instruction = True
            p.save()
            n_proj += 1
        print(f"projects updated: {n_proj}", flush=True)
        for model in (Prediction, Annotation, AnnotationDraft):
            objs, boxes = [], 0
            for o in model.objects.all().iterator(chunk_size=2000):
                c = rename(o.result)
                if c:
                    boxes += c
                    objs.append(o)
            model.objects.bulk_update(objs, ["result"], batch_size=1000)
            print(f"{model.__name__}: {len(objs)} renamed ({boxes} boxes)", flush=True)

    # leftovers: any label not in the new set?
    left = Counter()
    for model in (Prediction, Annotation, AnnotationDraft):
        for o in model.objects.all().iterator(chunk_size=2000):
            for r in o.result or []:
                for l in (r.get("value") or {}).get("rectanglelabels") or []:
                    if l not in NEW:
                        left[l] += 1
    print("labels not in the new class list:", dict(left) or "none", flush=True)
    for p in Project.objects.filter(annotations__isnull=False).distinct():
        try:
            p.summary.reset()
            p.summary.update_data_columns(p.tasks.all())
            p.summary.update_created_annotations_and_labels(p.annotations.all())
        except Exception as e:
            print("summary refresh failed for", p.title, e)
    print("done", flush=True)


run()
