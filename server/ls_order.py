"""
Stack boxes small-on-top in every prediction, annotation and draft, so every box can be selected with
one click (a big box drawn over a small one would otherwise catch the click). Only the ORDER of the
boxes changes, never their content. Run ON THE SERVER inside Label Studio's Django; DB backed up first.
"""
import shutil
import time
from pathlib import Path

from django.db import transaction
from tasks.models import Annotation, AnnotationDraft, Prediction


def area(r):
    v = r.get("value") or {}
    return (v.get("width") or 0) * (v.get("height") or 0) if r.get("type") == "rectanglelabels" else -1


def run():
    db = Path.home() / "label-studio" / "data" / "label_studio.sqlite3"
    backup = db.with_name(f"label_studio.sqlite3.backup-{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(db, backup)
    print("database backed up to", backup, flush=True)
    with transaction.atomic():
        for model in (Prediction, Annotation, AnnotationDraft):
            objs = []
            for o in model.objects.all().iterator(chunk_size=2000):
                res = o.result or []
                new = sorted(res, key=area)                 # stable: equal areas keep their order
                if [id(x) for x in new] != [id(x) for x in res]:
                    o.result = new
                    objs.append(o)
            model.objects.bulk_update(objs, ["result"], batch_size=1000)
            print(f"{model.__name__}: {len(objs)} reordered", flush=True)
    bad = sum(1 for o in Prediction.objects.all().iterator(chunk_size=2000)
              if [area(r) for r in (o.result or [])] != sorted(area(r) for r in (o.result or [])))
    print("predictions not small-first after the change:", bad, flush=True)


run()
