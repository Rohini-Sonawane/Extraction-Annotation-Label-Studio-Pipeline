#!/usr/bin/env python3
"""Show progress + time left of the annotation run.   python progress.py   (add --watch to refresh every 30 s)"""
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

LOG = Path("annotate_run.log")
CLASSIFY_S_PER_FRAME = 6.3     # measured on the test clip
EXPORT_MIN_PER_CLIP = 1.0


def show():
    if not LOG.exists():
        print("annotate_run.log not found - is the run started?")
        return
    txt = LOG.read_text(errors="ignore")
    start = datetime.fromtimestamp(LOG.stat().st_ctime)
    m = re.findall(r"===== \[\d+/\d+\] (\S+)\s+(\d\d:\d\d:\d\d)", txt)
    if m:
        start = datetime.combine(datetime.now().date(), datetime.strptime(m[-1][1], "%H:%M:%S").time())
    now = datetime.now()
    el = (now - start).total_seconds()
    n_clips = int((re.findall(r"(\d+) clip\(s\) of", txt) or ["0"])[-1])
    print(f"video: {m[-1][0] if m else '?'}   started {start:%H:%M}   running {el/3600:.1f} h   now {now:%H:%M}")

    if "export:" in txt or "render:" in txt:
        print("phase 3/3: export + preview" + ("  -> DONE" if "total " in txt.split("=====")[-2 if txt.rstrip().endswith("=====") else -1] or "finished with exit code" in txt.splitlines()[-1] else ""))
    cl = re.findall(r"classify (\d+)/(\d+)\s+([\d.]+) s/frame, ~(\d+) min left", txt)
    if cl and "export:" not in txt:
        k, n, _, left = cl[-1]
        fin = now + timedelta(minutes=int(left) + EXPORT_MIN_PER_CLIP * n_clips)
        print(f"phase 2/3: class checks {k}/{n} frames  ->  all done around {fin:%H:%M}")
    elif "classify:" not in txt:
        done = len(re.findall(r"clip \d+/\d+ done", txt))
        cur = re.findall(r"clip (\d+)/(\d+) @ [\d.]+ min: (\d+)/(\d+) frames", txt)
        frac = done + (int(cur[-1][2]) / int(cur[-1][3]) if cur and int(cur[-1][0]) > done else 0)
        if frac > 0:
            per_clip = el / frac
            track_left = per_clip * (n_clips - frac)
            cls_left = n_clips * 62 * CLASSIFY_S_PER_FRAME
            fin = now + timedelta(seconds=track_left + cls_left + EXPORT_MIN_PER_CLIP * 60 * n_clips)
            print(f"phase 1/3: tracking clip {min(done + 1, n_clips)}/{n_clips} ({done} done, {per_clip/60:.1f} min/clip)")
            print(f"           tracking done ~{now + timedelta(seconds=track_left):%H:%M}, everything done ~{fin:%H:%M}")
        else:
            print("phase 1/3: tracking - starting up")
    if "Traceback" in txt or "FAILED" in txt:
        print("!! errors in the log - see annotate_run.log / errors.log")
    if "finished with exit code" in txt.splitlines()[-1] if txt.strip() else False:
        print("RUN FINISHED")


if "--watch" in sys.argv:
    while True:
        print("\n" + "-" * 70)
        show()
        time.sleep(30)
else:
    show()
