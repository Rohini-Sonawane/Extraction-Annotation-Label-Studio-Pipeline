#!/usr/bin/env python3
"""
Run the "sure-only" SAM 3 video annotation (video_track_sam3.py) on every video in a folder.
Resumable: finished clips are skipped, so just re-run after a crash or when new videos are added.

  python run_all_videos.py                      # all videos in dataset/
  python run_all_videos.py --folder D:/cctv --clip 30 --clip-every 600
Output per video: dataset/video_track/<video name>/export/  (images, labels, todo.csv) + preview mp4
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

EXTS = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".ts"}

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default="dataset")
ap.add_argument("--clip", default="30")
ap.add_argument("--clip-every", default="600")
args, extra = ap.parse_known_args()   # anything else is passed on to video_track_sam3.py

videos = sorted(p for p in Path(args.folder).iterdir() if p.is_file() and p.suffix.lower() in EXTS)
print(f"{len(videos)} video(s) in {args.folder}: " + ", ".join(p.name for p in videos), flush=True)
for k, vid in enumerate(videos, 1):
    print(f"\n===== [{k}/{len(videos)}] {vid.name}  {time.strftime('%H:%M:%S')} =====", flush=True)
    cmd = [sys.executable, "video_track_sam3.py", str(vid), "--clip", args.clip, "--clip-every", args.clip_every, *extra]
    r = subprocess.run(cmd)
    print(f"===== {vid.name} finished with exit code {r.returncode}  {time.strftime('%H:%M:%S')} =====", flush=True)
