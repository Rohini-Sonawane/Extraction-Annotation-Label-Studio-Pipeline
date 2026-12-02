#!/usr/bin/env python3
"""
One SAM 3 shard over several extraction folders. Runs ON THE SERVER with the SAM 3 environment's
Python; started by `extract_tool.py annotate`, one process per shard. For every folder
  <ROOT>/<name>/batch_NNN/images/*.jpg  ->  <ROOT>/<name>/batch_NNN/labels/*.txt
The model is loaded once per process. Already-labelled frames are skipped (resumable).
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))          # _tool/annotate_sam3.py (this project's version)
import annotate_sam3 as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--names", required=True, help="file with one folder name per line")
ap.add_argument("--model", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--prompt-chunk", type=int, default=1)
a = ap.parse_args()

A.PROMPT_CHUNK = a.prompt_chunk
root = Path(a.root)
names = [n.strip() for n in Path(a.names).read_text().splitlines() if n.strip()]
for k, n in enumerate(names, 1):
    print(f"{time.strftime('%H:%M:%S')} shard {a.shard}: [{k}/{len(names)}] {n}", flush=True)
    A.run(SimpleNamespace(images=str(root / n), out=str(root / n), splits=None, num_shards=a.num_shards,
                          shard=a.shard, limit=0, model=a.model, conf=0.25, imgsz=1008, wheel_conf=0.30,
                          min_size=10, edge_sliver=0.01, format="det", by_class="off", class_folders="primary",
                          vis=0))
print(f"{time.strftime('%H:%M:%S')} shard {a.shard}: all {len(names)} folders done", flush=True)
