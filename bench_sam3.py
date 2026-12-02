"""
Speed check for SAM 3 on this machine: times the vehicle query with different numbers of
prompts per call and shows peak GPU memory.
  python bench_sam3.py dataset/images/test/images 5
"""
import sys
import time
from pathlib import Path

import torch

import annotate_sam3 as A

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset/images/test/images")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
imgs = A.list_images(folder)[: n + 1]          # +1: the first image is a warm-up
CHUNKS = (1, 2, 3)                             # 7 = all at once, known to overflow 8 GB

free, total = torch.cuda.mem_get_info()
print(f"GPU {torch.cuda.get_device_name(0)}  free {free/2**30:.2f} / {total/2**30:.2f} GB before loading")
pred = A.build_predictor("sam3.pt", 0.25, 1008)


def sync():
    torch.cuda.synchronize()


times = {c: [] for c in CHUNKS}
peaks = {c: 0.0 for c in CHUNKS}
for k, p in enumerate(imgs):
    pred.set_image(str(p))
    row = []
    for c in CHUNKS:
        torch.cuda.reset_peak_memory_stats()
        sync(); t0 = time.time()
        dets, _ = A.query(pred, list(A.VEHICLE_PROMPTS), c)
        sync(); dt = time.time() - t0
        pk = torch.cuda.max_memory_allocated() / 2**30
        row.append(f"chunk {c}: {dt:5.2f}s {pk:.2f}GB {len(dets)} dets")
        if k > 0:
            times[c].append(dt)
            peaks[c] = max(peaks[c], pk)
    print(("warm-up " if k == 0 else "        ") + p.name[:30].ljust(30) + "  " + " | ".join(row))

print("\naverage vehicle query (excluding warm-up):")
for c in CHUNKS:
    if times[c]:
        print(f"  {c} prompt(s) per call: {sum(times[c]) / len(times[c]):.2f} s   peak GPU mem {peaks[c]:.2f} GB")
print("Pick the fastest whose peak stays below ~6.5 GB, then use: --prompt-chunk N")