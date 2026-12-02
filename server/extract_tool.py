#!/usr/bin/env python3
"""
Runs ON THE GPU SERVER (python3, standard library only). Uploaded by extract_ui.py to
<OUTPUT_ROOT>/_tool/extract_tool.py. Every read of a video and every write happens on the server.

  python3 extract_tool.py index   ROOT                       -> JSON {source: extraction info}
  python3 extract_tool.py info    ROOT < paths.json          -> JSON {path: {duration,w,h,thumb}}
  python3 extract_tool.py extract ROOT VIDEO NAME STEP BATCH [LIMIT]
  python3 extract_tool.py job     ROOT JOBFILE               (run detached with setsid nohup)
  python3 extract_tool.py status  ROOT < names.json          -> JSON {name: state}

Output: ROOT/<name>/batch_NNN/images/<name>_t000005s.jpg + ROOT/<name>/_extract.json (= verified, done)
"""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
FFMPEG = str(HOME / ".local/bin/ffmpeg")
FFPROBE = str(HOME / ".local/bin/ffprobe")
GPU = os.environ.get("EXTRACT_GPU", "1")
PARALLEL = int(os.environ.get("EXTRACT_PARALLEL", "6"))
# folders that must never be written to (colon-separated), e.g. another team's data
PROTECTED = [Path(os.path.expanduser(p)) for p in os.environ.get("EXTRACT_PROTECTED", "").split(":") if p]


def out_dir(root: Path, name: str) -> Path:
    """ROOT/<name>, refusing anything outside ROOT or inside a protected folder."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or (name.startswith((".", "_")) and name != "_test"):
        raise SystemExit(f"bad output name {name!r}: letters, digits, . _ - only")
    d = (root / name).resolve()
    r = root.resolve()
    if r not in d.parents:
        raise SystemExit(f"{d} is outside {r}")
    if any(p.resolve() == d or p.resolve() in d.parents for p in PROTECTED):
        raise SystemExit(f"{d} is protected")
    return d


def write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


# ---------------------------------------------------------------- index / info
def cmd_index(root: Path):
    idx = {}
    if root.is_dir():
        for j in root.glob("*/_extract.json"):
            try:
                m = json.loads(j.read_text())
                idx[m["source"]] = {"name": m["name"], "step": m["step"], "frames": m["frames"],
                                    "batches": m["batches"], "where": str(j.parent)}
            except Exception:
                pass
    print(json.dumps(idx))


def probe(path):
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", path],
                       capture_output=True, text=True, timeout=120)
    j = json.loads(p.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    return {"duration": float(j.get("format", {}).get("duration") or 0), "w": s.get("width"), "h": s.get("height")}


def one_info(root: Path, path: str):
    cache = root / "_thumbs"
    key = hashlib.md5(path.encode()).hexdigest()
    jf, tf = cache / f"{key}.json", cache / f"{key}.jpg"
    try:
        info = json.loads(jf.read_text()) if jf.exists() else None
        if info is None:
            info = probe(path)
            write_json(jf, info)
        if not tf.exists():
            ss = 60 if info["duration"] > 70 else max(info["duration"] / 2, 0)
            tmp = cache / f"{key}.tmp.jpg"
            subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-ss", str(ss), "-i", path, "-frames:v", "1",
                            "-vf", "scale=480:-2", "-q:v", "4", "-y", str(tmp)], timeout=120)
            if tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(tf)
        info["thumb"] = str(tf) if tf.exists() else None
    except Exception as e:
        info = {"error": f"{type(e).__name__}: {e}"}
    return path, info


def cmd_info(root: Path):
    paths = json.loads(sys.stdin.read() or "[]")
    (root / "_thumbs").mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(PARALLEL) as ex:
        res = dict(ex.map(lambda p: one_info(root, p), paths))
    print(json.dumps(res))


# ---------------------------------------------------------------- extraction
SHOWINFO = re.compile(r"\bn:\s*(\d+)\b.*?\bpts_time:\s*([-\d.]+)")


def extract(root: Path, video: str, name: str, step: float, batch: int, limit: float = 0, force=False):
    d = out_dir(root, name)
    if (d / "_extract.json").exists() and not force:
        prev = json.loads((d / "_extract.json").read_text()).get("source")
        if prev != video:
            return f"failed: output name {name!r} already holds {prev}; choose another name or confirm overwrite"
        return "skip"
    if (d / "_status.json").exists():
        pid = json.loads((d / "_status.json").read_text()).get("pid")
        if pid and pid != os.getpid() and Path(f"/proc/{pid}").exists():
            return f"failed: {name!r} is being extracted right now by pid {pid}"
    if d.exists():
        shutil.rmtree(d)                                  # our own unfinished/forced output only
    tmp = d / "_tmp"
    tmp.mkdir(parents=True)
    log = d / "_ffmpeg.log"
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    dur = probe(video)["duration"]
    span = min(dur, limit) if limit else dur
    write_json(d / "_status.json", {"state": "running", "started": started, "pid": os.getpid(),
                                    "expected": int(span // step) + 1, "source": video})

    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-hwaccel", "cuda", "-hwaccel_device", GPU]
    if limit:
        cmd += ["-t", str(limit)]
    cmd += ["-i", video, "-vf", f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{step})',showinfo",
            "-fps_mode", "vfr", "-q:v", "2", "-start_number", "0", str(tmp / "tmp_%06d.jpg")]
    with open(log, "w") as lf:
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=lf, stdin=subprocess.DEVNULL).returncode

    # rename tmp_<n>.jpg -> <name>_t<seconds>s.jpg using the real timestamps (PTS) from showinfo
    frames = []
    for line in log.read_text(errors="replace").splitlines():
        if "Parsed_showinfo" not in line:
            continue
        m = SHOWINFO.search(line)
        if m:
            f = tmp / f"tmp_{int(m.group(1)):06d}.jpg"
            if f.exists():
                frames.append((float(m.group(2)), f))
    frames.sort(key=lambda x: x[0])
    whole = float(step).is_integer() and step >= 1
    names_seen, moved = set(), []
    for k, (t, f) in enumerate(frames):
        stamp = f"t{int(round(t)):06d}s" if whole else f"t{int(round(t * 1000)):09d}ms"
        fname = f"{name}_{stamp}.jpg"
        if fname in names_seen:                           # two frames rounding to the same second
            fname = f"{name}_t{int(round(t * 1000)):09d}ms.jpg"
        names_seen.add(fname)
        dst = d / f"batch_{len(moved) // batch + 1:03d}" / "images" / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        f.replace(dst)
        moved.append((t, dst))

    # verify: ffmpeg ok, frames > 0, no leftovers, no identical files
    leftovers = sorted(p.name for p in tmp.glob("*"))
    hashes = {}
    dups = []
    for t, p in moved:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in hashes:
            dups.append([hashes[h].name, p.name])
        else:
            hashes[h] = p
    problems = []
    if rc != 0:
        problems.append(f"ffmpeg exit code {rc} (see _ffmpeg.log)")
    if not moved:
        problems.append("no frames extracted")
    if leftovers:
        problems.append(f"{len(leftovers)} tmp files without a timestamp: {leftovers[:5]}")
    if dups:
        problems.append(f"{len(dups)} duplicate frames: {dups[:5]}")
    info = {"source": video, "name": name, "step": step, "batch_size": batch, "limit_s": limit or None,
            "frames": len(moved), "batches": (len(moved) + batch - 1) // batch,
            "first_t": round(moved[0][0], 3) if moved else None, "last_t": round(moved[-1][0], 3) if moved else None,
            "video_duration_s": round(dur, 2), "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ffmpeg_exit_code": rc, "gpu": GPU}
    if problems:
        info["problems"] = problems
        write_json(d / "_failed.json", info)
        (d / "_status.json").unlink(missing_ok=True)
        return "failed: " + "; ".join(problems)
    if not leftovers:
        tmp.rmdir()
    write_json(d / "_extract.json", info)                 # written LAST: this is the ✅
    (d / "_status.json").unlink(missing_ok=True)
    return f"ok {len(moved)} frames"


def cmd_job(root: Path, jobfile: str):
    jobs = json.loads(Path(jobfile).read_text())
    print(f"{time.strftime('%H:%M:%S')} job: {len(jobs)} video(s), {PARALLEL} in parallel, GPU {GPU}", flush=True)

    def go(j):
        try:
            r = extract(root, j["video"], j["name"], float(j["step"]), int(j["batch"]),
                        float(j.get("limit") or 0), bool(j.get("force")))
        except BaseException as e:                       # one bad video must not stop the others
            r = f"failed: {type(e).__name__}: {e}"
            try:
                write_json(out_dir(root, j["name"]) / "_failed.json", {"source": j["video"], "problems": [r]})
            except BaseException:
                pass
        print(f"{time.strftime('%H:%M:%S')} {j['name']}: {r}", flush=True)
        return r

    with cf.ThreadPoolExecutor(PARALLEL) as ex:
        results = list(ex.map(go, jobs))
    ok = sum(r.startswith(("ok", "skip")) for r in results)
    print(f"{time.strftime('%H:%M:%S')} job finished: {ok}/{len(jobs)} ok", flush=True)

    # extraction -> SAM 3 chaining: only when the UI passes AUTO_ANNOTATE=1 (config.yaml auto_annotate)
    if os.environ.get("AUTO_ANNOTATE") == "1":
        done = [j["name"] for j, r in zip(jobs, results) if r.startswith(("ok", "skip"))]
        annotate(root, done, os.environ["ANNOTATE_PYTHON"], os.environ["ANNOTATE_MODEL"],
                 int(os.environ.get("ANNOTATE_SHARDS", "6")), os.environ.get("ANNOTATE_GPU", "1"),
                 int(os.environ.get("ANNOTATE_PROMPT_CHUNK", "7")), os.environ.get("ANNOTATE_WAIT_FOR") or None)


def cmd_status(root: Path):
    names = json.loads(sys.stdin.read() or "[]")
    res = {}
    for n in names:
        d = root / n
        try:
            if (d / "_extract.json").exists():
                m = json.loads((d / "_extract.json").read_text())
                res[n] = {"state": "done", "frames": m["frames"], "batches": m["batches"]}
            elif (d / "_failed.json").exists():
                res[n] = {"state": "failed", "problems": json.loads((d / "_failed.json").read_text()).get("problems")}
            elif (d / "_status.json").exists():
                s = json.loads((d / "_status.json").read_text())
                done = sum(1 for _ in (d / "_tmp").glob("tmp_*.jpg")) if (d / "_tmp").is_dir() else 0
                alive = Path(f"/proc/{s.get('pid')}").exists()
                res[n] = {"state": "running" if alive else "stopped", "done": done, "expected": s.get("expected")}
            else:
                res[n] = {"state": "queued"}
        except Exception as e:
            res[n] = {"state": "error", "problems": [str(e)]}
    print(json.dumps(res))


# ---------------------------------------------------------------- browse (read only)
STAMP = re.compile(r"_t(\d+)(s|ms)\.jpg$")


def stamp_s(fname):
    m = STAMP.search(fname)
    if not m:
        return None
    return int(m.group(1)) / (1000 if m.group(2) == "ms" else 1)


def browse_dir(root: Path, name: str) -> Path:
    d = (root / name).resolve()
    if root.resolve() not in d.parents or not d.is_dir():
        raise SystemExit(f"no such extraction: {name}")
    return d


def count(p: Path, suffix):
    return sum(1 for e in os.scandir(p) if e.name.endswith(suffix)) if p.is_dir() else 0


def cmd_list(root: Path):
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        e = {"name": d.name, "batches": 0, "images": 0, "labels": 0}
        for b in d.glob("batch_*"):
            e["batches"] += 1
            e["images"] += count(b / "images", ".jpg")
            e["labels"] += count(b / "labels", ".txt")
        try:
            if (d / "_extract.json").exists():
                m = json.loads((d / "_extract.json").read_text())
                e.update(state="done", source=m["source"], step=m["step"], frames=m["frames"], finished=m["finished"])
            elif (d / "_failed.json").exists():
                m = json.loads((d / "_failed.json").read_text())
                e.update(state="failed", source=m.get("source"), problems=m.get("problems"))
            elif (d / "_status.json").exists():
                m = json.loads((d / "_status.json").read_text())
                e.update(state="running" if Path(f"/proc/{m.get('pid')}").exists() else "stopped", source=m.get("source"))
            else:
                e["state"] = "incomplete"
        except Exception as ex:
            e.update(state="error", problems=[str(ex)])
        out.append(e)
    print(json.dumps(out))


def cmd_tree(root: Path, name: str, deep: bool):
    d = browse_dir(root, name)
    meta = json.loads((d / "_extract.json").read_text()) if (d / "_extract.json").exists() else {}
    step, bsize = float(meta.get("step") or 0), int(meta.get("batch_size") or 0)
    batches, all_frames, bad_files = [], [], []
    for b in sorted(d.glob("batch_*")):
        imgs = sorted((b / "images").glob("*.jpg")) if (b / "images").is_dir() else []
        n_lab = count(b / "labels", ".txt")
        times = [stamp_s(p.name) for p in imgs]
        size = 0
        for p in imgs:
            st_ = p.stat()
            size += st_.st_size
            with open(p, "rb") as f:                       # a complete JPEG starts FFD8 and ends FFD9
                head = f.read(2)
                f.seek(-2, 2)
                tail = f.read(2)
            if st_.st_size < 1000 or head != b"\xff\xd8" or tail != b"\xff\xd9":
                bad_files.append(f"{b.name}/{p.name}")
        all_frames += [(t, b.name, p) for t, p in zip(times, imgs)]
        batches.append({"batch": b.name, "images": len(imgs), "labels": n_lab,
                        "from_s": times[0] if times else None, "to_s": times[-1] if times else None,
                        "mb": round(size / 2**20, 1), "other": sorted(x.name for x in b.iterdir() if x.name not in ("images", "labels"))})
    top = [{"file": p.name, "kb": round(p.stat().st_size / 1024, 1)} for p in sorted(d.iterdir()) if p.is_file()]

    checks = []
    def chk(label, ok, detail="", warn=False):
        """warn=True: a problem of the SOURCE video (shown as a warning), not a broken extraction."""
        level = "pass" if ok else ("warn" if warn else "fail")
        checks.append({"check": label, "ok": level != "fail", "level": level, "detail": detail})

    def hms(x):
        x = int(round(x))
        return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}"

    total = len(all_frames)
    chk("Verified by the extractor (_extract.json)", bool(meta),
        "" if meta else ("failed: " + "; ".join(json.loads((d / '_failed.json').read_text()).get("problems", []))
                         if (d / "_failed.json").exists() else "not finished"))
    if meta:
        chk("Frames on disk = frames recorded", total == meta["frames"], f"{total} on disk, {meta['frames']} recorded")
        sizes = [b["images"] for b in batches]
        ok = all(s == bsize for s in sizes[:-1]) and (not sizes or 0 < sizes[-1] <= bsize)
        chk(f"Batch sizes ({bsize} each, last may be smaller)", ok, ", ".join(map(str, sizes)) if not ok else f"{len(sizes)} batches")
    names_ok = [p.name.startswith(name + "_t") and stamp_s(p.name) is not None for _, _, p in all_frames]
    chk("File names = <folder>_t<time>.jpg", all(names_ok), f"{names_ok.count(False)} wrong" if not all(names_ok) else "")
    ts = [t for t, _, _ in all_frames]
    chk("Time order matches batch order", all(a < b for a, b in zip(ts, ts[1:])) if all(t is not None for t in ts) else False)
    if step and len(ts) > 1:
        gaps = [round(b - a, 3) for a, b in zip(ts, ts[1:])]
        off = [g for g in gaps if abs(g - step) > 1.0]         # names are rounded to whole seconds
        big = [(round(a), round(b)) for a, b in zip(ts, ts[1:]) if b - a > 2 * step]
        hist = {}
        for g in gaps:
            hist[g] = hist.get(g, 0) + 1
        common = ", ".join(f"{k:g} s × {v}" for k, v in sorted(hist.items(), key=lambda x: -x[1])[:3])
        holes = ", ".join(f"{hms(a)}-{hms(b)}" for a, b in big[:5])
        chk(f"Frames every {step:g} s", not big,
            (f"{len(big)} stretch(es) of the video gave no frames: {holes} (damaged there in the source). " if big else "")
            + f"gaps: {common}" + (" (4 s = name rounding)" if step == 3 and 4 in hist else ""), warn=True)
    if meta and ts:
        dur = meta.get("limit_s") or meta.get("video_duration_s") or 0
        head_miss, tail_miss = ts[0], (dur - ts[-1]) if dur else 0
        if dur and ts[-1] > dur + step:                     # header length is wrong (seen on damaged files)
            chk("Frames cover the whole video", False, f"frames run to {hms(ts[-1])} but the video header says "
                f"{hms(dur)}: the header is wrong, coverage can't be checked", warn=True)
        elif dur and (ts[-1] - ts[0]) < 0.5 * dur:          # stopped half way: a real extraction failure
            chk("Frames cover the whole video", False, f"only {hms(ts[0])} to {hms(ts[-1])} of {hms(dur)}")
        else:
            ok = head_miss <= 15 and tail_miss <= 2 * step + 4
            why = []
            if head_miss > 15:
                why.append(f"first {head_miss:.0f} s")
            if tail_miss > 2 * step + 4:
                why.append(f"last {tail_miss:.0f} s")
            chk("Frames cover the whole video", ok, f"{hms(ts[0])} to {hms(ts[-1])} of {hms(dur)}"
                + (f"; no frames in the {' and '.join(why)} (undecodable start / cut-off end of the recording)" if why else ""),
                warn=True)
    chk("No leftover temp files", not (d / "_tmp").exists(), "_tmp/ still there" if (d / "_tmp").exists() else "")
    chk("Every JPEG complete (not empty or cut off)", not bad_files, f"{len(bad_files)} bad: {bad_files[:5]}" if bad_files else "")
    n_lab = sum(b["labels"] for b in batches)
    if n_lab or any((d / f).exists() for f in ("_annotate.json", "_annotate_status.json", "_annotate_failed.json")):
        running = (d / "_annotate_status.json").exists()
        unlabelled = [f"{b}/{p.name}" for _, b, p in all_frames if not (d / b / "labels" / (p.stem + ".txt")).exists()]
        extra = n_lab - (total - len(unlabelled))
        chk("SAM 3: every frame has its label file", not unlabelled and not extra and not running,
            ("SAM 3 is running now. " if running else "")
            + f"{total - len(unlabelled)}/{total} labelled" + (f", e.g. missing {unlabelled[:3]}" if unlabelled else "")
            + (f", {extra} label files without an image" if extra else "")
            + ("; verified (_annotate.json)" if (d / "_annotate.json").exists() else ""), warn=running)
    if deep:
        seen, dups = {}, []
        for _, b, p in all_frames:
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen:
                dups.append(f"{seen[h]} = {b}/{p.name}")
            else:
                seen[h] = f"{b}/{p.name}"
        chk("No identical frames (md5 of every file)", not dups, f"{len(dups)}: {dups[:3]}" if dups else f"{total} files checked")
    print(json.dumps({"name": name, "path": str(d), "meta": meta, "files": top, "batches": batches, "checks": checks}))


def cmd_frames(root: Path, name: str, batch: str):
    """Small thumbnails of one batch, made with one ffmpeg call and cached in ROOT/_thumbs/frames/."""
    d = browse_dir(root, name)
    imgs = sorted((d / batch / "images").glob("*.jpg"))
    cache = root / "_thumbs" / "frames" / name / batch
    have = sorted(cache.glob("*.jpg")) if cache.is_dir() else []
    sig = cache / "_files.json"
    names = [p.name for p in imgs]
    if len(have) != len(imgs) or not sig.exists() or json.loads(sig.read_text()) != names:
        if cache.exists():
            shutil.rmtree(cache)
        cache.mkdir(parents=True)
        lst = cache / "_list.txt"                           # explicit file list: same order as `names`
        lst.write_text("".join(f"file '{p}'\n" for p in imgs))
        subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-vf", "scale=360:-2", "-fps_mode", "passthrough", "-q:v", "5", "-start_number", "0", str(cache / "%05d.jpg")],
                       timeout=300)
        lst.unlink(missing_ok=True)
        write_json(sig, names)
    res = [{"file": p.name, "path": str(p), "thumb": str(cache / f"{k:05d}.jpg"), "kb": round(p.stat().st_size / 1024)}
           for k, p in enumerate(imgs)]
    print(json.dumps(res))


# ---------------------------------------------------------------- SAM 3 auto-annotation
def annotate(root: Path, names, python, model, shards=6, gpu="1", prompt_chunk=7, wait_for=None):
    """SAM 3 on finished extractions: <name>/batch_NNN/images -> batch_NNN/labels. Waits for `wait_for`
    processes (pgrep -f pattern) to end, holds ROOT/_jobs/annotate.lock so only one SAM 3 run uses the
    GPU at a time, runs `shards` processes, then verifies and writes <name>/_annotate.json."""
    import fcntl
    names = [n for n in names if (root / n / "_extract.json").exists()]
    if not names:
        print("annotate: nothing to do (no finished extractions given)", flush=True)
        return
    me = os.getpid()
    while wait_for:
        p = subprocess.run(["pgrep", "-f", wait_for], capture_output=True, text=True)

        def real_sam3(pid):
            # other queued launchers carry the pattern in their own "--wait-for ..." argument: not SAM 3 runs
            try:
                return b"extract_tool.py" not in Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                return False

        pids = [x for x in p.stdout.split() if int(x) != me and real_sam3(x)]
        if not pids:
            break
        print(f"{time.strftime('%H:%M:%S')} annotate: waiting for {len(pids)} '{wait_for}' process(es) to finish", flush=True)
        time.sleep(300)
    jobs = root / "_jobs"
    jobs.mkdir(exist_ok=True)
    lock = open(jobs / "annotate.lock", "w")
    print(f"{time.strftime('%H:%M:%S')} annotate: waiting for the GPU lock", flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)                      # released when this process ends
    for n in names:
        write_json(root / n / "_annotate_status.json", {"state": "running", "pid": me,
                                                        "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    tool = Path(__file__).parent
    lst = jobs / f"annotate_{time.strftime('%Y%m%d_%H%M%S')}_{me}.txt"
    lst.write_text("\n".join(names) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    print(f"{time.strftime('%H:%M:%S')} annotate: {len(names)} folder(s), {shards} shards on GPU {gpu}", flush=True)
    procs = []
    for k in range(shards):
        log = open(jobs / f"{lst.stem}_shard{k}.log", "w")
        procs.append(subprocess.Popen([os.path.expanduser(python), str(tool / "annotate_runner.py"), "--root", str(root),
                                       "--names", str(lst), "--model", os.path.expanduser(model), "--shard", str(k),
                                       "--num-shards", str(shards), "--prompt-chunk", str(prompt_chunk)],
                                      stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=str(tool)))
    rcs = [p.wait() for p in procs]
    print(f"{time.strftime('%H:%M:%S')} annotate: shards finished, exit codes {rcs}", flush=True)
    for n in names:
        d = root / n
        imgs = labs = 0
        missing = []
        for b in sorted(d.glob("batch_*")):
            for p in (b / "images").glob("*.jpg"):
                imgs += 1
                if (b / "labels" / (p.stem + ".txt")).exists():
                    labs += 1
                elif len(missing) < 5:
                    missing.append(f"{b.name}/{p.name}")
        info = {"frames": imgs, "labelled": labs, "model": model, "shards": shards, "shard_exit_codes": rcs,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        (d / "_annotate_status.json").unlink(missing_ok=True)
        if labs == imgs and imgs and not any(rcs):
            write_json(d / "_annotate.json", info)
            (d / "_annotate_failed.json").unlink(missing_ok=True)
            print(f"  {n}: ok, {labs}/{imgs} frames labelled", flush=True)
        else:
            info["missing_examples"] = missing
            write_json(d / "_annotate_failed.json", info)
            print(f"  {n}: INCOMPLETE {labs}/{imgs} (run again to resume)", flush=True)


def cmd_annotate(root: Path, argv):
    import argparse
    ap = argparse.ArgumentParser(prog="extract_tool.py annotate ROOT")
    ap.add_argument("names_file", help="one extraction folder name per line")
    ap.add_argument("--python", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--prompt-chunk", type=int, default=7)
    ap.add_argument("--wait-for", default=None, help="pgrep -f pattern of jobs to wait for first")
    a = ap.parse_args(argv)
    names = [x.strip() for x in Path(a.names_file).read_text().splitlines() if x.strip()]
    annotate(root, names, a.python, a.model, a.shards, a.gpu, a.prompt_chunk, a.wait_for)


# ---------------------------------------------------------------- folder pipeline
def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def cmd_pipeline(root: Path, argv):
    """Extract whole video folders one after another; as soon as a folder is extracted and verified, SAM 3
    starts on it (in the background, one SAM 3 run at a time via the GPU lock) while the next folder
    extracts. Optional --annotate-first: SAM 3 on already-extracted folders right away.
    --dry-run only checks and prints the plan."""
    import argparse
    ap = argparse.ArgumentParser(prog="extract_tool.py pipeline ROOT")
    ap.add_argument("--base", required=True, help="video root the default names are relative to")
    ap.add_argument("--label", required=True, help="name prefix, e.g. siteA")
    ap.add_argument("--folders", nargs="+", required=True)
    ap.add_argument("--step", type=float, required=True)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--annotate-first", default=None, help="file with folder names for SAM 3 right away")
    ap.add_argument("--python", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--prompt-chunk", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    base = Path(os.path.expanduser(a.base))
    run_id = time.strftime("%Y%m%d_%H%M%S")
    jobs_dir = root / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    # ---- plan + checks
    groups, problems, names_all = [], [], {}
    for f in a.folders:
        fd = Path(os.path.expanduser(f))
        vids = sorted(p for p in fd.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".ts"))
        jobs = []
        for v in vids:
            name = safe_name("_".join([a.label, *v.parent.relative_to(base).parts, v.stem]))
            if name in names_all:
                problems.append(f"name clash: {name} <- {v} and {names_all[name]}")
            names_all[name] = v
            d = root / name
            state = "done" if (d / "_extract.json").exists() else "exists-unfinished" if d.exists() else "new"
            if state == "done":
                prev = json.loads((d / "_extract.json").read_text()).get("source")
                if prev != str(v):
                    problems.append(f"{name} already holds another video: {prev}")
            jobs.append({"video": str(v), "name": name, "step": a.step, "batch": a.batch, "state": state})
        groups.append({"folder": str(fd), "jobs": jobs})
    free = shutil.disk_usage(root).free
    n_new = sum(j["state"] != "done" for g in groups for j in g["jobs"])
    log(f"plan {run_id}: {len(groups)} folders, {sum(len(g['jobs']) for g in groups)} videos "
        f"({n_new} to extract), step {a.step:g} s, batches of {a.batch}, disk free {free / 2**40:.1f} TB")
    for g in groups:
        st = {}
        for j in g["jobs"]:
            st[j["state"]] = st.get(j["state"], 0) + 1
        log(f"  {g['folder']}: {len(g['jobs'])} videos {st}  e.g. {g['jobs'][0]['name'] if g['jobs'] else '-'}")
    if a.annotate_first:
        first = [x.strip() for x in Path(a.annotate_first).read_text().splitlines() if x.strip()]
        ok_first = [n for n in first if (root / n / "_extract.json").exists()]
        log(f"  SAM 3 first on {len(ok_first)}/{len(first)} already-extracted folders from {a.annotate_first}")
    for p in problems:
        log("  PROBLEM: " + p)
    if problems:
        raise SystemExit("not started: fix the problems above")
    if a.dry_run:
        log("dry run only, nothing started")
        return

    def start_annotate(names, tag):
        lst = jobs_dir / f"{run_id}_{tag}_names.txt"
        lst.write_text("\n".join(names) + "\n")
        out = open(jobs_dir / f"{run_id}_{tag}_annotate.log", "w")
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "annotate", str(root), str(lst),
                          "--python", a.python, "--model", a.model, "--shards", str(a.shards), "--gpu", GPU,
                          "--prompt-chunk", str(a.prompt_chunk),
                          "--wait-for", "annotate_sam3.py --images"],   # never overlap another SAM 3 run
                         stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        log(f"SAM 3 queued for {len(names)} folder(s) [{tag}] -> _jobs/{lst.name}")

    if a.annotate_first:
        start_annotate(ok_first, "first")
    summary = []
    for k, g in enumerate(groups, 1):
        tag = f"g{k}"
        (jobs_dir / f"{run_id}_{tag}.json").write_text(json.dumps(
            [{key: j[key] for key in ("video", "name", "step", "batch")} for j in g["jobs"]], indent=1))
        log(f"[{k}/{len(groups)}] extracting {g['folder']} ({len(g['jobs'])} videos, {PARALLEL} at a time, GPU {GPU})")

        def go(j):
            try:
                return extract(root, j["video"], j["name"], a.step, a.batch)
            except BaseException as e:
                try:
                    write_json(out_dir(root, j["name"]) / "_failed.json", {"source": j["video"], "problems": [str(e)]})
                except BaseException:
                    pass
                return f"failed: {type(e).__name__}: {e}"

        with cf.ThreadPoolExecutor(PARALLEL) as ex:
            res = list(ex.map(go, g["jobs"]))
        ok = [j["name"] for j, r in zip(g["jobs"], res) if r.startswith(("ok", "skip"))]
        bad = [(j["name"], r) for j, r in zip(g["jobs"], res) if not r.startswith(("ok", "skip"))]
        log(f"[{k}/{len(groups)}] extracted {len(ok)}/{len(g['jobs'])} ok, {len(bad)} failed")
        for n, r in bad:
            log(f"    FAILED {n}: {r[:200]}")
        summary.append((g["folder"], len(g["jobs"]), len(ok), len(bad)))
        if ok:
            start_annotate(ok, tag)
    log("all extractions finished:")
    for f, n, ok, bad in summary:
        log(f"  {f}: {ok}/{n} ok, {bad} failed")
    log("SAM 3 continues in the background, one folder group at a time (see _jobs/*_annotate.log)")


# ---------------------------------------------------------------- adopt an existing extraction
def adopt(root: Path, src_dir: Path, video: str, name: str, step: float, batch: int, log: Path | None):
    """Arrange an existing flat folder of <x>_t<sec>s.jpg frames in the standard layout using HARD LINKS:
    no extra disk space, and the source folder is only read (never moved, renamed or changed)."""
    d = out_dir(root, name)
    if (d / "_extract.json").exists():
        return "skip"
    if d.exists():
        shutil.rmtree(d)                                  # our own unfinished output only
    src = sorted((p for p in src_dir.glob("*.jpg") if stamp_s(p.name) is not None), key=lambda p: stamp_s(p.name))
    if not src:
        return f"failed: no frames in {src_dir}"
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    method = "hardlink"
    for k, p in enumerate(src):
        m = STAMP.search(p.name)
        dst = d / f"batch_{k // batch + 1:03d}" / "images" / f"{name}_t{m.group(1)}{m.group(2)}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p, dst)
        except OSError:                                   # other disk: fall back to a copy
            shutil.copy2(p, dst)
            method = "copy"
    if log and log.exists():
        shutil.copy2(log, d / "_ffmpeg.log")
    n = len(src)
    on_disk = sum(1 for _ in d.glob("batch_*/images/*.jpg"))
    times = [stamp_s(p.name) for p in src]
    info = {"source": video, "name": name, "step": step, "batch_size": batch, "limit_s": None,
            "frames": n, "batches": (n + batch - 1) // batch, "first_t": times[0], "last_t": times[-1],
            "video_duration_s": round(probe(video)["duration"], 2) if Path(video).exists() else None,
            "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "ffmpeg_exit_code": 0,
            "adopted_from": str(src_dir), "method": method}
    if on_disk != n:
        info["problems"] = [f"{on_disk} files arranged, {n} in the source"]
        write_json(d / "_failed.json", info)
        return "failed: " + info["problems"][0]
    write_json(d / "_extract.json", info)
    return f"ok {n} frames ({method})"


def cmd_adopt(root: Path, argv):
    """Bring an extraction made elsewhere (flat folders <frames-root>/<video>/<video>_tNNNs.jpg, only READ)
    into the standard layout ROOT/<prefix>_<video>/batch_NNN/images/ with hard links (no extra space).
    With --labels-root, also copy matching SAM 3 label files (<labels-root>/<video>/labels/<video>_tNNNs.txt)
    into batch_NNN/labels/ and write _annotate.json when every frame has its label."""
    import argparse
    ap = argparse.ArgumentParser(prog="extract_tool.py adopt ROOT")
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--videos-root", required=True, help="where the source videos are (recorded as source)")
    ap.add_argument("--prefix", required=True, help="output name prefix, e.g. siteA")
    ap.add_argument("--step", type=float, required=True, help="step the frames were extracted with (s)")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--ext", default=".mp4", help="video file extension")
    ap.add_argument("--labels-root", default=None)
    a = ap.parse_args(argv)
    fr, vr = Path(os.path.expanduser(a.frames_root)), Path(os.path.expanduser(a.videos_root))
    for src_dir in sorted(p for p in fr.iterdir() if p.is_dir() and not p.name.startswith("_")):
        stem, name = src_dir.name, f"{a.prefix}_{src_dir.name}"
        log = fr / "_logs" / f"{stem}.ffmpeg.log"
        r = adopt(root, src_dir, str(vr / f"{stem}{a.ext}"), name, a.step, a.batch, log if log.exists() else None)
        print(f"{time.strftime('%H:%M:%S')} {name}: {r}", flush=True)
        if not a.labels_root or not r.startswith(("ok", "skip")):
            continue
        d, src = root / name, Path(os.path.expanduser(a.labels_root)) / stem / "labels"
        imgs = labs = 0
        missing = []
        for b in sorted(d.glob("batch_*")):
            (b / "labels").mkdir(exist_ok=True)
            for p in sorted((b / "images").glob("*.jpg")):
                imgs += 1
                lab = src / (p.stem[len(a.prefix) + 1:] + ".txt")
                if lab.exists():
                    shutil.copyfile(lab, b / "labels" / (p.stem + ".txt"))
                    labs += 1
                elif len(missing) < 5:
                    missing.append(p.name)
        info = {"frames": imgs, "labelled": labs, "copied_from": str(src), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        if labs == imgs and imgs:
            write_json(d / "_annotate.json", info)
            print(f"  labels ok {labs}/{imgs}", flush=True)
        else:
            info["missing_examples"] = missing
            write_json(d / "_annotate_failed.json", info)
            print(f"  labels INCOMPLETE {labs}/{imgs}, e.g. {missing[:3]}", flush=True)


def main():
    cmd, root = sys.argv[1], Path(os.path.expanduser(sys.argv[2]))
    if cmd == "annotate":
        return cmd_annotate(root, sys.argv[3:])
    if cmd == "pipeline":
        return cmd_pipeline(root, sys.argv[3:])
    if cmd == "adopt":
        return cmd_adopt(root, sys.argv[3:])
    if cmd == "list":
        return cmd_list(root)
    if cmd == "tree":
        return cmd_tree(root, sys.argv[3], len(sys.argv) > 4 and sys.argv[4] == "deep")
    if cmd == "frames":
        return cmd_frames(root, sys.argv[3], sys.argv[4])
    if cmd == "index":
        cmd_index(root)
    elif cmd == "info":
        cmd_info(root)
    elif cmd == "extract":
        v, n, s, b = sys.argv[3:7]
        lim = float(sys.argv[7]) if len(sys.argv) > 7 else 0
        print(extract(root, v, n, float(s), int(b), lim))
    elif cmd == "job":
        cmd_job(root, sys.argv[3])
    elif cmd == "status":
        cmd_status(root)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
