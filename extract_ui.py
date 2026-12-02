"""
Frame extraction UI for a remote GPU server.   streamlit run extract_ui.py

Everything heavy runs ON THE SERVER: listing videos, thumbnails, ffmpeg, verification.
This laptop only shows the UI; thumbnails are held in memory, never written to disk here.
One SSH connection (remote.Remote) is opened per UI process and reused for every call.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path, PurePosixPath

import streamlit as st
import yaml

import browse_view
from remote import HOSTS, Remote

HERE = Path(__file__).parent
_cfg_file = HERE / "config.yaml"
if not _cfg_file.exists():
    raise SystemExit("config.yaml missing: copy config.example.yaml to config.yaml and fill in your values")
CFG = yaml.safe_load(_cfg_file.read_text())
PROTECTED = ":".join(CFG.get("protected_paths") or [])          # passed to the server tool
TOOL_SRC = HERE / "server" / "extract_tool.py"
PAGE = 30                                        # video cards per page
NAME_OK = re.compile(r"[A-Za-z0-9._-]+")

st.set_page_config(page_title="Frame extraction", page_icon=":material/movie:", layout="wide")


# ------------------------------------------------------------------ server access
@st.cache_resource(show_spinner="Connecting to the GPU server...")
def server():
    r = Remote(hosts=tuple(CFG.get("ssh_hosts") or HOSTS), log=lambda m: print("[ssh]", m, flush=True)).connect()
    home = r.run("echo $HOME")[1].strip()
    root = CFG["output_root"].replace("~", home, 1)
    r.run(f"mkdir -p '{root}/_tool' '{root}/_jobs' '{root}/_thumbs'")
    for src in (TOOL_SRC, HERE / "server" / "annotate_runner.py", HERE / "annotate_sam3.py"):
        r.put_text(f"{root}/_tool/{src.name}", src.read_text(encoding="utf-8"))
    return r, home, root


R, HOME, ROOT = server()
TOOL = f"python3 '{ROOT}/_tool/extract_tool.py'"


def q(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def tool(cmd, stdin=None, timeout=600):
    rc, out, err = R.run(f"{TOOL} {cmd} {q(ROOT)}", stdin=stdin, timeout=timeout)
    if rc != 0:
        raise RuntimeError(err[-800:] or out[-800:])
    return json.loads(out)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


@st.cache_data(ttl=600, show_spinner="Listing videos on the server...")
def scan():
    """{folder: {"label", "videos": [paths]}} for every folder that directly holds videos."""
    folders = {}
    for vr in CFG["video_roots"]:
        base = vr["path"].replace("~", HOME, 1)
        rc, out, _ = R.run(f"find {q(base)} -type f \\( -iname '*.mp4' -o -iname '*.ts' \\) | sort", timeout=120)
        for p in out.splitlines():
            d = str(PurePosixPath(p).parent)
            folders.setdefault(d, {"label": vr["label"], "base": base, "videos": []})["videos"].append(p)
    return folders


@st.cache_data(ttl=20, show_spinner=False)
def index():
    return tool("index")


def server_jobs(n=5):
    """Most recent jobs, read from the server so progress survives a UI restart."""
    rc, out, _ = R.run(f"ls -1t {q(ROOT)}/_jobs/*.json 2>/dev/null | head -{n}")
    jobs = []
    for jf in out.split():
        try:
            names = [j["name"] for j in json.loads(R.read_bytes(jf))]
            jobs.append({"id": PurePosixPath(jf).stem, "names": names})
        except Exception:
            pass
    return jobs


def default_name(path: str, folder: dict) -> str:
    rel = PurePosixPath(path).parent.relative_to(folder["base"]).parts
    return safe("_".join([folder["label"], *rel, PurePosixPath(path).stem]))


@st.cache_data(ttl=3600, show_spinner="Making thumbnails on the server...")
def infos(paths: tuple):
    return tool("info", stdin=json.dumps(list(paths)), timeout=900)


@st.cache_data(max_entries=400, show_spinner=False)
def thumb(remote_path: str) -> bytes:
    return R.read_bytes(remote_path)


def fmt_dur(s):
    s = int(s or 0)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


# ------------------------------------------------------------------ video preview
PREVIEW_LENGTHS = {"30 s": 30, "1 min": 60, "3 min": 180, "5 min": 300}


@st.cache_data(max_entries=6, show_spinner=False)
def preview_clip(video: str, start: int, length: int, h264: bool) -> bytes:
    """Cut a clip ON THE SERVER and return its bytes (held in memory here, never written to this laptop).
    Default: repackage the original stream into a real MP4 (-c copy: ~0.1 s, original quality).
    h264=True: re-encode to 1280-wide H.264 for browsers that can't play HEVC. Clips are cached on the
    server in <output_root>/_previews/."""
    ff, fp = f"{HOME}/.local/bin/ffmpeg", f"{HOME}/.local/bin/ffprobe"
    key = hashlib.md5(f"{video}|{start}|{length}|{h264}".encode()).hexdigest()[:16]
    out = f"{ROOT}/_previews/{key}.mp4"
    if h264:
        # libx264, not h264_nvenc: this server's ffmpeg lists nvenc but can't open it ("Could not open encoder")
        codec = "-vf scale=1280:-2,format=yuv420p -c:v libx264 -preset veryfast -crf 28"
    else:
        rc, c, _ = R.run(f"{q(fp)} -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 {q(video)}")
        codec = "-c copy" + (" -tag:v hvc1" if c.strip().startswith("hevc") else "")
    cmd = (f"mkdir -p {q(ROOT + '/_previews')}; o={q(out)}; "
           f"if [ ! -s \"$o\" ]; then CUDA_VISIBLE_DEVICES={CFG['gpu']} {q(ff)} -nostdin -v error -ss {start} -t {length} "
           f"-i {q(video)} -map 0:v:0 {codec} -an -movflags +faststart -y \"$o.tmp.mp4\" && mv \"$o.tmp.mp4\" \"$o\"; fi; "
           f"[ -s \"$o\" ] && echo ok")
    rc, outp, err = R.run(cmd, timeout=600)
    if "ok" not in outp:
        raise RuntimeError(err[-500:] or "ffmpeg produced no clip")
    return R.read_bytes(out)


@st.dialog("Preview", width="large", icon=":material/play_circle:")
def preview_dialog(video: str, duration: float):
    st.caption(f"{PurePosixPath(video).name} · {fmt_dur(duration)} · cut on the server, played from memory")
    last_min = max(int(duration // 60) - 1, 0)
    with st.form("preview_form", border=False):
        start_min = st.slider("Start at minute", 0, last_min, min(1, last_min)) if last_min > 0 else 0
        row = st.container(horizontal=True, vertical_alignment="bottom")
        length = row.segmented_control("Clip length", list(PREVIEW_LENGTHS), default="1 min")
        h264 = row.toggle("Convert to H.264", help="Use this if the video stays black (browser can't play HEVC). "
                                                     "Re-encodes on the server: slower, smaller.")
        play = st.form_submit_button("Play", type="primary", icon=":material/play_arrow:")
    if play:
        with st.spinner("Cutting the clip on the server..."):
            try:
                data = preview_clip(video, start_min * 60, PREVIEW_LENGTHS[length or "1 min"], bool(h264))
            except Exception as e:
                st.error(f"Could not make the preview: {e}")
                return
        st.video(data, format="video/mp4", autoplay=True, muted=True,
                 alt=f"Preview of {PurePosixPath(video).name} from minute {start_min}")
        st.caption("Speed it up with the player's ⋮ menu → Playback speed.")
    if duration:
        st.caption("Frames from the whole video at step: " +
                   " · ".join(f"**{s} s** → {int(duration // s)}" for s in (2, 3, 4, 5, 8, 10)))


# ------------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("selected", set())
ss.setdefault("active_jobs", set())
if "jobs" not in ss:
    ss.jobs = server_jobs()


def sel_key(v):
    return "sel_" + hashlib.md5(v.encode()).hexdigest()[:12]


def on_select(v):
    (ss.selected.add if ss[sel_key(v)] else ss.selected.discard)(v)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("GPU server")
    st.caption(f"Connected via `{R.host}`  \nOutput: `{ROOT}`  \nGPU {CFG['gpu']}, {CFG['parallel']} videos in parallel  \n"
               f"SAM 3 after extraction: **{'on' if CFG.get('auto_annotate') else 'off'}** (config.yaml)")
    view = st.segmented_control("View", ["Extract", "Browse server"], default="Extract", key="view",
                                width="stretch")
    if st.button("Refresh lists", icon=":material/refresh:", width="stretch"):
        scan.clear()
        index.clear()
        st.rerun()

if view == "Browse server":
    browse_view.render(R, ROOT, TOOL, q, HOME)
    st.stop()

st.title("Frame extraction")

folders = scan()
idx = index()

# ------------------------------------------------------------------ 1. folders
rows = []
for d, f in folders.items():
    done = sum(v in idx for v in f["videos"])
    rows.append({"done": "✅" if done == len(f["videos"]) else "", "folder": d.replace(HOME, "~", 1),
                 "videos": len(f["videos"]), "extracted": done})
st.subheader("1. Video folders")
st.dataframe(rows, hide_index=True, alt="Video folders on the server with extraction status",
             column_config={"done": st.column_config.TextColumn("", width="small")})

folder_key = st.selectbox("Open folder", list(folders), format_func=lambda d: d.replace(HOME, "~", 1), key="folder")
folder = folders[folder_key]
videos = folder["videos"]

# ------------------------------------------------------------------ 2. videos
st.subheader("2. Videos")
n_pages = max(1, (len(videos) + PAGE - 1) // PAGE)
top = st.container(horizontal=True, vertical_alignment="bottom")
page = top.number_input("Page", 1, n_pages, 1, key=f"page_{folder_key}") if n_pages > 1 else 1
if top.button("Select whole folder", icon=":material/select_all:"):
    ss.selected |= set(videos)
if top.button("Clear selection", icon=":material/deselect:"):
    ss.selected = set()
top.caption(f"{len(videos)} videos, {len(ss.selected)} selected in total")

shown = videos[(page - 1) * PAGE: page * PAGE]
info = infos(tuple(shown))
cols = st.columns(5)
for k, v in enumerate(shown):
    i, ex = info.get(v, {}), idx.get(v)
    with cols[k % 5].container(border=True):
        if i.get("thumb"):
            st.image(thumb(i["thumb"]), alt=f"Frame at 1:00 of {PurePosixPath(v).name}")
        name = PurePosixPath(v).name
        st.markdown(f"**{name}**" + (" ✅" if ex else ""))
        if "error" in i:
            st.caption(f":red[{i['error'][:80]}]")
        else:
            res = f"{i['w']}×{i['h']}" if i.get("w") and i.get("h") else "resolution ?"
            st.caption(f"{fmt_dur(i.get('duration'))} · {res}")
        if ex:
            where = ex["name"]
            st.caption(f"→ {where} · {ex['step']:g} s · {ex['frames']} frames")
        ss[sel_key(v)] = v in ss.selected               # the set is the source of truth
        row = st.container(horizontal=True, vertical_alignment="center")
        row.checkbox("Select", key=sel_key(v), on_change=on_select, args=(v,))
        if row.button("Preview", key="pv_" + sel_key(v), icon=":material/play_circle:"):
            preview_dialog(v, float(i.get("duration") or 0))

# ------------------------------------------------------------------ 3. settings + start
st.subheader("3. Extract")
sel = sorted(ss.selected)
if not sel:
    st.info("Select one or more videos above.")
else:
    all_folders = {v: f for f in folders.values() for v in f["videos"]}
    c1, c2 = st.columns(2)
    step = c1.number_input("Step (seconds between frames)", 0.1, 600.0, float(CFG["step_s"]), 0.5)
    batch = c2.number_input("Batch size (frames per folder)", 1, 1000, int(CFG["batch_size"]))
    import pandas as pd

    table = [{"video": v.replace(HOME, "~", 1), "output name": default_name(v, all_folders[v]),
              "already extracted": "✅ " + idx[v]["name"]
              if v in idx else ""} for v in sel]
    ed_key = "names_" + hashlib.md5("|".join(sel).encode()).hexdigest()[:10]
    edited = st.data_editor(pd.DataFrame(table), hide_index=True, disabled=["video", "already extracted"],
                            key=ed_key, alt="Selected videos and their output folder names")
    edited = edited.to_dict("records")

    names = [str(r["output name"] or "") for r in edited]
    rc, out, _ = R.run(f"cd {q(ROOT)} && ls -1d -- " + " ".join(q(n) for n in names if n) + " 2>/dev/null")
    existing = set(out.split())
    problems, confirm = [], []
    for v, r in zip(sel, edited):
        n = r["output name"]
        if not NAME_OK.fullmatch(n or "") or n.startswith((".", "_")):
            problems.append(f"`{n}`: use letters, digits, `.` `_` `-` only (no leading `.` or `_`)")
        if names.count(n) > 1:
            problems.append(f"`{n}` is used for more than one video")
        if v in idx:
            confirm.append(f"**{PurePosixPath(v).name}** is already extracted. Re-extract into `{n}`?")
        elif n in existing:
            confirm.append(f"Output folder `{n}` already exists and will be **replaced**.")
    for p in dict.fromkeys(problems):
        st.error(p)
    ok_confirm = True
    if confirm:
        with st.container(border=True):
            for c in confirm:
                st.warning(c)
            ok_confirm = st.checkbox("Yes, re-extract / replace these", key="confirm_overwrite")

    if st.button("Start extraction", type="primary", icon=":material/play_arrow:",
                 disabled=bool(problems) or not ok_confirm):
        job_id = time.strftime("%Y%m%d_%H%M%S")
        jobs = [{"video": v, "name": r["output name"], "step": step, "batch": batch,
                 "force": v in idx or r["output name"] in existing} for v, r in zip(sel, edited)]
        jf = f"{ROOT}/_jobs/{job_id}.json"
        R.put_text(jf, json.dumps(jobs, indent=1), mode=0o644)
        # only the job itself goes to the background, with all 3 streams redirected, so this SSH
        # command returns at once and the job survives the laptop sleeping / the UI closing
        an = CFG.get("annotate") or {}
        chain = (f"AUTO_ANNOTATE=1 ANNOTATE_PYTHON={q(an['python'])} ANNOTATE_MODEL={q(an['model'])} "
                 f"ANNOTATE_SHARDS={an.get('shards', 6)} ANNOTATE_GPU={an.get('gpu', 1)} "
                 f"ANNOTATE_PROMPT_CHUNK={an.get('prompt_chunk', 7)} ANNOTATE_WAIT_FOR={q(an.get('wait_for') or '')} "
                 if CFG.get("auto_annotate") else "")
        rc, out, err = R.run(
            f"cd {q(ROOT)} || exit 1; {chain}EXTRACT_PROTECTED={q(PROTECTED)} EXTRACT_GPU={CFG['gpu']} EXTRACT_PARALLEL={CFG['parallel']} "
            f"setsid nohup {TOOL} job {q(ROOT)} {q(jf)} > {q(ROOT + '/_jobs/' + job_id + '.log')} 2>&1 < /dev/null &"
            f" echo started", timeout=60)
        if "started" in out:
            ss.jobs.insert(0, {"id": job_id, "names": [j["name"] for j in jobs]})
            ss.selected = set()
            st.toast(f"Started {len(jobs)} video(s) on the server", icon=":material/rocket_launch:")
        else:
            st.error(f"Could not start the job: {err[-500:]}")


# ------------------------------------------------------------------ 4. progress
@st.fragment(run_every="5s")
def progress():
    if not ss.jobs:
        return
    st.subheader("4. Progress (runs on the server; you can close this window)")
    for job in ss.jobs[:5]:
        status = tool("status", stdin=json.dumps(job["names"]))
        done = sum(s["state"] == "done" for s in status.values())
        with st.container(border=True):
            st.markdown(f"**Job {job['id']}**: {done}/{len(job['names'])} videos done")
            for n, s in status.items():
                state = s["state"]
                if state == "done":
                    st.markdown(f":green[:material/check_circle:] `{n}`: {s['frames']} frames in {s['batches']} batches")
                elif state == "running":
                    exp = max(s.get("expected") or 1, 1)
                    st.progress(min(s["done"] / exp, 1.0), text=f"`{n}`: {s['done']}/{exp} frames")
                elif state == "failed":
                    st.markdown(f":red[:material/error:] `{n}`: {'; '.join(s.get('problems') or [])}")
                elif state == "stopped":
                    st.markdown(f":orange[:material/pause_circle:] `{n}`: stopped. Start it again to resume.")
                else:
                    st.caption(f"`{n}`: {state}")
            if done < len(job["names"]):
                ss.active_jobs.add(job["id"])
            elif job["id"] in ss.active_jobs:        # watched it run and it just ended: refresh the ✅ once
                ss.active_jobs.discard(job["id"])
                index.clear()
                st.rerun(scope="app")


progress()
