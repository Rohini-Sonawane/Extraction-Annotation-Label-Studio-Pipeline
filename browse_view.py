"""
"Browse server" view of extract_ui.py: look inside <OUTPUT_ROOT> on the server, check every
extraction and see its frames. Read only. Images are read into memory, never saved here.
"""
from __future__ import annotations

import json

import streamlit as st

STATE_ICON = {"done": "✅", "failed": "❌", "running": "⏳", "stopped": "⏸️", "incomplete": "⚠️", "error": "❌"}


def mmss(s):
    if s is None:
        return ""
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Ctx:
    """Server handle passed to the cached functions (underscore args are not hashed)."""
    def __init__(self, R, ROOT, TOOL, q):
        self.R, self.ROOT, self.TOOL, self.q = R, ROOT, TOOL, q

    def run_json(self, args, timeout=600):
        rc, out, err = self.R.run(f"{self.TOOL} {args}", timeout=timeout)
        if rc != 0:
            raise RuntimeError(err[-800:] or out[-800:])
        return json.loads(out)


@st.cache_data(ttl=30, show_spinner="Reading the extractions folder on the server...")
def listing(_c: Ctx, root: str):
    return _c.run_json(f"list {_c.q(root)}")


@st.cache_data(ttl=120, show_spinner="Checking the extraction on the server...")
def tree(_c: Ctx, root: str, name: str, deep: bool):
    return _c.run_json(f"tree {_c.q(root)} {_c.q(name)}" + (" deep" if deep else ""), timeout=900)


@st.cache_data(ttl=600, show_spinner="Making frame thumbnails on the server...")
def frames(_c: Ctx, root: str, name: str, batch: str):
    return _c.run_json(f"frames {_c.q(root)} {_c.q(name)} {_c.q(batch)}", timeout=600)


@st.cache_data(max_entries=600, show_spinner=False)
def read(_c: Ctx, path: str):
    return _c.R.read_bytes(path)


def render(R, ROOT, TOOL, q, HOME):
    c = Ctx(R, ROOT, TOOL, q)

    @st.dialog("Frame", width="large")
    def show_frame(f):
        st.image(read(c, f["path"]), alt=f["file"])
        st.caption(f"`{f['path'].replace(HOME, '~', 1)}` · {f['kb']} KB")

    st.title("Browse server")
    top = st.container(horizontal=True, vertical_alignment="bottom")
    top.caption(f"Everything under `{ROOT.replace(HOME, '~', 1)}` on the server")
    if top.button("Reload", icon=":material/refresh:"):
        listing.clear()
        tree.clear()
        frames.clear()

    items = listing(c, ROOT)
    if not items:
        st.info("No extractions yet. Start one in the Extract view.")
        return

    # ---------------------------------------------------------------- all extractions
    flt = st.text_input("Filter by name", placeholder="e.g. siteA, siteB_f00012", key="browse_filter")
    shown = [e for e in items if flt.lower() in e["name"].lower()]
    n_done = sum(e["state"] == "done" for e in shown)
    st.markdown(f"**{len(shown)} extraction folders** · {n_done} verified · "
                f"{sum(e['images'] for e in shown):,} frames · {sum(e['labels'] for e in shown):,} label files")
    rows = [{"": STATE_ICON.get(e["state"], "?"), "folder": e["name"], "state": e["state"],
             "frames": e["images"], "batches": e["batches"], "labels": e["labels"],
             "step s": e.get("step"), "finished": e.get("finished", "")} for e in shown]
    st.dataframe(rows, hide_index=True, alt="Extraction folders on the server with their status")
    if not shown:
        return
    pick = st.selectbox("Open folder", [x["name"] for x in shown], key="browse_pick",
                        format_func=lambda n: f"{STATE_ICON.get(next(x['state'] for x in shown if x['name'] == n), '?')} {n}")
    e = next(x for x in shown if x["name"] == pick)
    name = e["name"]

    # ---------------------------------------------------------------- one extraction
    st.header(name)
    if e.get("source"):
        st.caption(f"Source video: `{e['source'].replace(HOME, '~', 1)}`")
    deep = st.toggle("Also compare every file for duplicates (md5, slower)", key=f"deep_{name}")
    t = tree(c, ROOT, name, deep)

    lv = [c.get("level", "pass" if c["ok"] else "fail") for c in t["checks"]]
    n_fail, n_warn = lv.count("fail"), lv.count("warn")
    if n_fail:
        st.error(f"{n_fail} check(s) failed: this extraction is not usable as is", icon=":material/error:")
    elif n_warn:
        st.warning(f"Extraction OK. {n_warn} warning(s) about the source video, see details", icon=":material/warning:")
    else:
        st.success(f"All {len(t['checks'])} checks passed", icon=":material/verified:")
    icon = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
    st.dataframe([{"": icon[l], "check": c["check"], "details": c["detail"]} for c, l in zip(t["checks"], lv)],
                 hide_index=True, alt="Automatic checks of this extraction")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Structure")
        st.dataframe([{"folder": f"{b['batch']}/images", "frames": b["images"], "labels": b["labels"],
                       "from": mmss(b["from_s"]), "to": mmss(b["to_s"]), "MB": b["mb"],
                       "other": ", ".join(b["other"])} for b in t["batches"]],
                     hide_index=True, alt="Batch folders of this extraction")
    with c2:
        st.subheader("Files")
        st.code("\n".join([f"{t['path'].replace(HOME, '~', 1)}/"]
                          + [f"├── {b['batch']}/images/   ({b['images']} jpg)"
                             + (f"\n│   {b['batch']}/labels/   ({b['labels']} txt)" if b["labels"] else "")
                             for b in t["batches"]]
                          + [f"├── {f['file']}   ({f['kb']} KB)" for f in t["files"]]), language=None)
        if t["meta"]:
            st.json(t["meta"], expanded=False)

    # ---------------------------------------------------------------- frames of one batch
    st.subheader("Frames")
    if not t["batches"]:
        st.info("No batch folders.")
        return
    bnames = [b["batch"] for b in t["batches"]]
    batch = st.selectbox("Batch", bnames, key=f"batch_{name}",
                         format_func=lambda b: f"{b}  ({next(x['images'] for x in t['batches'] if x['batch'] == b)} frames)")
    fr = frames(c, ROOT, name, batch)
    cols = st.columns(6)
    for k, f in enumerate(fr):
        with cols[k % 6]:
            try:
                st.image(read(c, f["thumb"]), alt=f["file"])
            except Exception:
                st.caption(":red[thumbnail missing]")
            stamp = f["file"].rsplit("_t", 1)[-1].removesuffix(".jpg")
            if st.button(stamp, key=f"open_{name}_{batch}_{k}", icon=":material/open_in_full:", width="stretch"):
                show_frame(f)
