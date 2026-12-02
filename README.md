# Extraction → SAM 3 Auto-Annotation → Label Studio Pipeline

Traffic videos on a GPU server become reviewed YOLO training data:

```
videos (server) ──► frame extraction (ffmpeg, GPU) ──► SAM 3 auto-annotation (GPU) ──► Label Studio review ──► export images + labels
```

All data and heavy work stay **on the GPU server**. The laptop only runs a small web UI that controls the
server over SSH. Annotators open Label Studio in their browser through an SSH tunnel.

> **Security:** this repository contains **no server address, account name, password, key or site-specific
> path**. The server is reached only through SSH aliases in each user's private `~/.ssh/config`
> (template: [ssh_config.example](ssh_config.example)). Site-specific settings live in a local `config.yaml`
> that is not committed (template: [config.example.yaml](config.example.yaml)). Label Studio service-account
> passwords are generated on the server and kept there (`~/label-studio/.accounts.json`, chmod 600).
> **Never commit credentials or `config.yaml`.**

---

## 1. How it works

| Step | Where | Tool | Output (on the server) |
|---|---|---|---|
| 1. Videos | `~/data/...` | camera recordings (`.mp4` / `.ts`) | n/a |
| 2. Extraction | GPU | ffmpeg, frames chosen by real timestamp (PTS), one every *N* s | `~/extractions/<name>/batch_NNN/images/<name>_t000125s.jpg` (50 per batch) + `_extract.json` (verified) |
| 3. Auto-annotation | GPU | SAM 3 + truck-axle logic (`annotate_sam3.py`), several processes in parallel | `batch_NNN/labels/*.txt` (YOLO `class cx cy w h`) + `_annotate.json` (verified) |
| 4. Review | CPU | Label Studio, one project per batch (`SiteA 1`, `SiteA 2`, ...), SAM 3 boxes pre-filled | annotations in `~/label-studio/data/label_studio.sqlite3` |
| 5. Export | browser | Label Studio → Export → *YOLO with Images* | images + corrected labels |

The file name holds the time in the video: `_t000125s` = 2 min 05 s.

### Classes (Label Studio / training, ids 0-13)
`2 Axle, 2 wheelers, 3 Axle, 4 Axle, Car, LCV, Multi Axle, auto-rickshaw, bicycle, jcb, Bus, tractor, Unclassified_axle_truck, Van`.
SAM 3 writes ids 0-9 (`bike, car, bus, lcv, van, truck_axle_unclassified, truck_2_axle ... truck_multi_axle`), which are mapped
to these names when projects are created (`server/ls_admin.py`, `server/ls_classes.py`).
Axle rule: one visible wheel per axle in a clean side view. Otherwise `Unclassified_axle_truck`.
**Note:** Label Studio's YOLO export numbers classes alphabetically. Use the exported `classes.txt`, or map back to the order above before training.

---

## 2. Repository layout

| Path | Runs on | Purpose |
|---|---|---|
| `extract_ui.py` | laptop | Web UI: browse video folders, start extraction jobs, live progress |
| `browse_view.py` | laptop | UI view "Browse server": every extraction, automatic checks (✅/⚠️/❌), frame viewer |
| `remote.py` | laptop | One persistent SSH connection (paramiko), backoff on refused logins, port forwarding |
| `config.example.yaml` | laptop | Template for your local `config.yaml`: SSH aliases, output folder, step, batch size, GPU, video roots, SAM 3 settings (paths are **on the server**) |
| `server/extract_tool.py` | server | Extraction, verification, thumbnails, checks, `pipeline`, `annotate`, `adopt` (uploaded automatically by the UI) |
| `server/annotate_runner.py` | server | One SAM 3 shard over many folders (model loaded once) |
| `annotate_sam3.py` | server / GPU PC | SAM 3 annotation logic: prompts, filters, axle counting, crash guard, resumable |
| `server/label_studio.sh` | server | Install / start / stop / status / backup Label Studio, run maintenance scripts |
| `server/ls_admin.py` | server | Create review projects per batch (`projects`), pilot test, annotator-view verification |
| `server/ls_classes.py` | server | Switch all projects to the 14 classes (renames SAM 3 boxes, keeps annotators' work) |
| `server/ls_order.py` | server | Stack boxes small-on-top so every box is clickable in crowded frames |
| `to_label_studio.py` | any | Convert one images/labels folder into a Label Studio `tasks.json` |
| `test_axle_logic.py` | any | Unit tests for the axle rules (no GPU): must print `39/39 passed` |
| `bench_sam3.py` | GPU | SAM 3 speed/memory benchmark (`--prompt-chunk` tuning) |
| `video_sam3.py`, `video_track_sam3.py`, `run_all_videos.py`, `progress.py` | GPU | Older video-tracking pipeline (kept for reference) |

---

## 3. Rebuild from scratch (new laptop / lost project)

### 3.1 Laptop
```powershell
git clone https://github.com/Rohini-Sonawane/Extraction-Annotation-Label-Studio-Pipeline
cd Extraction-Annotation-Label-Studio-Pipeline
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install streamlit paramiko pyyaml pandas
```
1. Copy the blocks from `ssh_config.example` into your `~/.ssh/config` and fill in the real server
   values, which you get from the team lead, **not from this repo**.
2. Create an SSH key, have it added to the server account, then run `ssh gpu echo ok` once and accept the host key.
3. Copy `config.example.yaml` to `config.yaml` and set your SSH aliases, video folders and SAM 3 paths.
4. Start the UI: `.venv\Scripts\python.exe -m streamlit run extract_ui.py`. It uploads the server
   scripts to `~/extractions/_tool/` by itself.

### 3.2 Server (one time)
- **Label Studio:** copy `server/label_studio.sh` and `server/ls_*.py` to `~/label-studio/`, then run
  `bash ~/label-studio/label_studio.sh install` (Python 3.12 + Label Studio in the home folder, no root) and
  `bash ~/label-studio/label_studio.sh start`.
- **SAM 3 environment:** a Python env with the SAM 3 part of `requirements.txt` and the model `sam3.pt`
  (3.4 GB, gated on Hugging Face `facebook/sam3`; never in git). Put both paths in `config.yaml → annotate`.
- **ffmpeg:** a static build with CUDA support at `~/.local/bin/ffmpeg` and `~/.local/bin/ffprobe`.

---

## 4. Daily use

### Extraction (UI)
`View → Extract`: pick a folder, tick videos, set step (s), batch size (50) and output names, then **Start**.
The job runs on the server (`setsid nohup`) and survives the laptop sleeping. `View → Browse server` shows
the checks and frames of every extraction.

### Whole folders + SAM 3 automatically (CLI, on the server)
```bash
cd ~/extractions && setsid nohup python3 _tool/extract_tool.py pipeline ~/extractions \
  --base ~/data/<dataset_root> --label <prefix> --folders "<folder 1>" "<folder 2>" \
  --step 5 --batch 50 --python <sam3_env>/bin/python --model <path>/sam3.pt --shards 6 --prompt-chunk 7 \
  > _jobs/pipeline.log 2>&1 < /dev/null &
```
Add `--dry-run` first: it checks counts, names, clashes and disk without starting anything. Each folder is
extracted (6 videos at a time), verified, then SAM 3 starts on it in the background while the next folder
extracts. SAM 3 runs one folder group at a time (GPU lock) and waits for any other SAM 3 job.
**Resumable:** run the same command again after any stop, and finished videos and labelled frames are skipped.

### Bring in frames extracted elsewhere
```bash
python3 ~/extractions/_tool/extract_tool.py adopt ~/extractions --frames-root <dir with one folder per video> \
  --videos-root <video dir> --prefix siteA --step 3 [--labels-root <dir with <video>/labels/*.txt>]
```
Uses hard links (no extra space); the source folder is only read.

### Label Studio projects (on the server)
```bash
cd ~/label-studio
env/bin/python ls_admin.py projects <folder_prefix> <Title> [limit]   # e.g. projects siteA_ SiteA
env/bin/python ls_admin.py verify <Title> <number>                    # check as the test annotator
bash label_studio.sh backup                                           # copy of all annotation work
bash label_studio.sh django ls_order.py                               # maintenance scripts
```
Projects are named `<Title> 1 ... <Title> N` (50 frames each; re-runnable, existing titles are skipped).
Descriptions record the source folder, batch and time range.

### Annotators: open Label Studio
```bash
ssh -N -L 8081:127.0.0.1:8093 gpu        # keep this window open
```
Then open **http://localhost:8081**, sign up with your own email, and work in the project numbers you were given.
Click a box to select it, Backspace deletes it, drag to move or resize, a class key changes the class, and Submit (Ctrl+Enter) saves.

---

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `banner exchange` / `Connection closed` on SSH | OpenSSH per-source login penalties. Wait 10-15 min and connect **once**. The UI retries by itself (60-90 s backoff). |
| Jobs or Label Studio suddenly gone | Stopped from outside (e.g. server admin). Re-run the same command: everything resumes. `label_studio.sh start` restarts the tool; data is safe. |
| Submit fails in Label Studio | Server or tool down: **don't reload**. Press Submit again once it's back. |
| A box can't be clicked | Run `label_studio.sh django ls_order.py` (small boxes on top). New projects are created that way already. |
| `CUDA error` in SAM 3 | Run stops with `STOPPED (GPU error)`. Run the same command again. |
| UI shows old code | Restart the Streamlit UI (server scripts are re-uploaded on start). |
