#!/usr/bin/env bash
# Label Studio on the GPU server, installed in the user's home (no root, no system changes).
#
#   bash label_studio.sh install   # one time: Python 3.12 (uv) + label-studio into ~/label-studio/env
#   bash label_studio.sh start     # start detached on 127.0.0.1:$LS_PORT (survives logout)
#   bash label_studio.sh stop
#   bash label_studio.sh status
#
# Reach it from a laptop through SSH:   ssh -N -L 8081:127.0.0.1:8093 <ssh alias>   ->  http://localhost:8081
set -u
LS_HOME="$HOME/label-studio"
LS_PORT="${LS_PORT:-8093}"
DOC_ROOT="${LS_DOC_ROOT:-$HOME/extractions}"          # images served from here (local files)
PIDF="$LS_HOME/label-studio.pid"
LOG="$LS_HOME/label-studio.log"
mkdir -p "$LS_HOME"

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "${1:-status}" in
install)
    set -e
    cd "$LS_HOME"
    [ -x tools/bin/uv ] || { python3 -m venv tools && tools/bin/pip install -q uv; }
    export UV_PYTHON_INSTALL_DIR="$LS_HOME/python" UV_CACHE_DIR="$LS_HOME/.uv-cache"
    tools/bin/uv python install 3.12
    [ -x env/bin/python ] || tools/bin/uv venv --python 3.12 env
    VIRTUAL_ENV="$LS_HOME/env" tools/bin/uv pip install --python env/bin/python label-studio "sentry-sdk<3"
    rm -rf "$UV_CACHE_DIR"
    env/bin/python -c "import label_studio; print('label-studio', label_studio.__version__)"
    echo "INSTALL OK"
    ;;
start)
    if running; then echo "already running (pid $(cat "$PIDF")) on 127.0.0.1:$LS_PORT"; exit 0; fi
    mkdir -p "$DOC_ROOT" "$LS_HOME/data"
    cd "$LS_HOME"
    LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
    LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$DOC_ROOT" \
    LABEL_STUDIO_BASE_DATA_DIR="$LS_HOME/data" \
    SENTRY_DSN= FRONTEND_SENTRY_DSN= \
    setsid nohup env/bin/label-studio start --no-browser --host 127.0.0.1 --internal-host 127.0.0.1 \
        --port "$LS_PORT" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    for i in $(seq 1 90); do
        if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$LS_PORT/health"; then
            echo "STARTED pid $(cat "$PIDF") on 127.0.0.1:$LS_PORT, data in $LS_HOME/data, images from $DOC_ROOT"; exit 0
        fi
        running || { echo "FAILED to start, last log lines:"; tail -20 "$LOG"; exit 1; }
        sleep 2
    done
    echo "still starting (see $LOG)"
    ;;
stop)
    if running; then kill "$(cat "$PIDF")" && rm -f "$PIDF" && echo "stopped"; else echo "not running"; fi
    ;;
status)
    if running; then echo "running pid $(cat "$PIDF") on 127.0.0.1:$LS_PORT"; else echo "not running"; fi
    ;;
backup)
    # copy of the annotation database (all intern work); keep a copy OFF the server too
    mkdir -p "$LS_HOME/backups"
    f="$LS_HOME/backups/label_studio_$(date +%Y%m%d_%H%M%S).sqlite3"
    python3 - "$LS_HOME/data/label_studio.sqlite3" "$f" <<'PY'
import sqlite3, sys
src, dst = sqlite3.connect(sys.argv[1]), sqlite3.connect(sys.argv[2])
src.backup(dst)          # consistent copy even while Label Studio is running
print("backup:", sys.argv[2])
PY
    ;;
django)
    # run a maintenance script inside Label Studio's Django, e.g.: bash label_studio.sh django ls_classes.py
    [ -n "${2:-}" ] || { echo "usage: $0 django <script.py>"; exit 2; }
    cd "$LS_HOME"
    LABEL_STUDIO_BASE_DATA_DIR="$LS_HOME/data" DJANGO_SETTINGS_MODULE=core.settings.label_studio \
    env/bin/python -c "import os,sys,django; sys.path.insert(0, os.path.dirname(__import__('label_studio').__file__)); django.setup(); exec(open(sys.argv[1]).read())" "$2"
    ;;
*) echo "usage: $0 install|start|stop|status|backup|django <script.py>"; exit 2 ;;
esac
