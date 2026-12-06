#!/usr/bin/env bash
# Start the robot-pick stack in dependency order:
#
#   1. station-viewer build  the Station embeds station-viewer/dist when it compiles (only rebuilt when
#                            the viewer's sources or the .proto files are newer than the last build)
#   2. Station               :8889, from bin/station (its station.yaml and station_data)
#   3. arm API (elrobot-ik)  :8020, needs the Station; waits until it is connected and sees an arm
#   4. station-viewer dev    :5173, needs the Station (it proxies /api to :8889)
#   5. robot-pick serve      :8030, needs the arm API (it picks the robot whose arm is connected).
#                            Runs in this terminal, in the foreground: 'go' prompts are answered here
#                            and Ctrl+C sends HOLD while the arm moves (Ctrl+C when idle quits).
#
# 2-4 run in the background with logs in robot-pick/logs/. Anything already listening on its port is
# used as it is and left running. When robot-pick quits, everything this script started is stopped.
#
# Usage: start-all.sh [--sim] [more robot-pick serve options]
#   default robot-pick options: --backend yolo_world --real
#   --sim      simulated motion (no --real)
#   --auto     (passed on) the real arm moves without asking for 'go'; stop it with STOP / POST /stop
#   e.g.  start-all.sh --auto        start-all.sh --robot elrobot-7v4

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
STATION_DIR="$REPO/software/station/bin/station"
VIEWER_DIR="$REPO/software/station/clients/station-viewer"
IK_DIR="$REPO/software/station/examples/elrobot-ik-api"
PICK_DIR="$HERE"
LOGS="$HERE/logs"

STATION_PORT=8889
IK_PORT=8020
VIEWER_PORT=5173
PICK_PORT=8030

STATION_BUILD_TIMEOUT_S=2700  # a first release build of the Station takes a long time
IK_TIMEOUT_S=120
ARM_TIMEOUT_S=30
VIEWER_TIMEOUT_S=120

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

REAL=1
EXTRA=()
for a in "$@"; do
  case "$a" in
    --sim) REAL=0 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA+=("$a") ;;
  esac
done
PICK_ARGS=(--backend yolo_world)
[ "$REAL" = 1 ] && PICK_ARGS+=(--real)
PICK_ARGS+=("${EXTRA[@]}")

# -- helpers -------------------------------------------------------------------------------------

say()  { printf '\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '  \033[33m!!\033[0m  %s\n' "$*"; }
fail() { printf '  \033[31mXX\033[0m  %s\n' "$*"; }

listening() { lsof -nP -iTCP:"$1" -sTCP:LISTEN -t >/dev/null 2>&1; }
who_listens() { lsof -nP -iTCP:"$1" -sTCP:LISTEN 2>/dev/null | awk 'NR==2 {print $1 " (pid " $2 ")"}'; }

STARTED_PIDS=()
STARTED_NAMES=()
LAST_PID=

# start_bg NAME DIR LOG CMD...: CMD in DIR, in the background, in its own process group (set -m for
# just this fork): Ctrl+C in this terminal never reaches it, and stopping the group also stops what
# it started (cargo -> station, uv -> python, npm -> vite).
start_bg() {
  local name=$1 dir=$2 log=$3
  shift 3
  [ -f "$log" ] && mv -f "$log" "${log%.log}.prev.log"
  set -m
  ( cd "$dir" && exec "$@" ) >"$log" 2>&1 </dev/null &
  LAST_PID=$!
  set +m
  STARTED_PIDS+=("$LAST_PID")
  STARTED_NAMES+=("$name")
}

# wait_for NAME PID LOG TIMEOUT_S CHECK...: until CHECK succeeds; fails if PID dies or time runs out.
wait_for() {
  local name=$1 pid=$2 log=$3 timeout=$4
  shift 4
  local start=$SECONDS last=$SECONDS
  until "$@"; do
    if [ -n "$pid" ] && ! kill -0 -- "-$pid" 2>/dev/null; then
      fail "$name stopped while starting. Last lines of $log:"
      tail -n 25 "$log" | sed 's/^/      /'
      return 1
    fi
    if [ $((SECONDS - start)) -ge "$timeout" ]; then
      fail "$name not ready after ${timeout} s. Last lines of $log:"
      tail -n 25 "$log" | sed 's/^/      /'
      return 1
    fi
    if [ $((SECONDS - last)) -ge 15 ]; then
      last=$SECONDS
      echo "      still waiting for $name ($((SECONDS - start)) s): $(tail -n 1 "$log" 2>/dev/null | cut -c1-110)"
    fi
    sleep 1
  done
}

station_up()     { curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$STATION_PORT/"; }
ik_connected()   { curl -fs --max-time 2 "http://127.0.0.1:$IK_PORT/api/v1/health" | grep -q '"station_connected":true'; }
ik_sees_an_arm() { curl -fs --max-time 2 "http://127.0.0.1:$IK_PORT/api/v1/arms" | grep -q '"id"'; }
viewer_up()      { curl -s -o /dev/null --max-time 2 "http://localhost:$VIEWER_PORT/"; }

viewer_stale() {
  [ -f "$VIEWER_DIR/dist/index.html" ] || return 0
  [ -n "$(find "$VIEWER_DIR/src" "$VIEWER_DIR/public" "$VIEWER_DIR/index.html" "$VIEWER_DIR/package.json" \
            "$VIEWER_DIR/vite.config.ts" "$REPO/protobufs" -type f -newer "$VIEWER_DIR/dist/index.html" \
            -print 2>/dev/null | head -n 1)" ]
}

cleanup() {
  trap - EXIT INT TERM
  local i=$((${#STARTED_PIDS[@]} - 1)) pid name n
  [ "$i" -ge 0 ] && { echo; say "Stopping what this script started"; }
  while [ "$i" -ge 0 ]; do
    pid=${STARTED_PIDS[$i]}
    name=${STARTED_NAMES[$i]}
    if kill -0 -- "-$pid" 2>/dev/null; then
      kill -INT -- "-$pid" 2>/dev/null  # what Ctrl+C would send
      n=0
      while kill -0 -- "-$pid" 2>/dev/null && [ "$n" -lt 20 ]; do sleep 0.5; n=$((n + 1)); done
      if kill -0 -- "-$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null
        sleep 2
        kill -KILL -- "-$pid" 2>/dev/null
      fi
      ok "$name stopped"
    fi
    i=$((i - 1))
  done
}

# -- preflight -----------------------------------------------------------------------------------

for c in cargo uv npm curl lsof; do
  command -v "$c" >/dev/null 2>&1 || { fail "'$c' is not on PATH"; exit 1; }
done
if listening "$PICK_PORT"; then
  fail "robot-pick is already running on :$PICK_PORT ($(who_listens "$PICK_PORT")). Quit it first (Ctrl+C in its terminal)."
  exit 1
fi
[ -t 0 ] || warn "no terminal on stdin: robot-pick needs one for its 'go' prompts and quits at once without it"

mkdir -p "$LOGS"
trap cleanup EXIT
trap 'exit 130' INT TERM
trap 'exit 129' HUP  # terminal closed: still stop everything

# -- 1. station-viewer build ---------------------------------------------------------------------

say "1/5 station-viewer build"
VIEWER_REBUILT=0
if viewer_stale; then
  if [ ! -d "$VIEWER_DIR/node_modules" ]; then
    echo "      installing packages (npm ci)"
    (cd "$VIEWER_DIR" && npm ci) >"$LOGS/viewer-build.log" 2>&1 || { fail "npm ci failed: see $LOGS/viewer-build.log"; exit 1; }
  fi
  echo "      building (npm run build), log: $LOGS/viewer-build.log"
  if (cd "$VIEWER_DIR" && npm run build) >>"$LOGS/viewer-build.log" 2>&1; then
    VIEWER_REBUILT=1
    ok "built"
  else
    fail "npm run build failed. Last lines of $LOGS/viewer-build.log:"
    tail -n 25 "$LOGS/viewer-build.log" | sed 's/^/      /'
    exit 1
  fi
else
  ok "up to date"
fi

# -- 2. Station ----------------------------------------------------------------------------------

say "2/5 Station (:$STATION_PORT)"
if listening "$STATION_PORT"; then
  ok "already running: $(who_listens "$STATION_PORT"), using it"
  [ "$VIEWER_REBUILT" = 1 ] && warn "the viewer was just rebuilt: restart the Station to embed the new page"
else
  echo "      cargo run --release -- --web (compiles first if needed), log: $LOGS/station.log"
  start_bg "Station" "$STATION_DIR" "$LOGS/station.log" cargo run --release -- --web
  wait_for "the Station" "$LAST_PID" "$LOGS/station.log" "$STATION_BUILD_TIMEOUT_S" station_up || exit 1
  ok "up"
fi

# -- 3. arm API ----------------------------------------------------------------------------------

say "3/5 arm API, elrobot-ik (:$IK_PORT)"
if listening "$IK_PORT"; then
  ok "already running: $(who_listens "$IK_PORT"), using it"
  wait_for "the arm API's Station connection" "" /dev/null "$IK_TIMEOUT_S" ik_connected || exit 1
else
  echo "      log: $LOGS/arm-api.log"
  start_bg "arm API" "$IK_DIR" "$LOGS/arm-api.log" \
    env STATION_URL="ws://localhost:$STATION_PORT/api" IK_PORT="$IK_PORT" uv run elrobot-ik
  wait_for "the arm API" "$LAST_PID" "$LOGS/arm-api.log" "$IK_TIMEOUT_S" ik_connected || exit 1
fi
ok "connected to the Station"
start=$SECONDS
until ik_sees_an_arm || [ $((SECONDS - start)) -ge "$ARM_TIMEOUT_S" ]; do sleep 1; done
if ik_sees_an_arm; then
  ok "sees an arm"
else
  warn "no arm on the Station after ${ARM_TIMEOUT_S} s (USB plugged in and powered?): robot-pick will use its first robot profile"
fi

# -- 4. station-viewer dev server ----------------------------------------------------------------

say "4/5 station-viewer dev server (:$VIEWER_PORT)"
if listening "$VIEWER_PORT"; then
  ok "already running: $(who_listens "$VIEWER_PORT"), using it"
else
  echo "      npm run dev, log: $LOGS/viewer-dev.log"
  start_bg "viewer dev server" "$VIEWER_DIR" "$LOGS/viewer-dev.log" npm run dev
  wait_for "the viewer dev server" "$LAST_PID" "$LOGS/viewer-dev.log" "$VIEWER_TIMEOUT_S" viewer_up || exit 1
  ok "up"
fi

# -- 5. robot-pick -------------------------------------------------------------------------------

say "5/5 robot-pick serve ${PICK_ARGS[*]} (:$PICK_PORT)"
cat <<EOF
      Station page        http://localhost:$STATION_PORT
      viewer (dev, live)  http://localhost:$VIEWER_PORT
      arm API docs        http://127.0.0.1:$IK_PORT/docs
      robot-pick API      http://127.0.0.1:$PICK_PORT
      logs                $LOGS
      Ctrl+C while the arm moves sends HOLD; Ctrl+C when idle quits robot-pick and stops the rest.

EOF
cd "$PICK_DIR" || exit 1
trap ':' INT  # Ctrl+C is robot-pick's (HOLD, cancel, quit); this script only waits for it to end
uv run robot-pick serve "${PICK_ARGS[@]}"
status=$?
echo
say "robot-pick exited ($status)"
exit "$status"
