#!/usr/bin/env bash
# setup-robot.sh: check the install, start the station, calibrate the ElRobot follower arm by hand, verify it.
#
#   ./setup-robot.sh             everything below, in order, asking before each step that touches the arm
#   ./setup-robot.sh check       install checks only: tools, builds, Python envs, models, calibration files,
#                                the arm's USB, other programs that could talk to the arm
#   ./setup-robot.sh start       check, then start the station and the arm API (no calibration)
#   ./setup-robot.sh calibrate   start (if needed), then the hand calibration
#   ./setup-robot.sh verify      restart + power-cycle check of the calibration, arm API, doctor, cameras
#   ./setup-robot.sh autocal     Auto Calibrate (the arm MOVES under power): restarts the station with
#                                ST3215_IGNORE_VOLTAGE_ERROR=1, pre-flight, waits for you to type go, supervises the run,
#                                restores the servos' 14.0 V max-voltage limit, restarts without the flag, checks.
#                                --preflight stops after the pre-flight
#   ./setup-robot.sh autocal-stop  send Stop to a running Auto Calibrate (the arm goes limp)
#   ./setup-robot.sh status      servo table (voltage, temperature, status, offsets, calibration)
#   ./setup-robot.sh stop        stop the station and arm API that this script started
#
# Only `autocal` makes the arm move (the station's own Auto Calibrate routine, after you type go; `--go` skips the
# prompt and is only for an operator who has already said go). The hand calibration (`calibrate`) keeps the arm limp:
# YOU move it; the script switches torque OFF (after asking) and sends Freeze. Reset Calibration is never sent.
# Auto Calibrate factory-resets each servo, which restores a 12.0 V max-voltage limit that a 12.3-12.5 V supply
# trips, so `autocal` runs it on a station started with ST3215_IGNORE_VOLTAGE_ERROR=1 and then restores 14.0 V.
#
# Works from any clone: every path is relative to this file. Logs: $ROBOT_LOG_DIR (default ~/.norma-core/logs).

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATION_DIR="$REPO/software/station/bin/station"
STATION_BIN="$REPO/target/release/station"
VIEWER_DIR="$REPO/software/station/clients/station-viewer"
IK_DIR="$REPO/software/station/examples/elrobot-ik-api"
PICK_DIR="$REPO/software/station/examples/robot-pick"
HELPER="$REPO/scripts/robot_setup_helper.py"
LOG_DIR="${ROBOT_LOG_DIR:-$HOME/.norma-core/logs}"
WEB="127.0.0.1:8889"   # localhost only: nobody on the venue network can drive the arm
TCP="127.0.0.1:8888"
IK_PORT=8020
export PATH="$HOME/.cargo/bin:$PATH"
export STATION_URL="ws://$WEB/api"

if [ -t 1 ]; then B=$'\033[1m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; N=$'\033[0m'; else B=; G=; Y=; R=; N=; fi
step() { printf '\n%s== %s ==%s\n' "$B" "$*" "$N"; }
ok()   { printf '  %sOK%s    %s\n' "$G" "$N" "$*"; }
warn() { printf '  %sWARN%s  %s\n' "$Y" "$N" "$*"; }
bad()  { printf '  %sFAIL%s  %s\n' "$R" "$N" "$*"; }
die()  { bad "$*"; exit 1; }
# ask "question" -> 0 for yes. Without a terminal it answers no (safe default).
ask() { local a; [ -t 0 ] || { echo "  $1 [y/N] (no terminal: no)"; return 1; }; read -r -p "  $1 [y/N] " a; [ "$a" = y ] || [ "$a" = Y ] || [ "$a" = yes ]; }
# typed confirmation for anything that changes the arm
confirm_word() { local a; [ -t 0 ] || return 1; read -r -p "  Type '$1' to continue (anything else stops): " a; [ "$a" = "$1" ]; }
helper() { uv run --quiet --project "$IK_DIR" python "$HELPER" "$@"; }
# launch LOG DIR CMD...: run CMD in DIR in its own session (Ctrl-C here does not stop it), output to LOG.
# The subshell execs into the program, so no shell lingers holding this script's output open.
launch() {
  local log="$1" dir="$2"; shift 2
  ( cd "$dir" && exec perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV or die "exec: $!"' -- "$@" ) </dev/null >"$log" 2>&1 &
}
pid_cwd() { lsof -a -p "$1" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p'; }
web_up() { curl -s -o /dev/null --max-time 1 "http://$WEB/"; }
ik_up() { curl -s -o /dev/null --max-time 1 "http://127.0.0.1:$IK_PORT/api/v1/health"; }
station_pids() { pgrep -x "station|station-patched" 2>/dev/null || true; }   # by process name, not command line
ik_pids() { pgrep -f "bin/elrobot-ik$|uv run elrobot-ik$" 2>/dev/null || true; }

# -- checks --------------------------------------------------------------------------------------------------

check_tools() {
  step "1. Tools"
  local t
  for t in git curl lsof perl npm uv cargo; do
    command -v "$t" >/dev/null 2>&1 && ok "$t" || die "$t not found (see the wiki: Git, Rust from rustup.rs, Node.js 20+, uv)"
  done
  local node_major; node_major="$(node -v 2>/dev/null | sed 's/^v\([0-9]*\).*/\1/')"
  [ -n "$node_major" ] && [ "$node_major" -ge 20 ] && ok "node $(node -v)" || die "Node.js 20 or newer needed (have: $(node -v 2>/dev/null || echo none))"
  ok "repo $REPO ($(git -C "$REPO" branch --show-current) @ $(git -C "$REPO" rev-parse --short HEAD))"
}

check_builds() {
  step "2. Builds (viewer, then the station that embeds it)"
  local idx="$VIEWER_DIR/dist/index.html"
  if [ ! -d "$VIEWER_DIR/node_modules" ] || [ "$VIEWER_DIR/package-lock.json" -nt "$VIEWER_DIR/node_modules/.package-lock.json" ]; then
    echo "  installing viewer packages (npm ci)..."
    (cd "$VIEWER_DIR" && npm ci --no-audit --no-fund >/dev/null 2>&1) || die "npm ci failed in $VIEWER_DIR"
  fi
  if [ ! -f "$idx" ] || [ -n "$(find "$VIEWER_DIR/src" "$VIEWER_DIR/public" "$VIEWER_DIR/index.html" "$VIEWER_DIR/package.json" -newer "$idx" -print -quit 2>/dev/null)" ]; then
    echo "  building the viewer (about a minute)..."
    (cd "$VIEWER_DIR" && npm run build >"$LOG_DIR/viewer-build.log" 2>&1) || die "viewer build failed: $LOG_DIR/viewer-build.log"
  fi
  ok "viewer dist ($(date -r "$idx" '+%m-%d %H:%M'))"
  echo "  cargo build --release -p station (seconds when up to date)..."
  (cd "$REPO" && cargo build --release -p station >"$LOG_DIR/station-build.log" 2>&1) || {
    if grep -q "vesc_trampa.rs" "$LOG_DIR/station-build.log"; then
      warn "stale vesc-trampa build cache (generated proto missing): cleaning that crate and retrying"
      (cd "$REPO" && cargo clean --release -p vesc-trampa >/dev/null 2>&1 && cargo build --release -p station >"$LOG_DIR/station-build.log" 2>&1) \
        || die "station build failed: $LOG_DIR/station-build.log"
    else
      die "station build failed: $LOG_DIR/station-build.log"
    fi
  }
  ok "station binary ($(date -r "$STATION_BIN" '+%m-%d %H:%M'))"
}

check_python() {
  step "3. Python environments"
  (cd "$IK_DIR" && uv sync --quiet) && ok "elrobot-ik-api" || die "uv sync failed in $IK_DIR"
  (cd "$PICK_DIR" && uv sync --quiet) && ok "robot-pick" || die "uv sync failed in $PICK_DIR"
}

check_models_and_calib() {
  step "4. Vision models and camera calibration"
  local size onnx
  size="$(awk '/^depth:/{f=1} f && /^ *size:/{print $2; exit}' "$PICK_DIR/config.yaml")"
  onnx="$PICK_DIR/models/crestereo/crestereo_combined_iter5_${size}.onnx"
  if [ -f "$onnx" ]; then
    ok "depth model (CREStereo $size)"
  else
    warn "depth model missing: $onnx"
    if ask "Download CREStereo now (~355 MB archive, keeps ~150 MB)?"; then
      mkdir -p "$PICK_DIR/models/crestereo"
      (cd "$PICK_DIR/models/crestereo" && curl -fL https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/284_CREStereo/non_tensorrt/resources_iter5.tar.gz | tar -xz --include='*combined*') \
        && [ -f "$onnx" ] && ok "depth model downloaded" || die "download failed"
    else
      warn "observe/pick will fail until it is there (command at the top of robot_pick/perception/depth.py)"
    fi
  fi
  local f
  for f in calib/stereo.npz calib/hand_eye.npz; do
    [ -f "$PICK_DIR/$f" ] && ok "$f (from git; valid only if the cameras were not moved)" || warn "$f missing: redo that calibration (see the wiki)"
  done
}

check_hardware() {
  step "5. Arm USB and other programs that talk to the arm"
  local ports; ports="$(ls /dev/cu.usbmodem* 2>/dev/null || true)"
  [ -n "$ports" ] && ok "USB serial: $(echo $ports)" || die "no /dev/cu.usbmodem*: plug the arm's USB into this Mac (directly, not via a hub) and switch on its 12 V"
  local p cwd
  for p in $(station_pids); do
    cwd="$(pid_cwd "$p")"
    if [ "$cwd" = "$STATION_DIR" ]; then
      ok "station already running from this repo (pid $p)"
    else
      warn "another station is running (pid $p, folder $cwd): only one program may own the arm"
      if ask "Stop it?"; then kill -INT "$p"; sleep 2; kill -0 "$p" 2>/dev/null && die "pid $p still running" || ok "stopped pid $p"; fi
    fi
  done
  for p in $(pgrep -f "bin/delicate-ai$|uv run delicate-ai$|actions_server.py" 2>/dev/null || true) $(ik_pids); do
    cwd="$(pid_cwd "$p")"
    case "$cwd" in "$IK_DIR"*) continue ;; esac
    warn "pid $p ($(ps -o command= -p "$p" | cut -c1-80)) can command the arm"
    if ask "Stop it?"; then kill -INT "$p"; sleep 2; ok "sent stop to pid $p"; fi
  done
  if web_up && [ -z "$(for p in $(station_pids); do [ "$(pid_cwd "$p")" = "$STATION_DIR" ] && echo y; done)" ]; then
    die "something else answers on $WEB: stop it first"
  fi
}

do_check() { mkdir -p "$LOG_DIR"; check_tools; check_builds; check_python; check_models_and_calib; check_hardware; }

# -- station and arm API -------------------------------------------------------------------------------------

# start_station [on|off]: the station from this repo, with or without ST3215_IGNORE_VOLTAGE_ERROR=1.
# A running station is reused only if this script started it with the same flag; otherwise it is restarted.
start_station() {
  local want="${1:-off}" p rec_pid rec_flag rec_log
  step "Station (voltage-error flag $want)"
  if [ -f "$LOG_DIR/station.state" ]; then read -r rec_pid rec_flag rec_log <"$LOG_DIR/station.state"; fi
  for p in $(station_pids); do
    [ "$(pid_cwd "$p")" = "$STATION_DIR" ] || continue
    if [ "$p" = "${rec_pid:-}" ] && [ "${rec_flag:-}" = "$want" ] && web_up; then
      ok "running (pid $p, flag $want), http://$WEB"
      verify_station_flag "$want" && helper wait-bus --timeout 20 >/dev/null && return 0
    fi
    stop_station
  done
  local log="$LOG_DIR/station-$(date +%Y%m%d-%H%M%S).log"
  [ -d "$STATION_DIR/station_data" ] || warn "no station_data yet: a new one is created now (the arm will need calibrating)"
  if [ "$want" = on ]; then
    launch "$log" "$STATION_DIR" env ST3215_IGNORE_VOLTAGE_ERROR=1 "$STATION_BIN" --web "$WEB" --tcp "$TCP"
  else
    launch "$log" "$STATION_DIR" env -u ST3215_IGNORE_VOLTAGE_ERROR "$STATION_BIN" --web "$WEB" --tcp "$TCP"
  fi
  local i
  for i in $(seq 1 60); do web_up && break; sleep 0.5; done
  web_up || die "station did not open http://$WEB within 30 s: see $log"
  p="$(for q in $(station_pids); do [ "$(pid_cwd "$q")" = "$STATION_DIR" ] && echo "$q"; done | head -1)"
  echo "$p $want $log" >"$LOG_DIR/station.state"
  ok "started (pid $p), log $log"
  helper wait-bus --timeout 30 || die "the station does not see the arm: check the 12 V supply and the USB cable"
  verify_station_flag "$want" || die "the running station's flag is not '$want'"
}

# The flag is checked on the running process itself: macOS hides other processes' environments, so the proof is
# the line the patched driver logs when it reads ST3215_IGNORE_VOLTAGE_ERROR=1, in the log file that lsof shows
# is that very process's stdout (not an older log).
verify_station_flag() {
  local want="$1" pid flag log out i line="ST3215_IGNORE_VOLTAGE_ERROR=1: servo replies flagging only over/under-voltage are accepted"
  read -r pid flag log <"$LOG_DIR/station.state" || return 1
  out="$(lsof -a -p "$pid" -d 1 -Fn 2>/dev/null | sed -n 's/^n//p')"
  [ "$out" = "$log" ] || { bad "pid $pid writes to '$out', expected $log"; return 1; }
  if [ "$want" = on ]; then
    for i in $(seq 1 20); do grep -qF "$line" "$log" && break; sleep 0.5; done
    grep -qF "$line" "$log" && ok "pid $pid has the flag: its own log ($log) says: $line" || { bad "pid $pid did not log the flag"; return 1; }
  else
    sleep 2
    grep -qF "$line" "$log" && { bad "pid $pid runs WITH the flag"; return 1; }
    ok "pid $pid runs without the flag (its log has no flag line)"
  fi
}

stop_station() {
  local p
  for p in $(station_pids); do
    [ "$(pid_cwd "$p")" = "$STATION_DIR" ] || continue
    kill -INT "$p"
    local i; for i in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$p" 2>/dev/null && die "station pid $p did not stop" || ok "station stopped (pid $p)"
  done
  rm -f "$LOG_DIR/station.state"
}

start_arm_api() {
  step "Arm API (elrobot-ik) on 127.0.0.1:$IK_PORT"
  if ik_up; then
    ok "already running"
  else
    local log="$LOG_DIR/elrobot-ik-$(date +%Y%m%d-%H%M%S).log"
    launch "$log" "$IK_DIR" env IK_HOST=127.0.0.1 IK_PORT=$IK_PORT uv run elrobot-ik
    local i; for i in $(seq 1 60); do ik_up && break; sleep 0.5; done
    ik_up || die "arm API did not start: see $log"
    ik_pids | head -1 >"$LOG_DIR/elrobot-ik.pid"
    ok "started, log $log"
  fi
  local arms; arms="$(curl -s --max-time 5 "http://127.0.0.1:$IK_PORT/api/v1/arms")"
  echo "$arms" | python3 -c '
import json, sys
arms = json.load(sys.stdin)
import math
for a in arms:
    print("  arm {id}: role {role}, calibrated {calibrated}, torque {torque_enabled}".format(**a))
    if a["calibrated"]:
        print("    joints " + "  ".join("J%d %+.1f" % (i + 1, math.degrees(j["angle_rad"])) for i, j in enumerate(a["joints"][:7]))
              + "   gripper %.0f %% open" % (100 * a["gripper"]))
        q = a["pose"]["position"]
        print("    tool point x %.1f  y %.1f  z %.1f cm" % (q["x"] * 100, q["y"] * 100, q["z"] * 100))
sys.exit(0 if any(a["calibrated"] for a in arms) else 1)' && ok "the arm API sees a calibrated arm" || warn "the arm API sees no calibrated arm"
}

stop_arm_api() {
  local p
  for p in $(ik_pids); do
    case "$(pid_cwd "$p")" in "$IK_DIR"*) kill -INT "$p" 2>/dev/null && ok "arm API stopped (pid $p)" ;; esac
  done
}

# -- calibration ---------------------------------------------------------------------------------------------

fresh_station_data() {
  local bak="$STATION_DIR/station_data.bak-$(date +%Y%m%d-%H%M%S)"
  stop_arm_api; stop_station
  mv "$STATION_DIR/station_data" "$bak" && ok "old station_data kept as $bak"
  start_station
}

do_calibrate() {
  step "Arm calibration"
  helper status || warn "the servos report a problem (above): fix it before calibrating"
  helper calibrated; local rc=$?
  if [ $rc -eq 0 ]; then
    ok "this station_data already holds a frozen calibration"
    ask "Recalibrate anyway (keeps the old station_data as a backup)?" || return 0
    fresh_station_data
  elif [ $rc -eq 3 ]; then
    warn "partly frozen calibration: starting over with a fresh station_data"
    fresh_station_data
  fi
  cat <<EOF

  How it works: the arm goes limp; you move each joint BY HAND from one end stop to the other while the station
  records the range. Then Freeze centres each range and writes small offset corrections into the servos.
    - Clear the table around the arm. Hold the arm: with torque off, J2-J4 fall under their own weight.
    - One joint at a time, slowly, to BOTH ends. Touch each stop gently; never force a joint.
    - The gripper: open and close the jaws fully by hand.
    - Switch the 12 V off at once if anything smells hot or a joint will not move.
EOF
  ask "Ready to start the hand calibration?" || { warn "calibration skipped"; return 1; }

  local on arm_on; on="$(helper torqued)"
  arm_on="$(echo "$on" | tr ',' '\n' | grep -v '^8$' | grep -v '^$' | tr '\n' ',' | sed 's/,$//')"
  if [ -n "$arm_on" ]; then
    warn "joints $arm_on hold torque: they hold the arm up. SUPPORT THE ARM with one hand now."
    confirm_word limp || { warn "stopped"; return 1; }
  elif [ -n "$on" ]; then
    echo "  The gripper has torque on: it goes limp (anything in its jaws drops)."
    ask "Switch gripper torque off?" || { warn "stopped"; return 1; }
  fi
  [ -n "$on" ] && { helper torque-off --motors "$on" || die "torque did not switch off"; }

  local force=""
  while true; do
    helper sweep; rc=$?
    [ $rc -eq 0 ] && break
    [ $rc -eq 130 ] && { warn "stopped"; return 1; }
    echo
    echo "  Some joints need a look (listed above). 'sweeping' = not both stops reached yet;"
    echo "  'CHECK: offset' = the range is not centred where the last calibration put it (a stop not reached?)."
    local a; read -r -p "  [s]weep more, [f]reeze anyway, [q]uit: " a
    case "$a" in f|F) force="--force"; break ;; q|Q) warn "stopped without freezing"; return 1 ;; *) ;; esac
  done
  echo
  echo "  Freeze writes the new offsets into the servos' EEPROM and stores the ranges in station_data."
  confirm_word freeze || { warn "not frozen"; return 1; }
  helper freeze $force || die "freeze failed: do not move the arm with software; look at the station log"
  CAL_SNAP="$LOG_DIR/calibration-$(date +%Y%m%d-%H%M%S).json"
  helper snapshot --out "$CAL_SNAP" >/dev/null && ok "calibration saved for the checks: $CAL_SNAP"
}

# -- Auto Calibrate -------------------------------------------------------------------------------------------

do_autocal() {
  local mode="${1:-}"   # --preflight: stop after the pre-flight; --go: the operator already said go (no prompt)
  mkdir -p "$LOG_DIR"
  step "Auto Calibrate: build"
  grep -q "ST3215_IGNORE_VOLTAGE_ERROR" "$STATION_BIN" 2>/dev/null \
    && ok "this station build supports ST3215_IGNORE_VOLTAGE_ERROR" \
    || die "this station build lacks the ST3215_IGNORE_VOLTAGE_ERROR patch: ./setup-robot.sh check rebuilds it"
  check_hardware
  stop_arm_api   # nothing else may command the arm while it calibrates
  start_station on
  step "Auto Calibrate: pre-flight (read-only)"
  helper autocal-preflight || die "pre-flight failed: nothing was sent to the arm"
  local pre="$LOG_DIR/pre-autocal-$(date +%Y%m%d-%H%M%S).json"
  helper snapshot --out "$pre" >/dev/null && ok "offsets before the run saved: $pre"
  [ "$mode" = "--preflight" ] && { echo "  Pre-flight only. Start it with: ./setup-robot.sh autocal"; return 0; }
  cat <<'TXT'

  What happens: the station's own routine drives every joint, one at a time, into both of its end stops
  UNDER POWER (about 3 minutes, ~32 steps), then freezes the calibration.
    - Clear the table and everything within the arm's reach.
    - Keep a hand on the 12 V switch. Off = the arm goes limp and falls.
    - Software stop from another terminal: ./setup-robot.sh autocal-stop (also limp).
    - Automatic Stop: a servo >= 65 C or flagging overheat for 0.75 s, supply < 10.0 V for > 1 s,
      a motor missing for > 3 s, no progress for 90 s, not started after 10 s.
TXT
  if [ "$mode" != "--go" ]; then confirm_word go || { warn "not started"; return 1; }; fi
  step "Auto Calibrate: running"
  helper autocal-run --log-dir "$LOG_DIR"; local rc=$?
  case $rc in
    0) ok "auto-calibration done and frozen" ;;
    2) die "Stop sent (reason above): the arm is limp. Look at it before anything else." ;;
    9) die "lost the station during calibration" ;;
    *) die "auto-calibration did not finish (code $rc): see above; the station keeps the flag on" ;;
  esac
  step "Auto Calibrate: result"
  helper autocal-verify || warn "some rows need a look (CHECK above)"
  step "Max-voltage limit back to 14.0 V (the servo reset set it to 12.0 V)"
  helper set-max-voltage --volts 14.0 \
    || die "max voltage NOT restored: the station stays up WITH the flag so the bus keeps working; do not restart it without"
  start_station off
  step "Checks without the flag"
  helper status || die "servo problems without the flag (above)"
  start_arm_api
  CAL_SNAP="$LOG_DIR/calibration-$(date +%Y%m%d-%H%M%S).json"
  helper snapshot --out "$CAL_SNAP" >/dev/null && ok "calibration saved for the power-cycle check: $CAL_SNAP"
  echo "  Compare the 3D view at http://$WEB with the real arm (joint angles above)."
  echo "  Then the 12 V power-cycle check: ./setup-robot.sh verify"
}

# -- verification --------------------------------------------------------------------------------------------

do_verify() {
  step "Calibration survives a station restart"
  helper calibrated || die "no frozen calibration in this station_data: run ./setup-robot.sh calibrate"
  local snap="${CAL_SNAP:-$LOG_DIR/calibration-$(date +%Y%m%d-%H%M%S)-ref.json}"
  [ -f "$snap" ] || helper snapshot --out "$snap" >/dev/null
  stop_arm_api; stop_station; start_station
  sleep 3
  helper compare --ref "$snap" || die "the calibration did not reload"
  local log; log="$(ls -t "$LOG_DIR"/station-*.log | head -1)"
  local n; n="$(grep -c invalid_range "$log" || true)"
  [ "${n:-0}" -eq 0 ] && ok "no 'invalid_range' in the new station log" || warn "$n 'invalid_range' lines in $log"

  step "Calibration survives a 12 V power cycle (the servos keep their offsets)"
  if ask "Do the power-cycle check now? (you switch the 12 V off and on; the arm goes limp: support it)"; then
    read -r -p "  Switch the 12 V OFF, wait 5 s, switch it ON, then press Enter. " _
    helper wait-bus --timeout 60 || die "the arm did not come back"
    sleep 2
    helper compare --ref "$snap" || die "offsets changed across the power cycle: the servos did not keep their calibration; recalibrate before any motion"
  else
    warn "power-cycle check skipped"
  fi

  start_arm_api
  step "robot-pick doctor and arm-status (read-only)"
  (cd "$PICK_DIR" && uv run robot-pick doctor) && ok "doctor" || warn "doctor reported a problem (above)"
  (cd "$PICK_DIR" && uv run robot-pick arm-status) || warn "arm-status failed"

  step "Cameras (left/right order)"
  if ask "Take one look with the cameras now? (first run downloads the detector, may take minutes)"; then
    (cd "$PICK_DIR" && uv run robot-pick observe) || warn "observe failed (above)"
    local img="$PICK_DIR/data/anaglyph_last.jpg"
    if [ -f "$img" ]; then
      open "$img" 2>/dev/null || true
      echo "  $img: blue and red copies side by side on the SAME rows = cameras right."
      echo "  Offset up/down or badly misaligned = swap cameras.left.index and cameras.right.index in config.yaml."
    fi
  fi
}

summary() {
  step "Done"
  echo "  Station:  http://$WEB   (Robot Pick page: http://$WEB/robot-pick)"
  echo "  Arm API:  http://127.0.0.1:$IK_PORT/api/v1"
  echo "  Logs:     $LOG_DIR"
  echo "  Stop both: ./setup-robot.sh stop"
  echo "  First real move (asks you to type go):"
  echo "    cd \"$PICK_DIR\" && uv run robot-pick arm-goto home --real"
}

case "${1:-all}" in
  check)     do_check ;;
  start)     do_check; start_station; helper status; start_arm_api ;;
  calibrate) mkdir -p "$LOG_DIR"; check_hardware; start_station; do_calibrate ;;
  verify)    mkdir -p "$LOG_DIR"; start_station; do_verify; summary ;;
  status)    helper status ;;
  autocal)   do_autocal "${2:-}" ;;
  autocal-stop) helper autocal-stop ;;
  stop)      stop_arm_api; stop_station ;;
  all)       do_check; start_station; do_calibrate && do_verify; summary ;;
  -h|--help|help) sed -n '2,26p' "$0" ;;
  *) echo "unknown command: $1"; sed -n '2,26p' "$0"; exit 2 ;;
esac
