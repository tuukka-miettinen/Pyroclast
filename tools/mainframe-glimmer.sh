#!/usr/bin/env bash
# Foreground Glimmer Unbound session on Mainframe. Leave the user's NemoChonk unit intact.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source tools/env-mainframe.sh
unset PYROCLAST_EXPERT_PROFILE PYROCLAST_PARALLEL PYROCLAST_GUESS_EXPERTS
fail() { echo "$*" >&2; exit 1; }
# Keep the Unbound model off the usual agent endpoints unless requested.
ports=18083,18082
check=0
ctx=131072
chunk=1024
reserve=2
pace=77
# On this 96 GB machine, allow enough host cache to switch among long chats.
# The engine takes memory as needed and caps this at half its RAM budget.
park=24
export PYROCLAST_MUSE_LONG_DRAFT="${PYROCLAST_MUSE_LONG_DRAFT:-1}"
[[ $PYROCLAST_MUSE_LONG_DRAFT == [01] ]] || fail "PYROCLAST_MUSE_LONG_DRAFT must be 0 or 1"
usage="Usage: $0 [--check] [--service-ports] [--256k]
Default: private test ports 18083 and 18082. --service-ports uses 8083 and 8082.
Either mode temporarily stops idle NemoChonk. Ctrl+C restores it."
for option in "$@"; do
    case "$option" in
        --check) check=1 ;;
        --service-ports) ports=8083,8082 ;;
        # Full attention takes longer between temperature checks near 256K.
        --256k) ctx=262144; reserve=1.25; chunk=512; pace=74 ;;
        --help) echo "$usage"; exit 0 ;;
        *) fail "$usage" ;;
    esac
done

bin=target/release/pyroclast
[[ -x $bin ]] || fail "Build this worktree with cargo build --release first"
stem=Muse-Glimmer-1.5-30B
model_dir="$(cd .. && pwd)/models/$stem-Unbound-GGUF"
weights="$model_dir/$stem-Unbound-Q4_K_M.gguf"
draft="$model_dir/dflash-$stem-Q4_0.gguf"
vision="$model_dir/mmproj-$stem-Unbound-BF16.gguf"
require_weight() {
    [[ -f $1 && $(stat -c %s -- "$1") == "$2" ]] || fail "Missing or incomplete weight file $1"
}
require_weight "$weights" 20137128224
require_weight "$draft" 1573620736
require_weight "$vision" 3852786720
# One request runs at a time. Additional requests wait in the queue.
args=(serve --model "$weights" --draft "$draft" --eyes "$vision"
      --bind 127.0.0.1 --port "$ports" --parallel 1
      --ctx "$ctx" --chunk "$chunk" --reserve "$reserve" --park "$park" --tail-checkpoint on)

# Use the same exclusive lock as other manual GPU trials on the host.
exec 8>>"${XDG_RUNTIME_DIR:?run from a user login shell}/pyroclast-pi-1m.lock"
flock -n 8 || fail "The GPU is reserved by another session"
if [[ -f ../pyroclast-cooling-20261223/lock ]]; then
    exec 9>>../pyroclast-cooling-20261223/lock
    flock -n 9 || fail "Another GPU trial is active"
fi
systemctl --user is-active --quiet pyroclast || fail "Expected an active pyroclast user service"
[[ $(pgrep -xc pyroclast) == 1 ]] || fail "Expected one running engine"
service_pid=$(systemctl --user show -p MainPID --value pyroclast)
[[ "$service_pid" == "$(pgrep -x pyroclast)" ]] || fail "The running engine is outside pyroclast.service"
# Preserve hostname validation for the existing Tailscale proxy on the
# usual ports. Never start a proxy or listen outside loopback.
if [[ $ports == 8083,8082 ]]; then
    mapfile -d '' -t current < "/proc/$service_pid/cmdline"
    for i in "${!current[@]}"; do
        if [[ ${current[i]} == --tailscale && ${current[i+1]:-} == on ]]; then
            args+=(--tailscale on)
            break
        fi
    done
fi
if [[ $ports == 18083,18082 ]] && ss -H -ltn | grep -E ':(18083|18082) ' >/dev/null; then
    fail "A test port is already in use"
fi
nemo_ready() {
    local port
    for port in 8083 8082; do
        curl -fsS --noproxy '*' --max-time 4 "http://127.0.0.1:$port/health" 2>/dev/null |
            python3 -c 'import json,sys
d=json.loads(sys.stdin.read() or "{}")
sys.exit(d.get("status") != "ok" or d.get("arch") != "nemochonk")' || return 1
    done
}
nemo_ready || fail "Expected healthy NemoChonk endpoints on ports 8083 and 8082"
PYTHONPATH=tools python3 -B - <<'PY'
import json
import time
import urllib.request
import glimmer_guard as guard

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def fetch(name):
    with opener.open("http://127.0.0.1:8083/" + name, timeout=4) as response:
        return json.load(response)

sensors = guard.sensors()
for i in range(2):
    if i:
        time.sleep(1)
    temps = guard.read(sensors)
    if max(temps.values()) >= guard.PACE:
        raise SystemExit(f"Let the GPU cool before switching models {temps}")
    status, stats = fetch("status"), fetch("stats")
    if status["busy"] or status["queued"] or any(stats[key] for key in
            ("active", "decoding", "running", "paused", "kv_reserved_tokens")):
        raise SystemExit("NemoChonk is busy. The service is unchanged.")
print("NemoChonk idle. GPU temperatures in C", temps)
PY
if (( check )); then
    echo "Three weight files have the expected sizes. The service is unchanged."
    echo "Glimmer Unbound on loopback ports $ports, ctx=$ctx, chunk=$chunk, reserve=$reserve, park=$park, tail checkpoint on, target=${pace}C, long draft pruning=$PYROCLAST_MUSE_LONG_DRAFT"
    exit 0
fi

guard_pid=""
restore() {
    local result=$?
    trap - EXIT
    trap '' HUP INT TERM PIPE
    # A closed SSH terminal can make even an echo fail. Always reach
    # the explicit service restart and both health checks below.
    set +e
    if [[ -n $guard_pid ]]; then
        kill -TERM "$guard_pid" 2>/dev/null || true
        wait "$guard_pid" || true
    fi
    for _ in {1..10}; do
        pgrep -x pyroclast >/dev/null || break
        systemctl --user is-active --quiet pyroclast && break
        sleep 1
    done
    if ! pgrep -x pyroclast >/dev/null; then
        echo "Restoring the original Pyroclast service"
        systemctl --user start pyroclast || fail "Could not restart pyroclast.service"
    fi
    for _ in {1..180}; do
        if nemo_ready; then
            echo "NemoChonk is ready on ports 8083 and 8082"
            exit "$result"
        fi
        sleep 1
    done
    fail "NemoChonk has not returned. Check systemctl --user status pyroclast"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
trap 'exit 141' PIPE
systemctl --user stop pyroclast
if pgrep -x pyroclast >/dev/null; then fail "Another engine is still running"; fi
awk '/^MemAvailable:/ {ok = ($2 >= 16 * 1048576)} END {exit !ok}' /proc/meminfo ||
    fail "Insufficient free RAM for this Glimmer Unbound profile"
echo "Starting Glimmer Unbound on loopback ports $ports. Press Ctrl+C to return to NemoChonk."
python3 -Bu tools/glimmer_guard.py --target-c "$pace" -- "$bin" "${args[@]}" &
guard_pid=$!
result=0
wait "$guard_pid" || result=$?
guard_pid=""
exit "$result"
