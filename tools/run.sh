#!/bin/bash
# The Linux counterpart of tools/run.ps1: runs pyroclast with a time limit and prints both outputs.
# tools/run.sh "same --at 5000" 150
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
secs=${2:-240}
out=$(mktemp); err=$(mktemp)
timeout "$secs" "$root/target/release/pyroclast" $1 >"$out" 2>"$err"; rc=$?
if [ $rc = 124 ]; then echo "TIMED OUT after $secs s: stopped"; fi
cat "$err"; echo '---'; cat "$out"; echo "exit code $rc"
rm -f "$out" "$err"
