#!/usr/bin/env bash
set -euo pipefail
pyroclast_script="$(readlink -f -- "${BASH_SOURCE[0]}")"
pyroclast_repo="$(cd -- "$(dirname -- "$pyroclast_script")/.." && pwd)"
source "$pyroclast_repo/tools/env-mainframe.sh"
exec "$pyroclast_repo/target/release/pyroclast" "$@"
