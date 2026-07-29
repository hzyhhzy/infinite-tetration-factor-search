#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd -P
)"
cd "$script_dir"

binary="$script_dir/build/cubic_form_bench"
checkpoint="$script_dir/search-1p1e12-to-1e16.checkpoint"
log_file="$script_dir/search-1p1e12-to-1e16.log"
lock_file="$script_dir/search-1p1e12-to-1e16.lock"

search_command=(
    taskset -c 0-23
    stdbuf -oL -eL
    "$binary"
    --start 1100000000000
    --end 10000000000000000
    --exact
    --exact-backend rough
    --q-limit 10000
    --cpu-threads 24
    --cpu-chunk 8
    --tower-cache 100000000
    --p-window 10000000000
    --window-tiles 3
    --value-capacity 128000000
    --checkpoint-seconds 10
    --progress-seconds 30
    --stop-on-factor
    --checkpoint "$checkpoint"
)

case "${1:-}" in
    --dry-run)
        printf 'Command:'
        printf ' %q' "${search_command[@]}"
        printf '\nCheckpoint: %s\nLog: %s\n' "$checkpoint" "$log_file"
        exit 0
        ;;
    --help|-h)
        cat <<'EOF'
Usage:
  ./run_1p1e12_to_1e16.sh
  ./run_1p1e12_to_1e16.sh --dry-run

Foreground output is shown live and appended to the fixed log.

Run it safely after disconnecting:
  nohup ./run_1p1e12_to_1e16.sh >/dev/null 2>&1 &
  tail -f search-1p1e12-to-1e16.log

Running the same command again resumes from the durable checkpoint.
EOF
        exit 0
        ;;
    "")
        ;;
    *)
        printf 'Unknown option: %s\n' "$1" >&2
        exit 2
        ;;
esac

if [[ ! -x "$binary" ]]; then
    printf 'Missing executable: %s\n' "$binary" >&2
    printf 'Build first with: cmake --build build -j24\n' >&2
    exit 1
fi

if ! command -v taskset >/dev/null 2>&1; then
    printf 'taskset is required but was not found.\n' >&2
    exit 1
fi

if ! command -v stdbuf >/dev/null 2>&1; then
    printf 'stdbuf is required but was not found.\n' >&2
    exit 1
fi

if ! command -v flock >/dev/null 2>&1; then
    printf 'flock is required but was not found.\n' >&2
    exit 1
fi

exec 9>"$lock_file"
if ! flock -n 9; then
    printf 'Another search already holds %s\n' "$lock_file" >&2
    exit 1
fi

exec > >(tee -a "$log_file") 2>&1

on_exit() {
    status=$?
    trap - EXIT
    printf '[%s] search stopped with exit status %d\n' \
        "$(date --iso-8601=seconds)" "$status"
    exit "$status"
}
trap on_exit EXIT

printf '[%s] starting/resuming zero-loss search\n' \
    "$(date --iso-8601=seconds)"
printf 'checkpoint=%s\nlog=%s\n' "$checkpoint" "$log_file"
printf 'command:'
printf ' %q' "${search_command[@]}"
printf '\n'

"${search_command[@]}"
