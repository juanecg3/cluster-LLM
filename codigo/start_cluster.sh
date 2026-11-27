#!/usr/bin/env bash
set -Eeuo pipefail

# Perfil B: three loopback CPU RPC workers and one llama-server coordinator.
# Run from any directory: bash codigo/start_cluster.sh [start|status|stop]

ACTION="${1:-start}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
MODEL_PATH="${MODEL_PATH:-/content/modelos/qwen2.5-3b-instruct-q8_0.gguf}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-/content/llama.cpp/build-rpc-cuda/bin}"
WORKER_LIMIT_KB="${WORKER_LIMIT_KB:-2097152}"
MASTER_LIMIT_KB="${MASTER_LIMIT_KB:-4194304}"
WORKER_TIMEOUT="${WORKER_TIMEOUT:-90}"
MASTER_TIMEOUT="${MASTER_TIMEOUT:-1800}"

declare -a WORKER_PORTS=(50052 50053 50054)
declare -a WORKER_NAMES=(worker-1 worker-2 worker-3)
RPC_BIN=""

find_bin() {
    local name="$1"
    local candidate
    for candidate in "$LLAMA_BIN_DIR/$name" \
        "/content/llama.cpp/build/bin/$name" \
        "/content/llama.cpp/bin/$name"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    for candidate in /content/llama.cpp/build-*/bin/"$name"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    if command -v "$name" >/dev/null 2>&1; then
        command -v "$name"
        return 0
    fi
    return 1
}

pid_file() { printf '%s/%s.pid' "$LOG_DIR" "$1"; }
log_file() { printf '%s/%s.log' "$LOG_DIR" "$1"; }

is_running() {
    local name="$1" pidfile pid command_line
    pidfile="$(pid_file "$name")"
    [[ -f "$pidfile" ]] || return 1
    read -r pid < "$pidfile" || return 1
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    [[ -r "/proc/$pid/cmdline" ]] || return 1
    command_line="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
    case "$name" in
        llama-server) [[ "$command_line" == *llama-server* ]] ;;
        worker-*) [[ "$command_line" == *rpc-server* ]] ;;
        *) return 1 ;;
    esac
}

stop_one() {
    local name="$1" pidfile pid
    pidfile="$(pid_file "$name")"
    [[ -f "$pidfile" ]] || return 0
    read -r pid < "$pidfile" || true
    if is_running "$name"; then
        printf 'Stopping %s (PID %s)\n' "$name" "$pid"
        kill "$pid" 2>/dev/null || true
        for _ in {1..20}; do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f -- "$pidfile"
}

status() {
    local name pidfile pid
    for name in worker-1 worker-2 worker-3 llama-server; do
        pidfile="$(pid_file "$name")"
        if is_running "$name"; then
            read -r pid < "$pidfile"
            {
                printf '===== process snapshot %s | PID=%s | columns: PID VSZ_KiB RSS_KiB STAT COMMAND =====\n' "$(date -Is)" "$pid"
                ps -o pid=,vsz=,rss=,stat=,args= -p "$pid"
            } | tee -a "$(log_file "$name")"
        else
            printf '%s: not running\n' "$name"
        fi
    done
}

wait_for_port() {
    local name="$1" port="$2" pid="$3" timeout="$4"
    for ((i = 1; i <= timeout; i++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            printf '%s exited before opening port %s. Recent log:\n' "$name" "$port" >&2
            tail -n 60 "$(log_file "$name")" >&2 || true
            return 1
        fi
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            exec 3>&- 3<&-
            printf '%s is listening on 127.0.0.1:%s\n' "$name" "$port"
            return 0
        fi
        sleep 1
    done
    printf 'Timed out waiting for %s on port %s. Recent log:\n' "$name" "$port" >&2
    tail -n 60 "$(log_file "$name")" >&2 || true
    return 1
}

launch_limited() {
    local name="$1" limit_kb="$2" port="$3" timeout="$4"
    shift 4
    local pidfile logfile pid
    pidfile="$(pid_file "$name")"
    logfile="$(log_file "$name")"
    if is_running "$name"; then
        read -r pid < "$pidfile"
        printf '%s already running (PID %s); stop it before starting again.\n' "$name" "$pid" >&2
        return 1
    fi
    rm -f -- "$pidfile"
    {
        printf '\n===== start %s | %s | VSZ limit %s KiB =====\n' "$name" "$(date -Is)" "$limit_kb"
        printf 'command:'
        printf ' %q' "$@"
        printf '\n'
    } >> "$logfile"

    # Hide Colab's optional T4 from each worker and master: Profile B workers
    # are CPU RPC processes; the T4 can be measured separately as a baseline.
    nohup bash -c 'ulimit -v "$1" || exit; shift; export CUDA_VISIBLE_DEVICES=""; export GGML_RPC_DEBUG="${GGML_RPC_DEBUG:-1}"; exec "$@"' \
        _ "$limit_kb" "$@" >> "$logfile" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$pidfile"
    wait_for_port "$name" "$port" "$pid" "$timeout"
}

start_cluster() {
    mkdir -p -- "$LOG_DIR"
    [[ -f "$MODEL_PATH" ]] || { printf 'Model file not found: %s\n' "$MODEL_PATH" >&2; return 2; }
    [[ "$WORKER_LIMIT_KB" == 2097152 && "$MASTER_LIMIT_KB" == 4194304 ]] ||
        printf 'WARNING: non-default VSZ limits worker=%s KiB master=%s KiB\n' "$WORKER_LIMIT_KB" "$MASTER_LIMIT_KB" >&2

    local server_bin worker_bin i port name
    server_bin="$(find_bin llama-server)" || { echo 'llama-server not found; set LLAMA_BIN_DIR.' >&2; return 2; }
    if worker_bin="$(find_bin ggml-rpc-server)"; then
        RPC_BIN="$worker_bin"
    elif worker_bin="$(find_bin rpc-server)"; then
        RPC_BIN="$worker_bin"
    else
        echo 'Neither ggml-rpc-server nor rpc-server was found; set LLAMA_BIN_DIR.' >&2
        return 2
    fi

    printf 'Model bytes: %s\n' "$(stat -c '%s' "$MODEL_PATH")"
    sha256sum "$MODEL_PATH"
    printf 'llama.cpp executables: %s | %s\n' "$server_bin" "$RPC_BIN"
    printf 'Starting workers with address-space limit %s KiB (not a physical-RAM limit).\n' "$WORKER_LIMIT_KB"

    for i in 0 1 2; do
        port="${WORKER_PORTS[$i]}"
        name="${WORKER_NAMES[$i]}"
        launch_limited "$name" "$WORKER_LIMIT_KB" "$port" "$WORKER_TIMEOUT" \
            "$RPC_BIN" --host 127.0.0.1 --port "$port"
    done

    local rpc_endpoints="127.0.0.1:50052,127.0.0.1:50053,127.0.0.1:50054"
    launch_limited llama-server "$MASTER_LIMIT_KB" 8080 "$MASTER_TIMEOUT" \
        "$server_bin" --model "$MODEL_PATH" --rpc "$rpc_endpoints" --tensor-split 1,1,1 \
        --ctx-size 4096 --n-predict 300 --temp 0 --seed 42 --no-mmap \
        --host 127.0.0.1 --port 8080 -lv 5

    printf '\nCluster processes (PID, VSZ KiB, RSS KiB):\n'
    status
    printf '\nLogs: %s\n' "$LOG_DIR"
    printf 'Master API: http://127.0.0.1:8080\n'
}

case "$ACTION" in
    start) start_cluster ;;
    audit)
        [[ -f "$MODEL_PATH" ]] || { printf 'Model file not found: %s\n' "$MODEL_PATH" >&2; exit 2; }
        printf 'Model: %s\n' "$MODEL_PATH"
        printf 'Exact size (bytes): %s\n' "$(stat -c '%s' "$MODEL_PATH")"
        sha256sum "$MODEL_PATH"
        ;;
    status) mkdir -p -- "$LOG_DIR"; status ;;
    stop)
        mkdir -p -- "$LOG_DIR"
        stop_one llama-server
        stop_one worker-3
        stop_one worker-2
        stop_one worker-1
        ;;
    *) printf 'Usage: bash %s [audit|start|status|stop]\n' "$0" >&2; exit 2 ;;
esac
