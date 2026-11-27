#!/usr/bin/env bash
set -uo pipefail

# Single-process allocation-failure evidence for Perfil B. This is an
# intentionally failing test; run it manually in Colab after model audit.
# Usage: bash codigo/test_oom.sh [model.gguf]

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${1:-${MODEL_PATH:-/content/modelos/qwen2.5-3b-instruct-q8_0.gguf}}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-/content/llama.cpp/build-rpc-cuda/bin}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
LOG_FILE="${OOM_LOG:-$LOG_DIR/oom_test.log}"
LIMIT_KB=2097152

find_cli() {
    local path
    for path in "$LLAMA_BIN_DIR/llama-cli" \
        "/content/llama.cpp/build/bin/llama-cli" \
        "/content/llama.cpp/bin/llama-cli"; do
        if [[ -x "$path" ]]; then
            printf '%s\n' "$path"
            return 0
        fi
    done
    for path in /content/llama.cpp/build-*/bin/llama-cli; do
        if [[ -x "$path" ]]; then
            printf '%s\n' "$path"
            return 0
        fi
    done
    command -v llama-cli 2>/dev/null
}

mkdir -p -- "$LOG_DIR"
if [[ ! -f "$MODEL_PATH" ]]; then
    printf 'Model file not found: %s\n' "$MODEL_PATH" >&2
    exit 2
fi
LLAMA_CLI="$(find_cli)" || { echo 'llama-cli not found; set LLAMA_BIN_DIR.' >&2; exit 2; }

{
    printf '\n===== OOM LIMIT TEST | %s =====\n' "$(date -Is)"
    printf 'Model: %s\n' "$MODEL_PATH"
    printf 'Model size bytes: %s\n' "$(stat -c '%s' "$MODEL_PATH")"
    printf 'Model SHA-256: '
    sha256sum "$MODEL_PATH"
    printf 'llama.cpp CLI: %s\n' "$LLAMA_CLI"
    printf 'Address-space limit: %s KiB (ulimit -v; VSZ, not physical RAM)\n' "$LIMIT_KB"
    printf 'Command: %q -m %q --n-gpu-layers 0 --no-mmap --ctx-size 4096 --n-predict 1 --prompt %q\n' \
        "$LLAMA_CLI" "$MODEL_PATH" 'Synthetic memory-test prompt.'
    printf '\nMemory before test:\n'
    free -h 2>&1 || true
    printf '\n===== llama-cli output =====\n'
} >> "$LOG_FILE"
RUN_START_LINE="$(wc -l < "$LOG_FILE")"

set +e
(ulimit -v "$LIMIT_KB" && exec "$LLAMA_CLI" \
    --model "$MODEL_PATH" \
    --n-gpu-layers 0 \
    --no-mmap \
    --ctx-size 4096 \
    --n-predict 1 \
    --prompt 'Synthetic memory-test prompt.') >> "$LOG_FILE" 2>&1
EXIT_CODE=$?
set -e

{
    printf '\nllama-cli exit code: %s\n' "$EXIT_CODE"
    case "$EXIT_CODE" in
        0)
            printf 'Classification: test completed; no allocation failure reproduced.\n'
            ;;
        137)
            printf 'Classification: SIGKILL-style exit 137; cause is not established by this code alone.\n'
            ;;
        *)
            if sed -n "$((RUN_START_LINE + 1)),\$p" "$LOG_FILE" | grep -Eqi 'Cannot allocate memory|ENOMEM|std::bad_alloc|MemoryError|out of memory|failed to allocate'; then
                printf 'Classification: allocation failure text is present; inspect the output above for its source.\n'
            else
                printf 'Classification: nonzero exit; cause is unconfirmed. Inspect the output above; do not label it OOM without evidence.\n'
            fi
            ;;
    esac
    printf '\nKernel OOM evidence (may be unavailable in Colab):\n'
    if command -v dmesg >/dev/null 2>&1; then
        dmesg -T 2>&1 | tail -n 50 || true
    else
        printf 'dmesg is unavailable.\n'
    fi
    printf '===== END OOM LIMIT TEST | %s =====\n' "$(date -Is)"
} >> "$LOG_FILE" 2>&1

printf 'OOM probe finished with exit code %s. Evidence appended to %s\n' "$EXIT_CODE" "$LOG_FILE"
exit 0
