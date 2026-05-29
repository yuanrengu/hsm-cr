#!/usr/bin/env bash
# Populate models/roberta-large-mnli/ from a HuggingFace mirror.
#
# Why a script (and a mirror) instead of letting transformers download?
# huggingface.co is intermittently unreachable from some networks
# (CN especially). The 1.3 GB pytorch_model.bin will silently hang on
# SSL handshake and there's no resume-friendly fallback in
# transformers' download path. This script uses curl with an explicit
# timeout, falls back to a domestic mirror, and writes directly into
# the project tree so future runs find it via NLIDetector's path
# resolver — no HuggingFace cache rewiring needed.
#
# Usage:
#   scripts/download_nli_model.sh
#
# Override the mirror:
#   HF_MIRROR=https://huggingface.co scripts/download_nli_model.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${REPO_ROOT}/models/roberta-large-mnli"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
REPO="roberta-large-mnli"

mkdir -p "${MODEL_DIR}"

download() {
    local file="$1"
    local target="${MODEL_DIR}/${file}"
    if [[ -f "${target}" ]]; then
        echo "  ✓ ${file} (already present)"
        return
    fi
    echo "  Downloading ${file}..."
    # --max-time 600 caps the whole transfer at 10 min — enough for the
    # 1.3 GB binary on a slow link, while still failing fast on a stuck
    # connection. -L follows the mirror's 302 redirect to the CDN.
    curl -fsSL --max-time 600 \
        -o "${target}.tmp" \
        "${MIRROR}/${REPO}/resolve/main/${file}"
    mv "${target}.tmp" "${target}"
}

echo "Populating ${MODEL_DIR} from ${MIRROR}..."
download config.json
download tokenizer.json
download tokenizer_config.json
download vocab.json
download merges.txt
download pytorch_model.bin

echo ""
echo "Done. Model files in ${MODEL_DIR}:"
ls -lh "${MODEL_DIR}"
echo ""
echo "NLIDetector will pick this up automatically — no config change needed."
