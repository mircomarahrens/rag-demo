#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/model"
mkdir -p "${MODEL_DIR}"

clone_if_missing() {
    local repo_url="$1"
    local target_dir="${MODEL_DIR}/$2"
    if [ -d "${target_dir}" ]; then
        echo "Skipping ${target_dir} (already exists)"
    else
        git clone "${repo_url}" "${target_dir}"
    fi
}

clone_if_missing "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2" "Mistral-7B-Instruct-v0.2"
clone_if_missing "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-AWQ" "Mistral-7B-Instruct-v0.2-AWQ"
clone_if_missing "https://huggingface.co/sentence-transformers/all-mpnet-base-v2" "all-mpnet-base-v2"
