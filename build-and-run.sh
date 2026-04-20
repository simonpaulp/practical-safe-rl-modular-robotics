#!/bin/bash
set -exo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# echo "Fetching mujoco prebuilt binaries"
# curl -L https://github.com/google-deepmind/mujoco/releases/download/3.7.0/mujoco-3.7.0-linux-x86_64.tar.gz -o /tmp/mujoco-install.tar.gz
# mkdir -p ${SCRIPT_DIR}/mujoco-install
# tar -xzf /tmp/mujoco-install.tar.gz -C ${SCRIPT_DIR}/mujoco-install --strip-components 1

echo "Setting up python venv"
# Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
    echo "[INFO] uv not found, installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"

    if ! command -v uv >/dev/null 2>&1; then
        echo "[ERROR] uv installation failed." >&2
        exit 1
    fi
else
    echo "[INFO] uv is already installed."
fi

(cd ${SCRIPT_DIR}/sim2real-robco && uv sync)
echo "Make sure to source the venv: source ${SCRIPT_DIR}/sim2real-robco/.venv/bin/activate"
