#!/bin/bash
set -exo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Fetching mujoco prebuilt binaries"
curl -L https://github.com/google-deepmind/mujoco/releases/download/3.7.0/mujoco-3.7.0-linux-x86_64.tar.gz -o /tmp/mujoco-install.tar.gz
mkdir -p ${SCRIPT_DIR}/mujoco-install
tar -xzf /tmp/mujoco-install.tar.gz -C ${SCRIPT_DIR}/mujoco-install --strip-components 1
