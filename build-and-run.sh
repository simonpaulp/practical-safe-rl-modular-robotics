#!/bin/bash
set -exo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Initializing/updating MuJoCo Playground submodule"
git -C "${SCRIPT_DIR}" submodule update --init --recursive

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

echo "Setting up ros workspace. This script assumes you sourced ros before running it, i.e. source /opt/ros/jazzy/setup.bash"
mkdir -p ${SCRIPT_DIR}/ros2_ws/src && cd ${SCRIPT_DIR}/ros2_ws/src
git clone https://gitlab.com/robco-public/ros/robco_ros2 || true
# Change commit here to update
cd robco_ros2 && git checkout ff95fb79023b620f943b1b7bd4711ce34ff8e752
cd ${SCRIPT_DIR}/ros2_ws/src

git clone https://github.com/learnsyslab/crisp_controllers.git || true
rm -f crisp_controllers/COLCON_IGNORE
# Required to successfully compile with pinnochio 4.0.0 because upstream crisp has include order issues!
python3 "${SCRIPT_DIR}/patch_crisp_controllers_for_jazzy_pinocchio.py" "${SCRIPT_DIR}/ros2_ws/src/crisp_controllers"

cd ${SCRIPT_DIR}/ros2_ws/src
# For connecting mujoco to the ros stack
git clone https://gitlab.lrz.de/00000000014C3161/practical-safe-rl-modular-robotics_ss26_t1.git -b add-ros2-packages || true

cd ${SCRIPT_DIR}/ros2_ws

set +x
source /opt/ros/jazzy/setup.bash
set -x

echo "Checking rosdep cache status..."
ROSDEP_CACHE_INDEX="$HOME/.ros/rosdep/sources.cache/index"
# Check if the cache index doesn't exist or is older than 24 hours (1440 minutes)
if [ ! -f "$ROSDEP_CACHE_INDEX" ] || [ -n "$(find "$ROSDEP_CACHE_INDEX" -mmin +1440 2>/dev/null)" ]; then
    echo "rosdep cache is missing or older than 24 hours. Updating..."
    rosdep update
else
    echo "rosdep cache is fresh. Skipping update."
fi

rosdep install --from-paths ${SCRIPT_DIR}/ros2_ws/src --ignore-src -r -y

export CMAKE_EXPORT_COMPILE_COMMANDS=ON
COLCON_ARGS=(
    --cmake-args
    "-G Ninja"
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
    "-DBUILD_TESTING=OFF"
    "-DPYTHON_EXECUTABLE=$(which python3)"
    "-DCMAKE_CXX_FLAGS=-Wall -Wextra -Wpedantic -Wshadow"
    --parallel-workers $(nproc)
    --event-handlers console_cohesion+
)

cd ${SCRIPT_DIR}/ros2_ws
echo "Starting ros ws build"

# build CRISP first with 1 worker to prevent OOM
colcon build --packages-select crisp_controllers \
    "${COLCON_ARGS[@]}" \
    --parallel-workers 1

# prevent rebuild of CRISP
touch ${SCRIPT_DIR}/ros2_ws/src/crisp_controllers/COLCON_IGNORE
# then build rest
colcon build "${COLCON_ARGS[@]}"

echo "Merging compile_commands.json files for IntelliSense..." # colcon produces a separate compile_commands.json for each package
jq -s 'add' ${SCRIPT_DIR}/ros2_ws/build/*/compile_commands.json > ${SCRIPT_DIR}/ros2_ws/build/compile_commands.json

echo "Now you can source ${SCRIPT_DIR}/ros2_ws/install/setup.bash and generate an mjcf for your xacro file using convert_robot_xacro_to_mjcf.py"
