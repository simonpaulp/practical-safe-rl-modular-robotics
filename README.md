For initial setup:
1. Ensure you have ninja build generator (`apt install ninja-build`)
2. Run ./build-and-run.sh

This will set up the venv and ros workspace. Next:

1. `source ros2_ws/install/setup.bash`
2. Convert the xacro file of the Robco config with `uv run python convert_robco_xacro_to_mjcf.py --xacro-file [your_xacro_file]`.
