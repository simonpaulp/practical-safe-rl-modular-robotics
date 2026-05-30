For initial setup:
1. Ensure you have ninja build generator (`apt install ninja-build`)
2. Run ./build-and-run.sh

This will set up the venv and ros workspace. Next:

1. `source ros2_ws/install/setup.bash`
2. Convert the xacro file of the Robco config to xml files usable in mujoco/mjx/playground:
```
uv run python convert_robco_xacro_to_mjcf.py --xacro-file [your_xacro_file]`
```

Note that this will produce the files under `converted_xacro_files/[xacro_file_name.urdf.xacro]`, but the files actually used in playground need to be updated manually. `sim2real-robco/third_party/mujoco_playground` is the fork used for custom env configs / definitions. Any changes to the RL training setup should be made within the mujoco playground fork.

To copy the assets:
1.  `build-and-run.sh` as initial setup.
2.  Copy `[REPO_DIR]/converted_xacro_files/[your_xacro_filename]/**` to `sim2real-robco/third_party/mujoco_playground/mujoco_playground/_src/manipulation/robco_reach/xmls/`. You can also symlink for faster development using `ln -s`.