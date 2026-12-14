# Safe RL for Modular Robotics

## Description

This repository contains the source code of the practical course for training
and deploying safe reinforcement learning policies onto a RobCo robot.

- **`sim2real-robco/`**: Python project for converting RobCo xacro descriptions
into MuJoCo/MJX simulation scenes for RL training.
- **`ros2_ws/src/robot_controller/`**: ROS2 package that brings up the
`ros2_control` stack and invokes controllers to control the RobCo robot.
- **`ros2_ws/src/signal_publisher/`**: ROS2 package for publishing
configurable signal profiles to robot command topics for testing and debugging.
- **`ros2_ws/src/policy_deployment/`**: ROS2 package for deploying and
evaluating the performance of a reach policy.

The required documentation for the practical course can be found inside
**`doc/`**. This includes a report and a poster.

## Getting Started

### Dependencies

- [ROS2 Jazzy](https://docs.ros.org/en/jazzy/index.html)
- [Python 3.13+](https://www.python.org/downloads/release/python-3130/) with
[uv](https://github.com/astral-sh/uv)
- [ninja-build](https://ninja-build.org/)
- [PlotJuggler](https://github.com/facontidavide/PlotJuggler) (optional, for
testing/debugging)
- [Weights & Biases](https://wandb.ai/home) (optional, for tracking
policy training)
- [pre-commit](https://pre-commit.com/) (for contributing)

### Installing

Start by running the setup script to initialize the repo:

```bash
./build-and-run.sh
```

This sets up the Python venv via `uv` and builds the ROS2 workspace.

Source the local ROS2 workspace to make all ROS packages available:

```bash
source ros2_ws/install/setup.bash
```

If you work inside `sim2real-robco` or want to deploy a policy,
activate the virtual environment with:

```bash
source sim2real-robco/.venv/bin/activate
```

## Executing program

### Simulation (sim2real-robco)

To prepare a robot model for simulation, convert the RobCo xacro into an
MJCF scene by running:

```bash
uv run python convert_robco_xacro_to_mjcf.py --xacro-file <YOUR_XACRO_FILE>
```

This will produce output files under
`converted_xacro_files/<YOUR_XACRO_FILE_NAME>/`. Note that files used in
MuJoCo Playground need to be copied (or symlinked) manually — see
[Deploying Assets to MuJoCo Playground](#deploying-assets-to-mujoco-playground)
below.

To inspect a converted scene in the MuJoCo viewer, run:

```bash
uv run python -m mujoco.viewer --mjcf sim2real-robco/converted_xacro_files/<MODEL>/scene.xml
```

#### Deploying Assets to MuJoCo Playground

`sim2real-robco/third_party/mujoco_playground` is the fork used for custom
environment configurations and definitions. All changes to the RL training
setup should be made within this fork.

To deploy a converted model into the playground:

First, run the initial setup if not already done:

```bash
./build-and-run.sh
```

The patch script is run automatically and adjusts `#include` order for pinnochio because upstream crisp caused compatibility errors when building with pinnochio 2.0.

Then, copy the converted assets into the playground XML directory:

```bash
cp -r converted_xacro_files/<YOUR_XACRO_FILE_NAME>/** \
  sim2real-robco/third_party/mujoco_playground/mujoco_playground/_src/manipulation/robco_reach/xmls/
```

For faster development, you can use a symlink instead:

```bash
ln -s <REPO_DIR>/converted_xacro_files/<YOUR_XACRO_FILE_NAME> \
  sim2real-robco/third_party/mujoco_playground/mujoco_playground/_src/manipulation/robco_reach/xmls/
```

### Training a policy

RL training happens in a fork of the Mujocu Playground repository that is
tracked as a submodule of this repo.

To train the reach policy there, run:

```bash
uv run train-jax-ppo --env_name RobcoReach --impl warp
```

Note that this requires a GPU.

To track training with Weights & Biases, use:

```bash
uv run train-jax-ppo --env_name RobcoReach --impl warp --use_wandb --wandb_project robco_reach
```

For further documentation, check out the fork itself.

### Controlling the RobCo robot

To control the RobCo robot, launch the control stack with:

```bash
ros2 launch robot_controller controllers.launch.py
```

The robot will only react to ROS commands while its ROS interface is active.
Its ROS interface will automatically close after not receiving a message after
50ms. That is why it has to be activated after the controllers are launched.
To activate the interface, run:

```bash
bash ros2_ws/activate_robco_ros_control_mode.sh
```

From here, the robot can be controlled via the joint commander:

```bash
ros2 run robot_controller joint_commander.py
```

Alternatively, run a signal profile test to validate controller behaviour:

```bash
ros2 launch signal_publisher publish_signal.launch.py test_type:=<TEST_TYPE>
```

### Deploying a policy to the RobCo robot

To set up an RL policy to the robot, copy a checkpoint folder of the policy
into `ros2_ws/src/policy_deployment/policy_models`.

To prepare deployment, make sure that the control stack is running and the
robot's ROS interface is active.

If this is given, a policy can be deployed to the robot with:

```bash
ros2 launch policy_deployment record_policy_run.launch.py
```

This automatically records a ROS bag into `ros2_ws/bags/`.
Inside there, different runs can be compared visually by running the
the following inside the `ros2_ws/bags/` directory:

```bash
uv run trajectory_comparer.py
```

For a more sophisticated analysis between trajectories, adapt the filepaths
inside `evaluate_sim_real_pair.py` to the bags interest run the following
inside `ros2_ws/src/policy_deployment/evaluation/`:

```bash
uv run evaluate.py
```

### Testing a deployed policy in a Model-in-the-loop environment

To verify that policy deployment combined with the control stack is working
properly a ROS-mujoco bridge can be used to test the imported checkpoint on a
single robot:

```bash
ros2 launch policy_deployment record_policy_run_in_sim.launch.py
```

## Contributing

For contributing, make sure to install pre-commit hooks:

```bash
pre-commit install
```

## Help

For issues regarding controlling the robot, refer to the [RobCo ROS2 documentation](https://docs.robco.de/robco_ros2.html).

For further issues or questions, reach out to the authors directly.

## Authors

- [Loukas Kordos](mailto:loukas.kordos@tum.de)
- [Simon Pietsch](mailto:simon.pietsch@tum.de)
- [Veit Gemmer](mailto:veit.gemmer@tum.de)