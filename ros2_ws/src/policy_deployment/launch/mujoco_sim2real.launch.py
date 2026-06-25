#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction

PACKAGE_NAME = "policy_deployment"
T1_REPOSITORY_NAME = "practical-safe-rl-modular-robotics_ss26_t1"

JOINT_NAMES = [
    "joint0_joint",
    "joint1_joint",
    "joint2_joint",
    "joint3_joint",
    "joint4_joint",
    "joint5_joint",
]


def get_ros2_workspace_dir() -> Path:
    package_prefix = Path(get_package_prefix(PACKAGE_NAME)).resolve()

    if package_prefix.name == "install":
        return package_prefix.parent

    if package_prefix.parent.name == "install":
        return package_prefix.parent.parent

    raise RuntimeError(f"Could not infer ros2_ws from package prefix: {package_prefix}")


def generate_launch_description() -> LaunchDescription:
    ros2_workspace_dir = get_ros2_workspace_dir()

    t1_repository_dir = ros2_workspace_dir / "src" / T1_REPOSITORY_NAME

    sim2real_robco_dir = ros2_workspace_dir.parent / "sim2real-robco"

    robco_sim_bridge_dir = t1_repository_dir / "ros2_packages" / "robco_sim_bridge"

    ros_bridge_path = robco_sim_bridge_dir / "ros_bridge.py"
    sim_server_path = robco_sim_bridge_dir / "sim_server.py"

    mujoco_xml_path = (
        sim2real_robco_dir
        / "converted_xacro_files"
        / "real_robot"
        / "robco_reach_scene.xml"
    )

    ros_bridge = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "python",
            str(ros_bridge_path),
            "--state-topic",
            "/joint_states",
            "--command-topic",
            "/target_joint",
            "--joint-names",
            *JOINT_NAMES,
        ],
        cwd=str(sim2real_robco_dir),
        output="screen",
    )

    sim_server = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "python",
            str(sim_server_path),
            "--viewer",
            "--control-mode",
            "actuator",
            "--xml",
            str(mujoco_xml_path),
        ],
        cwd=str(sim2real_robco_dir),
        output="screen",
    )

    policy_wrapper = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "ros2",
            "run",
            PACKAGE_NAME,
            "policy_wrapper.py",
        ],
        cwd=str(sim2real_robco_dir),
        output="screen",
    )

    return LaunchDescription(
        [
            ros_bridge,
            TimerAction(
                period=1.0,
                actions=[sim_server],
            ),
            TimerAction(
                period=4.0,
                actions=[policy_wrapper],
            ),
        ]
    )
