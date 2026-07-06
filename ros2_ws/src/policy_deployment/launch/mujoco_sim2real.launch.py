#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

PACKAGE_NAME = "policy_deployment"
ROBCO_SIM_BRIDGE_PACKAGE_NAME = "robco_sim_bridge"
ROBOT_CONTROLLER_PACKAGE_NAME = "robot_controller"
T1_REPOSITORY_NAME = "practical-safe-rl-modular-robotics_ss26_t1"

JOINT_STATE_TOPIC = "/joint_states"
TCP_POSE_TOPIC = "/current_pose"
TARGET_POSE_TOPIC = "/target_pose"
ACTION_TOPIC = "/target_joint"

BRIDGE_HOST = "127.0.0.1"
SIM_HOST = "127.0.0.1"
SIM_STATE_PORT = "57570"
SIM_COMMAND_PORT = "57571"

TARGET_POSE_PUBLISH_HZ = 10.0
TARGET_POSE_MESSAGE = (
    "{"
    "header: {frame_id: world}, "
    "pose: {"
    "position: {x: 0.35, y: -0.28, z: 0.7}, "
    "orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}"
    "}"
    "}"
)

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


def get_source_package_dir(ros2_workspace_dir: Path, package_name: str) -> Path:
    candidates = [
        ros2_workspace_dir / "src" / package_name,
        ros2_workspace_dir
        / "src"
        / T1_REPOSITORY_NAME
        / "ros2_packages"
        / package_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise RuntimeError(
        f"Could not find source checkout for package {package_name!r}. "
        f"Checked: {candidates}"
    )


def is_position_mode_condition() -> IfCondition:
    return IfCondition(
        PythonExpression(["'", LaunchConfiguration("sim_control_mode"), "' == 'position'"])
    )


def is_crisp_mode_condition() -> IfCondition:
    return IfCondition(
        PythonExpression(["'", LaunchConfiguration("sim_control_mode"), "' == 'crisp'"])
    )


def generate_launch_description() -> LaunchDescription:
    ros2_workspace_dir = get_ros2_workspace_dir()

    t1_repository_dir = ros2_workspace_dir / "src" / T1_REPOSITORY_NAME
    sim2real_robco_dir = ros2_workspace_dir.parent / "sim2real-robco"

    robco_sim_bridge_dir = get_source_package_dir(
        ros2_workspace_dir,
        ROBCO_SIM_BRIDGE_PACKAGE_NAME,
    )

    ros_bridge_path = robco_sim_bridge_dir / "ros_bridge.py"
    sim_server_path = robco_sim_bridge_dir / "sim_server.py"

    mujoco_xml_path = (
        sim2real_robco_dir
        / "converted_xacro_files"
        / "real_robot"
        / "robco_reach_scene.xml"
    )

    bridge_host = LaunchConfiguration("bridge_host")
    sim_host = LaunchConfiguration("sim_host")
    sim_state_port = LaunchConfiguration("sim_state_port")
    sim_command_port = LaunchConfiguration("sim_command_port")

    position_mode = is_position_mode_condition()
    crisp_mode = is_crisp_mode_condition()

    declare_sim_control_mode = DeclareLaunchArgument(
        "sim_control_mode",
        default_value="position",
        description="Simulation control mode. Use 'position' or 'crisp'.",
    )

    declare_bridge_host = DeclareLaunchArgument(
        "bridge_host",
        default_value=BRIDGE_HOST,
    )
    declare_sim_host = DeclareLaunchArgument(
        "sim_host",
        default_value=SIM_HOST,
    )
    declare_sim_state_port = DeclareLaunchArgument(
        "sim_state_port",
        default_value=SIM_STATE_PORT,
    )
    declare_sim_command_port = DeclareLaunchArgument(
        "sim_command_port",
        default_value=SIM_COMMAND_PORT,
    )

    ros_bridge = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "python",
            str(ros_bridge_path),
            "--state-topic",
            JOINT_STATE_TOPIC,
            "--tcp-position-topic",
            TCP_POSE_TOPIC,
            "--target-position-topic",
            TARGET_POSE_TOPIC,
            "--command-topic",
            ACTION_TOPIC,
            "--bridge-host",
            bridge_host,
            "--sim-host",
            sim_host,
            "--sim-state-port",
            sim_state_port,
            "--sim-command-port",
            sim_command_port,
            "--joint-names",
            *JOINT_NAMES,
        ],
        cwd=str(sim2real_robco_dir),
        output="screen",
        condition=position_mode,
    )

    sim_server_position = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "python",
            str(sim_server_path),
            "--viewer",
            "--control-mode",
            "position",
            "--xml",
            str(mujoco_xml_path),
            "--bridge-host",
            bridge_host,
            "--sim-host",
            sim_host,
            "--sim-state-port",
            sim_state_port,
            "--sim-command-port",
            sim_command_port,
        ],
        cwd=str(sim2real_robco_dir),
        output="screen",
        condition=position_mode,
    )

    sim_server_crisp = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "python",
            str(sim_server_path),
            "--viewer",
            "--control-mode",
            "effort",
            "--xml",
            str(mujoco_xml_path),
            "--bridge-host",
            bridge_host,
            "--sim-host",
            sim_host,
            "--sim-state-port",
            sim_state_port,
            "--sim-command-port",
            sim_command_port,
        ],
        cwd=str(sim2real_robco_dir),
        output="screen",
        condition=crisp_mode,
    )

    sim_robot_description_content = ParameterValue(
        Command(
            [
                FindExecutable(name="xacro"),
                " ",
                PathJoinSubstitution(
                    [
                        FindPackageShare(ROBOT_CONTROLLER_PACKAGE_NAME),
                        "description",
                        "robot.urdf.xacro",
                    ]
                ),
                " ",
                "use_mujoco_sim_hardware:=true",
                " ",
                "bridge_host:=",
                bridge_host,
                " ",
                "sim_host:=",
                sim_host,
                " ",
                "sim_state_port:=",
                sim_state_port,
                " ",
                "sim_command_port:=",
                sim_command_port,
            ]
        ),
        value_type=str,
    )

    sim_robot_description = {"robot_description": sim_robot_description_content}

    robot_controllers = PathJoinSubstitution(
        [
            FindPackageShare(ROBOT_CONTROLLER_PACKAGE_NAME),
            "bringup",
            "config",
            "controllers.yaml",
        ]
    )

    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[sim_robot_description, robot_controllers],
        output="both",
        condition=crisp_mode,
    )

    robot_state_pub_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[sim_robot_description],
        condition=crisp_mode,
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster"],
        output="screen",
        condition=crisp_mode,
    )

    pose_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["pose_broadcaster"],
        output="screen",
        condition=crisp_mode,
    )

    twist_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["twist_broadcaster"],
        output="screen",
        condition=crisp_mode,
    )

    crisp_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["crisp_controller"],
        output="screen",
        condition=crisp_mode,
    )

    target_pose_publisher = ExecuteProcess(
        cmd=[
            "uv",
            "run",
            "ros2",
            "topic",
            "pub",
            "--rate",
            str(TARGET_POSE_PUBLISH_HZ),
            "--print",
            "0",
            TARGET_POSE_TOPIC,
            "geometry_msgs/msg/PoseStamped",
            TARGET_POSE_MESSAGE,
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
            declare_sim_control_mode,
            declare_bridge_host,
            declare_sim_host,
            declare_sim_state_port,
            declare_sim_command_port,
            ros_bridge,
            TimerAction(
                period=1.0,
                actions=[
                    sim_server_position,
                    sim_server_crisp,
                ],
            ),
            TimerAction(
                period=2.0,
                actions=[
                    control_node,
                    robot_state_pub_node,
                ],
            ),
            TimerAction(
                period=3.5,
                actions=[
                    joint_state_broadcaster_spawner,
                    pose_broadcaster_spawner,
                    twist_broadcaster_spawner,
                    crisp_controller_spawner,
                ],
            ),
            TimerAction(
                period=4.0,
                actions=[target_pose_publisher],
            ),
            TimerAction(
                period=5.0,
                actions=[policy_wrapper],
            ),
        ]
    )
