import os
from datetime import datetime
from launch import LaunchDescription, LaunchContext
from launch.actions import (
    ExecuteProcess,
    OpaqueFunction,
    LogInfo,
    TimerAction,
)
from launch_ros.actions import Node

TARGET_POSE_TOPIC = "/target_pose"
TARGET_POSE_PUBLISH_HZ = 10.0
TARGET_X = 0.35
TARGET_Y = -0.28
TARGET_Z = 0.70
TARGET_POSE_MESSAGE = (
    "{"
    "header: {frame_id: world}, "
    "pose: {"
    f"position: {{x: {TARGET_X}, y: {TARGET_Y}, z: {TARGET_Z}}}, "
    "orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}"
    "}"
    "}"
)


def sanitize_float(value: float, decimals: int = 2) -> str:
    formatted = f"{round(value, decimals):.{decimals}f}"
    formatted = formatted.replace("-", "neg")
    formatted = formatted.replace(".", "p")
    return formatted


def launch_setup(context: LaunchContext):
    install_dir = os.environ.get("COLCON_PREFIX_PATH", "").split(os.pathsep)[0]
    workspace_root = (
        os.path.dirname(install_dir) if install_dir else os.path.expanduser("~")
    )
    timestamp = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    pos_str = (
        f"x{sanitize_float(TARGET_X)}_"
        f"y{sanitize_float(TARGET_Y)}_"
        f"z{sanitize_float(TARGET_Z)}"
    )
    bag_dir = os.path.join(
        workspace_root, "bag_files", f"policy_run_{pos_str}_{timestamp}"
    )
    bag_record = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "record",
            "-o",
            bag_dir,
            "--topics",
            "/current_pose",
        ],
        output="screen",
    )
    user_info_log_msg = LogInfo(
        msg="Topics to be recorded must be added manually in the launch script."
    )
    policy_wrapper_node = Node(
        package="policy_deployment",
        executable="policy_wrapper.py",
        name="policy_wrapper",
        output="screen",
    )
    target_pose_publisher = ExecuteProcess(
        cmd=[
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
        output="screen",
    )
    delayed_policy_wrapper = TimerAction(
        period=2.0,
        actions=[policy_wrapper_node],
    )
    return [
        user_info_log_msg,
        bag_record,
        target_pose_publisher,
        delayed_policy_wrapper,
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([OpaqueFunction(function=launch_setup)])
