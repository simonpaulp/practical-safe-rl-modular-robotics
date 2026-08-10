import os
import shutil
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
BAG_FOLDER_NAME = "reach_policy_run"


def clear_existing_bag_dir(context: LaunchContext, bag_dir: str):
    """remove a previous bag directory so rosbag2 can record into the same path again"""
    if os.path.isdir(bag_dir):
        shutil.rmtree(bag_dir)
    return []


def launch_setup(context: LaunchContext):
    install_dir = os.environ.get("COLCON_PREFIX_PATH", "").split(os.pathsep)[0]
    workspace_root = (
        os.path.dirname(install_dir) if install_dir else os.path.expanduser("~")
    )
    readable_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bag_dir = os.path.join(workspace_root, "bags", BAG_FOLDER_NAME)
    custom_data_args = [
        "--custom-data",
        f"target_x={TARGET_X}",
        f"target_y={TARGET_Y}",
        f"target_z={TARGET_Z}",
        f"recorded_at={readable_timestamp}",
    ]
    clear_bag_dir = OpaqueFunction(function=clear_existing_bag_dir, args=[bag_dir])
    user_info_log_msg = LogInfo(
        msg="Topics to be recorded must be added manually in the launch script.\n"
        "Existing bags with identical name will be overwritten."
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
            *custom_data_args,
        ],
        output="screen",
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
        clear_bag_dir,
        bag_record,
        target_pose_publisher,
        delayed_policy_wrapper,
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([OpaqueFunction(function=launch_setup)])
