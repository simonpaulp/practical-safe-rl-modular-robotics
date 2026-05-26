import os
from datetime import datetime
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchContext
from launch.actions import Shutdown, ExecuteProcess, DeclareLaunchArgument, OpaqueFunction, LogInfo
from launch_ros.actions import Node


def launch_setup(context: LaunchContext):
    test_type = context.launch_configurations['test_type']

    common_config = os.path.join(
        get_package_share_directory('signal_publisher'),
        'bringup',
        'config',
        'common.yaml',
    )

    profile_config = os.path.join(
        get_package_share_directory('signal_publisher'),
        'bringup',
        'config',
        f'{test_type}_test.yaml',
    )

    # determine workspace root using colcon environment variables
    install_dir = os.environ.get('COLCON_PREFIX_PATH', '').split(os.pathsep)[0]
    workspace_root = os.path.dirname(install_dir) if install_dir else os.path.expanduser('~')

    timestamp = datetime.now().strftime('%Y_%m_%d-%H_%M_%S')
    bag_dir = os.path.join(workspace_root, 'bag_files', f'{test_type}_test_{timestamp}')
    bag_record = ExecuteProcess(
        # manually adding all possible topics for recording
        cmd=['ros2', 'bag', 'record', '-o', bag_dir, '--topics', '/target_joint', '/baseline_controller/joint_trajectory'],
        output='screen'
    )

    log_msg = LogInfo(
        msg="Topics to be recorded must be added manually in the launch script."
    )

    node = Node(
        package='signal_publisher',
        executable='signal_publisher',
        name='signal_publisher',
        parameters=[common_config, profile_config],
        output='screen',
        on_exit=Shutdown(),
    )

    return [log_msg, bag_record, node]


def generate_launch_description() -> LaunchDescription:
    test_type_arg = DeclareLaunchArgument(
        'test_type',
        default_value='sine',
        choices=['sine', 'step'],
        description='Type of signal profile test to run.'
    )

    bag_dir_arg = DeclareLaunchArgument(
        'bag_dir',
        default_value='',
        description='Absolute path to the destination directory for the ROS2 bag'
    )

    return LaunchDescription([
        test_type_arg,
        bag_dir_arg,
        OpaqueFunction(function=launch_setup),
    ])