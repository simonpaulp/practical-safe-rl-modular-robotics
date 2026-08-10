import os

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


class RosbagPoseReader:
    """Reads pose data for a given topic from a ROS bag file (mcap/cdr
    format) and returns it as time-aligned numpy arrays."""

    def __init__(self, path_to_bagfile: str) -> None:
        if not os.path.exists(path_to_bagfile):
            raise FileNotFoundError(f"Bag file not found at {path_to_bagfile}")
        self._path_to_bagfile = path_to_bagfile

    def extract_pose_over_time(self, topic_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Extract (timestamps, positions) for all PoseStamped-like messages
        on `topic_name`. Timestamps are relative, starting at 0.0s.
        Positions is an (N, 3) array of x, y, z coordinates. Returns two
        empty arrays if the topic is not present in the bag or contains no
        messages.
        """
        reader = self._open_reader()

        topic_types = reader.get_all_topics_and_types()
        type_map = {topic.name: topic.type for topic in topic_types}

        if topic_name not in type_map:
            return np.array([]), np.array([])

        msg_type = get_message(type_map[topic_name])

        timestamps = []
        positions = []

        while reader.has_next():
            topic, data, storage_timestamp = reader.read_next()
            if topic != topic_name:
                continue

            msg = deserialize_message(data, msg_type)
            timestamps.append(self._extract_message_time(msg, storage_timestamp))
            positions.append(
                [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
            )

        if not timestamps:
            return np.array([]), np.array([])

        np_timestamps = np.array(timestamps)
        np_timestamps -= np_timestamps[0]

        return np_timestamps, np.array(positions)

    def _open_reader(self) -> rosbag2_py.SequentialReader:
        """open a configured SequentialReader for this bag file"""
        reader = rosbag2_py.SequentialReader()
        storage_options = rosbag2_py.StorageOptions(
            uri=self._path_to_bagfile, storage_id="mcap"
        )
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        )
        reader.open(storage_options, converter_options)
        return reader

    def _extract_message_time(self, msg, storage_timestamp: int) -> float:
        """extract time from the message header if available, otherwise
        fall back to the bag's storage timestamp (nanoseconds)"""
        if hasattr(msg, "header"):
            return msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)
        return storage_timestamp * 1e-9
