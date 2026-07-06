import os
import numpy as np
import matplotlib.pyplot as plt

import rosbag2_py
from rosidl_runtime_py.utilities import get_message
from rclpy.serialization import deserialize_message


class ReachPerformancePlotter:
    """A class to evaluate and visualize the performance of a reach policy from
    an MCAP bag."""

    def __init__(self, path_to_bagfile: str, target_tcp_pose: list[float]) -> None:
        if not os.path.exists(path_to_bagfile):
            raise FileNotFoundError(f"Bag file not found at {path_to_bagfile}")

        self._path_to_bagfile = path_to_bagfile
        self._target_tcp_pose = np.array(target_tcp_pose[:3])
        self._topic_name = "/current_pose"

    def visualize(self, title: str, output_path: str) -> None:
        timestamps, tcp_positions = self._extract_tcp_pose_over_time()
        l2_distances = self._calculate_l2_distance(tcp_positions)

        plt.figure(figsize=(10, 6))
        plt.plot(
            timestamps,
            l2_distances,
            label="Current to Target Distance",
            color="blue",
            linewidth=2,
        )
        plt.axhline(
            y=0.0, color="r", linestyle="--", alpha=0.5, label="Target reached (0.0m)"
        )

        plt.title(title)
        plt.xlabel("Time (seconds from start)")
        plt.ylabel("Euclidean Distance (meters)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        # Save output
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"saved plot to {output_path}")

    def _extract_tcp_pose_over_time(self) -> tuple[np.ndarray, np.ndarray]:
        reader = rosbag2_py.SequentialReader()

        # configure reader
        storage_options = rosbag2_py.StorageOptions(
            uri=self._path_to_bagfile, storage_id="mcap"
        )
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        )

        reader.open(storage_options, converter_options)

        topic_types = reader.get_all_topics_and_types()
        type_map = {topic.name: topic.type for topic in topic_types}

        if self._topic_name not in type_map:
            return np.array([]), np.array([])

        msg_type_str = type_map[self._topic_name]
        msg_type = get_message(msg_type_str)

        timestamps = []
        positions = []

        while reader.has_next():
            topic, data, t = reader.read_next()
            if topic == self._topic_name:
                msg = deserialize_message(data, msg_type)

                # Extract time from header if available, fallback to storage timestamp t
                if hasattr(msg, "header"):
                    msg_time = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)
                else:
                    msg_time = t * 1e-9

                timestamps.append(msg_time)
                positions.append(
                    [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
                )

        if not timestamps:
            return np.array([]), np.array([])

        # let timestamps start at 0.0s
        np_timestamps = np.array(timestamps)
        np_timestamps -= np_timestamps[0]

        return np_timestamps, np.array(positions)

    def _calculate_l2_distance(self, pose_over_time: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pose_over_time - self._target_tcp_pose, axis=1)
