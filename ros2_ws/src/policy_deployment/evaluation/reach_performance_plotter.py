import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import rosbag2_py
from rosidl_runtime_py.utilities import get_message
from rclpy.serialization import deserialize_message

Z_MOVEMENT_EPSILON = 1e-3
LEAD_TIME_S = 0.1

mpl.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 24,
    }
)


class ReachSimVsRealEvaluator:
    """A class to visualize the difference between a simulated and a real
    reach policy run, recorded in ROS bags, using LaTeX font formatting."""

    def __init__(
        self,
        robot_bag_filepath: tuple[str, str],
        sim_bag_filepath: tuple[str, str],
        target_tcp_pose: list[float],
        velocity_smoothing_window_ms: float = 250.0,
    ) -> None:
        for path, _ in (robot_bag_filepath, sim_bag_filepath):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Bag file not found at {path}")
        if velocity_smoothing_window_ms < 0:
            raise ValueError("velocity_smoothing_window_ms must be >= 0")
        self._robot_bag_filepath = robot_bag_filepath
        self._sim_bag_filepath = sim_bag_filepath
        self._target_tcp_pose = np.array(target_tcp_pose[:3])
        self._topic_name = "/current_pose"
        self._velocity_smoothing_window_ms = velocity_smoothing_window_ms

    def evaluate(self, output_path: str) -> None:
        fig, (ax_dist, ax_vel) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

        for path, label in (self._robot_bag_filepath, self._sim_bag_filepath):
            timestamps, tcp_positions = self._extract_tcp_pose_over_time(path)
            if timestamps.size == 0:
                print(f"warning: no data extracted for '{label}' ({path}), skipping")
                continue
            timestamps, tcp_positions = self._crop_to_functional_start(
                timestamps, tcp_positions
            )

            l2_distances = self._calculate_l2_distance(tcp_positions)
            ax_dist.plot(timestamps, l2_distances, label=label, linewidth=2)

            vel_timestamps, velocities = self._calculate_velocity(
                timestamps, tcp_positions
            )
            velocities = self._smooth(
                velocities, vel_timestamps, self._velocity_smoothing_window_ms
            )
            ax_vel.plot(vel_timestamps, velocities, label=label, linewidth=2)

        ax_dist.set_xlim(0, 3)
        ax_dist.set_ylabel(r"distance [m]")
        ax_dist.tick_params(axis="both")
        ax_dist.grid(True, linestyle="--", alpha=0.6)
        ax_dist.legend()

        ax_vel.set_xlabel(r"$t$ [s]")
        ax_vel.set_ylabel(r"velocity [m/s]")
        ax_vel.tick_params(axis="both")
        ax_vel.grid(True, linestyle="--", alpha=0.6)

        plt.setp(ax_dist.get_xticklabels(), visible=False)
        fig.align_ylabels([ax_dist, ax_vel])

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved plot to {output_path}")

    def _extract_tcp_pose_over_time(
        self, path_to_bagfile: str
    ) -> tuple[np.ndarray, np.ndarray]:
        reader = rosbag2_py.SequentialReader()
        # configure reader
        storage_options = rosbag2_py.StorageOptions(
            uri=path_to_bagfile, storage_id="mcap"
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

                # extract time from header if available, fallback to storage timestamp t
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

    def _find_functional_start_index(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        eps: float = Z_MOVEMENT_EPSILON,
    ) -> int:
        """Return the index of the first sample where the z coordinate has
        moved by more than eps relative to the first recorded sample.

        Raises ValueError if the z coordinate never moves beyond eps.
        """
        reference_z = positions[0, 2]
        z = positions[:, 2]
        moved = np.abs(z - reference_z) > eps
        moved_indices = np.flatnonzero(moved)
        if moved_indices.size == 0:
            raise ValueError(
                "z coordinate never deviates by more than eps; "
                "cannot determine functional start"
            )
        return int(moved_indices[0])

    def _crop_to_functional_start(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        eps: float = Z_MOVEMENT_EPSILON,
        lead_time: float = LEAD_TIME_S,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Crop the data so it starts `lead_time` seconds before the
        functional start (first z movement beyond eps). The crop point
        becomes t=0; the functional start then appears at t=lead_time.
        """
        start_index = self._find_functional_start_index(timestamps, positions, eps)
        start_time = timestamps[start_index]
        crop_time = start_time - lead_time

        crop_index = int(np.searchsorted(timestamps, crop_time, side="left"))
        crop_index = max(crop_index, 0)

        cropped_timestamps = timestamps[crop_index:] - timestamps[crop_index]
        cropped_positions = positions[crop_index:]
        return cropped_timestamps, cropped_positions

    def _calculate_l2_distance(self, pose_over_time: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pose_over_time - self._target_tcp_pose, axis=1)

    def _calculate_velocity(
        self, timestamps: np.ndarray, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate speed (scalar velocity magnitude) between consecutive
        samples. Returns timestamps of length n-1 (trailing edge of each
        interval) alongside the corresponding speed values.
        """
        dt = np.diff(timestamps)
        dpos = np.diff(positions, axis=0)
        speed = np.linalg.norm(dpos, axis=1) / dt
        return timestamps[1:], speed

    def _smooth(
        self, values: np.ndarray, timestamps: np.ndarray, window_ms: float
    ) -> np.ndarray:
        """Apply a centered moving average. window_ms is converted to a
        sample count based on this series' average sampling interval, so
        the smoothing corresponds to the same time span across series with
        different sampling rates. window_ms=0 returns the input unchanged.
        """
        if window_ms <= 0 or values.size < 2:
            return values

        avg_dt = np.mean(np.diff(timestamps))
        window_samples = int(round((window_ms / 1000.0) / avg_dt))
        window_samples = max(window_samples, 1)

        if window_samples <= 1:
            return values

        kernel = np.ones(window_samples) / window_samples
        return np.convolve(values, kernel, mode="same")
