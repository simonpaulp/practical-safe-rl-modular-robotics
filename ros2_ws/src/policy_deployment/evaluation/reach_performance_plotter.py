import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import rosbag2_py
from prettytable import PrettyTable
from rosidl_runtime_py.utilities import get_message
from rclpy.serialization import deserialize_message

Z_MOVEMENT_EPSILON_IN_M = 1e-2
LEAD_TIME_S = 0.1
STAYS_BELOW_TIME_IN_S = 0.1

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
        sim_bagfile: tuple[str, str],
        real_bagfile: tuple[str, str],
        target_tcp_pose: list[float],
        velocity_smoothing_window_ms: float = 250.0,
    ) -> None:
        for path, _ in (sim_bagfile, real_bagfile):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Bag file not found at {path}")
        if velocity_smoothing_window_ms < 0:
            raise ValueError("velocity_smoothing_window_ms must be >= 0")
        self._sim_bagfile = sim_bagfile
        self._real_bagfile = real_bagfile
        self._target_tcp_pose = np.array(target_tcp_pose[:3])
        self._topic_name = "/current_pose"
        self._velocity_smoothing_window_ms = velocity_smoothing_window_ms

    def evaluate(self, output_path: str) -> None:
        fig, (ax_dist, ax_vel) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

        # First pass: crop each bag to its own functional start, and find its
        # own functional end (used for the per-bag "time to goal" metric).
        cropped_data = {}
        for role, (path, label) in (
            ("sim", self._sim_bagfile),
            ("real", self._real_bagfile),
        ):
            timestamps, tcp_positions = self._extract_tcp_pose_over_time(path)
            if timestamps.size == 0:
                print(f"warning: no data extracted for '{label}' ({path}), skipping")
                continue

            cropped_timestamps, cropped_positions = self._crop_to_functional_start(
                timestamps, tcp_positions
            )
            end_index = self._find_functional_end_index(
                cropped_timestamps, cropped_positions
            )
            own_end_time = cropped_timestamps[end_index]

            cropped_data[role] = {
                "label": label,
                "timestamps": cropped_timestamps,
                "positions": cropped_positions,
                "time_to_goal": own_end_time - LEAD_TIME_S,
                "own_end_time": own_end_time,
            }

        if not cropped_data:
            print("warning: no data extracted for either bag, nothing to plot")
            plt.close(fig)
            return

        # Second pass: crop both bags to the same window, ending at whichever
        # bag took longer to reach the target. This keeps sim and real
        # directly comparable in the plot and in the gap integration below.
        common_end_time = max(d["own_end_time"] for d in cropped_data.values())

        results = {}
        for role, data in cropped_data.items():
            window_timestamps, window_positions = self._crop_to_common_end(
                data["timestamps"], data["positions"], common_end_time
            )

            l2_distances = self._calculate_l2_distance(window_positions)
            ax_dist.plot(
                window_timestamps, l2_distances, label=data["label"], linewidth=2
            )

            vel_timestamps, velocities = self._calculate_velocity(
                window_timestamps, window_positions
            )
            velocities = self._smooth(
                velocities, vel_timestamps, self._velocity_smoothing_window_ms
            )
            ax_vel.plot(vel_timestamps, velocities, label=data["label"], linewidth=2)

            results[role] = {
                "label": data["label"],
                "timestamps": window_timestamps,
                "l2_distances": l2_distances,
                "time_to_goal": data["time_to_goal"],
            }

        ax_dist.set_xlim(0, common_end_time)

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

        self._print_summary_table(results)

    def _print_summary_table(self, results: dict) -> None:
        integrated_gap = None
        if "sim" in results and "real" in results:
            integrated_gap = self._integrate_curve_gap(
                results["sim"]["timestamps"],
                results["sim"]["l2_distances"],
                results["real"]["timestamps"],
                results["real"]["l2_distances"],
            )

        table = PrettyTable()
        table.field_names = ["Bag", "Time to Goal [s]", "Integrated Gap [m*s]"]
        gap_printed = False
        for role in ("sim", "real"):
            if role not in results:
                continue
            r = results[role]
            if not gap_printed and integrated_gap is not None:
                gap_str = f"{integrated_gap:.4f}"
                gap_printed = True
            else:
                gap_str = ""
            table.add_row([r["label"], f"{r['time_to_goal']:.3f}", gap_str])
        print(table)

    def _integrate_curve_gap(
        self,
        timestamps_a: np.ndarray,
        values_a: np.ndarray,
        timestamps_b: np.ndarray,
        values_b: np.ndarray,
    ) -> float:
        """Integrate the absolute gap between two curves over their
        overlapping time range using trapezoidal integration. Both curves
        are linearly interpolated onto a shared time grid before
        subtracting, since they may not share sample timestamps.
        """
        t_start = max(timestamps_a[0], timestamps_b[0])
        t_end = min(timestamps_a[-1], timestamps_b[-1])
        if t_end <= t_start:
            raise ValueError(
                "no overlapping time range between curves; cannot integrate gap"
            )

        common_timestamps = np.union1d(
            timestamps_a[(timestamps_a >= t_start) & (timestamps_a <= t_end)],
            timestamps_b[(timestamps_b >= t_start) & (timestamps_b <= t_end)],
        )
        interp_a = np.interp(common_timestamps, timestamps_a, values_a)
        interp_b = np.interp(common_timestamps, timestamps_b, values_b)
        gap = np.abs(interp_a - interp_b)
        return float(np.trapezoid(gap, common_timestamps))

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
        eps: float = Z_MOVEMENT_EPSILON_IN_M,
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

    def _find_functional_end_index(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        eps: float = Z_MOVEMENT_EPSILON_IN_M,
        stays_below_time: float = STAYS_BELOW_TIME_IN_S,
    ) -> int:
        """Return the index of the first sample where the L2 distance to the
        target pose drops below eps and stays below eps for at least
        `stays_below_time` seconds, to avoid triggering on a single noisy
        sample passing near the target.

        Raises ValueError if no such window exists.
        """
        l2_distances = self._calculate_l2_distance(positions)
        within_eps = l2_distances < eps

        # find contiguous True runs
        diff = np.diff(within_eps.astype(int))
        run_starts = np.flatnonzero(diff == 1) + 1
        if within_eps[0]:
            run_starts = np.concatenate(([0], run_starts))
        run_ends = np.flatnonzero(diff == -1)
        if within_eps[-1]:
            run_ends = np.concatenate((run_ends, [len(within_eps) - 1]))

        for start, end in zip(run_starts, run_ends):
            if timestamps[end] - timestamps[start] >= stays_below_time:
                return int(start)

        raise ValueError(
            "L2 distance to target never stays below eps for stays_below_time; "
            "cannot determine functional end"
        )

    def _crop_to_functional_start(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        eps: float = Z_MOVEMENT_EPSILON_IN_M,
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

    def _crop_to_common_end(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        common_end_time: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Crop already start-cropped data to a shared end time, so that two
        bags with different functional end times can be plotted and compared
        over the same window (the window of the slower/longer bag).

        Raises ValueError if this bag's recording doesn't extend far enough
        to cover common_end_time.
        """
        if timestamps[-1] < common_end_time:
            raise ValueError(
                f"bag data ends at t={timestamps[-1]:.3f}s, which is before "
                f"the shared functional end time t={common_end_time:.3f}s"
            )

        end_index = int(np.searchsorted(timestamps, common_end_time, side="right"))
        return timestamps[:end_index], positions[:end_index]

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
