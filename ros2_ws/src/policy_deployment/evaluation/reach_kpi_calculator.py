import numpy as np

FINAL_POSE_REACHED_EPSILON_IN_M = 1e-2
SETTLING_REGION_EPSILON_IN_M = 5e-2
LEAD_TIME_S = 0.1
TIME_IN_FINAL_POSE_UNTIL_COUNTS_AS_REACHED_IN_S = 0.1


class ReachKpiCalculator:
    """Calculates reach-policy KPIs (time to goal, settling time, mean
    squared gap between two runs) from raw, uncropped TCP pose recordings
    relative to a fixed target pose."""

    def __init__(self, target_tcp_pose: list[float]) -> None:
        self._target_tcp_pose = np.array(target_tcp_pose[:3])

    def calculate(self, timestamps: np.ndarray, positions: np.ndarray) -> dict:
        """Crop the raw recording to its functional start/end and return a
        dict of KPIs plus the cropped data needed for plotting:
        - timestamps: cropped timestamps, t=0 at lead_time before movement starts
        - positions: cropped positions, aligned with timestamps
        - l2_distances: L2 distance to target over the cropped timestamps
        - time_to_goal: time from movement start until target is reached
        - settling_time: time spent settling into the target region
        - own_end_time: time (in the cropped timeline) the target was reached,
          used to compute a shared window when comparing multiple runs
        """
        cropped_timestamps, cropped_positions = self._crop_to_functional_start(
            timestamps, positions
        )
        end_index = self._find_functional_end_index(
            cropped_timestamps, cropped_positions
        )
        own_end_time = cropped_timestamps[end_index]
        settling_time = self._calculate_settling_time(
            cropped_timestamps, cropped_positions, end_index
        )

        return {
            "timestamps": cropped_timestamps,
            "positions": cropped_positions,
            "l2_distances": self._calculate_l2_distance(cropped_positions),
            "time_to_goal": own_end_time - LEAD_TIME_S,
            "settling_time": settling_time,
            "own_end_time": own_end_time,
        }

    def crop_to_common_window(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        common_end_time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Crop already start-cropped data to a shared end time, so that two
        runs with different functional end times can be compared over the
        same window (the window of the slower/longer run).

        Returns (timestamps, positions, l2_distances) for the shared window.
        Raises ValueError if this recording doesn't extend far enough to
        cover common_end_time.
        """
        if timestamps[-1] < common_end_time:
            raise ValueError(
                f"recording ends at t={timestamps[-1]:.3f}s, which is before "
                f"the shared functional end time t={common_end_time:.3f}s"
            )

        end_index = int(np.searchsorted(timestamps, common_end_time, side="right"))
        window_timestamps = timestamps[:end_index]
        window_positions = positions[:end_index]
        return (
            window_timestamps,
            window_positions,
            self._calculate_l2_distance(window_positions),
        )

    def calculate_mean_squared_gap(
        self,
        timestamps_a: np.ndarray,
        values_a: np.ndarray,
        timestamps_b: np.ndarray,
        values_b: np.ndarray,
    ) -> float:
        """Calculate the mean squared difference between two curves over
        their overlapping time range. Both curves are linearly interpolated
        onto a shared time grid before subtracting, since they may not
        share sample timestamps.
        """
        t_start = max(timestamps_a[0], timestamps_b[0])
        t_end = min(timestamps_a[-1], timestamps_b[-1])
        if t_end <= t_start:
            raise ValueError(
                "no overlapping time range between curves; cannot calculate gap"
            )

        common_timestamps = np.union1d(
            timestamps_a[(timestamps_a >= t_start) & (timestamps_a <= t_end)],
            timestamps_b[(timestamps_b >= t_start) & (timestamps_b <= t_end)],
        )
        interp_a = np.interp(common_timestamps, timestamps_a, values_a)
        interp_b = np.interp(common_timestamps, timestamps_b, values_b)
        squared_gap = np.square(interp_a - interp_b)
        return float(np.mean(squared_gap))

    def _find_functional_start_index(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        eps: float = FINAL_POSE_REACHED_EPSILON_IN_M,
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
        eps: float = FINAL_POSE_REACHED_EPSILON_IN_M,
        stays_below_time: float = TIME_IN_FINAL_POSE_UNTIL_COUNTS_AS_REACHED_IN_S,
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

    def _find_first_within_eps_index(
        self,
        positions: np.ndarray,
        eps: float = SETTLING_REGION_EPSILON_IN_M,
    ) -> int:
        """Return the index of the first sample where the L2 distance to the
        target pose drops below eps, regardless of whether it stays there.

        Raises ValueError if the distance never drops below eps.
        """
        l2_distances = self._calculate_l2_distance(positions)
        within_eps_indices = np.flatnonzero(l2_distances < eps)
        if within_eps_indices.size == 0:
            raise ValueError(
                "L2 distance to target never drops below eps; "
                "cannot determine settling time"
            )
        return int(within_eps_indices[0])

    def _calculate_settling_time(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        functional_end_index: int,
        approach_eps: float = SETTLING_REGION_EPSILON_IN_M,
    ) -> float:
        """Calculate the settling time: the time between the first sample
        where the L2 distance to the target drops below approach_eps, and
        the start of the final stable run (functional end) that stays below
        the (tighter) functional-end eps.
        """
        first_within_eps_index = self._find_first_within_eps_index(
            positions, approach_eps
        )
        return timestamps[functional_end_index] - timestamps[first_within_eps_index]

    def _crop_to_functional_start(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        eps: float = FINAL_POSE_REACHED_EPSILON_IN_M,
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
