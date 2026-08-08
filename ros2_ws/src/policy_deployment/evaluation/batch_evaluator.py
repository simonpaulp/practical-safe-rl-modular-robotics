import os
from reach_kpi_calculator import ReachKpiCalculator
from rosbag_pose_reader import RosbagPoseReader
from batch_plotter import BatchPlotter

POLICY_TYPES = ["neither", "noise_only", "dr_only", "both"]
SEEDS = [1, 2, 3]
TCP_POSE_TOPIC_NAME = "/current_pose"


class BatchEvaluator:
    """evaluate time to goal, approach time, and sim-to-real gap across multiple seeds and policy types"""

    def __init__(self, base_dir: str, target_tcp_pose: list[float]) -> None:
        self._base_dir = base_dir
        self._kpi_calculator = ReachKpiCalculator(target_tcp_pose)
        self._plotter = BatchPlotter()

    def evaluate(self) -> None:
        """run the batch evaluation for all seeds and policies and generate all three aggregated plots"""
        gaps = {policy: {} for policy in POLICY_TYPES}
        time_to_goal_data = {policy: {"sim": {}, "real": {}} for policy in POLICY_TYPES}
        approach_time_data = {
            policy: {"sim": {}, "real": {}} for policy in POLICY_TYPES
        }

        for policy in POLICY_TYPES:
            for seed in SEEDS:
                metrics = self._calculate_metrics_for_run(seed, policy)
                if metrics is not None:
                    gaps[policy][seed] = metrics["gap"]
                    time_to_goal_data[policy]["sim"][seed] = metrics["sim_time_to_goal"]
                    time_to_goal_data[policy]["real"][seed] = metrics[
                        "real_time_to_goal"
                    ]
                    approach_time_data[policy]["sim"][seed] = metrics[
                        "sim_approach_time"
                    ]
                    approach_time_data[policy]["real"][seed] = metrics[
                        "real_approach_time"
                    ]

        self._plotter.plot_grouped_scatter(
            time_to_goal_data, "Time to Goal [s]", "time_to_goal.pdf"
        )
        self._plotter.plot_grouped_scatter(
            approach_time_data, "Time to Goal Region [s]", "approach_time.pdf"
        )
        self._plotter.plot_gap_lines(gaps, "trajectory_gap.pdf")

    def _calculate_metrics_for_run(self, seed: int, policy: str) -> dict | None:
        """calculate time to goal, approach time, and gap for a specific seed and policy pair"""
        sim_path = os.path.join(
            self._base_dir, f"seed_{seed}", "sim", policy, "reach_policy_run_sim_0.mcap"
        )
        real_path = os.path.join(
            self._base_dir, f"seed_{seed}", "robot", policy, "reach_policy_run_0.mcap"
        )

        if not os.path.exists(sim_path) or not os.path.exists(real_path):
            print(f"warning: missing data for seed {seed}, policy {policy}")
            return None

        sim_reader = RosbagPoseReader(sim_path)
        real_reader = RosbagPoseReader(real_path)

        sim_timestamps, sim_positions = sim_reader.extract_pose_over_time(
            TCP_POSE_TOPIC_NAME
        )
        real_timestamps, real_positions = real_reader.extract_pose_over_time(
            TCP_POSE_TOPIC_NAME
        )

        if sim_timestamps.size == 0 or real_timestamps.size == 0:
            print(f"warning: empty topic data for seed {seed}, policy {policy}")
            return None

        try:
            sim_kpi = self._kpi_calculator.calculate(sim_timestamps, sim_positions)
            real_kpi = self._kpi_calculator.calculate(real_timestamps, real_positions)

            common_end_time = max(sim_kpi["own_end_time"], real_kpi["own_end_time"])

            sim_cropped_timestamps, _, sim_cropped_l2 = (
                self._kpi_calculator.crop_to_common_window(
                    sim_kpi["timestamps"], sim_kpi["positions"], common_end_time
                )
            )

            real_cropped_timestamps, _, real_cropped_l2 = (
                self._kpi_calculator.crop_to_common_window(
                    real_kpi["timestamps"], real_kpi["positions"], common_end_time
                )
            )

            gap = self._kpi_calculator.calculate_mean_squared_gap(
                sim_cropped_timestamps,
                sim_cropped_l2,
                real_cropped_timestamps,
                real_cropped_l2,
            )

            return {
                "gap": gap,
                "sim_time_to_goal": sim_kpi["time_to_goal"],
                "real_time_to_goal": real_kpi["time_to_goal"],
                "sim_approach_time": sim_kpi["approach_time"],
                "real_approach_time": real_kpi["approach_time"],
            }
        except ValueError as e:
            print(
                f"warning: skipping seed {seed} of policy '{policy}' "
                f"since it could not be evaluated: {e}"
            )
            return None
