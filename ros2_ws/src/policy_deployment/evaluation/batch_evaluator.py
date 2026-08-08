import os
from collections.abc import Callable

from batch_plotter import BatchPlotter
from config import SEEDS
from reach_kpi_calculator import ReachKpiCalculator
from rosbag_pose_reader import RosbagPoseReader

TCP_POSE_TOPIC_NAME = "/current_pose"


def resolve_same_variant(robot_variant: str) -> str:
    """return the sim-side variant to compare against, matching the robot
    variant one-to-one; used for the policy-type comparison, where each
    robot run has a corresponding sim run of the same variant"""
    return robot_variant


def make_fixed_sim_variant_resolver(fixed_sim_variant: str) -> Callable[[str], str]:
    """build a resolver that always returns `fixed_sim_variant` regardless
    of the robot variant; used for the controller-gain comparison, where
    every robot variant (less_stiff/both/more_stiff) is compared against
    the same sim/both run, since only the robot's controller gains change"""

    def resolver(robot_variant: str) -> str:
        return fixed_sim_variant

    return resolver


class BatchEvaluator:
    """evaluate time to goal, approach time, and sim-to-real gap across
    multiple seeds and robot-side variants (e.g. policy types or
    controller-gain settings), each compared against a sim run resolved by
    `sim_variant_resolver`"""

    def __init__(
        self,
        base_dir: str,
        target_tcp_pose: list[float],
        robot_variants: list[str],
        sim_variant_resolver: Callable[[str], str] = resolve_same_variant,
    ) -> None:
        self._base_dir = base_dir
        self._robot_variants = robot_variants
        self._sim_variant_resolver = sim_variant_resolver
        self._kpi_calculator = ReachKpiCalculator(target_tcp_pose)
        self._plotter = BatchPlotter()

    def evaluate(self, gap_output_path: str, time_metrics_output_path: str) -> None:
        """run the batch evaluation for all seeds and robot variants and
        generate both aggregated plots at the given output paths"""
        gaps = {variant: {} for variant in self._robot_variants}
        time_to_goal_data = {
            variant: {"sim": {}, "real": {}} for variant in self._robot_variants
        }
        approach_time_data = {
            variant: {"sim": {}, "real": {}} for variant in self._robot_variants
        }

        for robot_variant in self._robot_variants:
            for seed in SEEDS:
                metrics = self._calculate_metrics_for_run(seed, robot_variant)
                if metrics is not None:
                    gaps[robot_variant][seed] = metrics["gap"]
                    time_to_goal_data[robot_variant]["sim"][seed] = metrics[
                        "sim_time_to_goal"
                    ]
                    time_to_goal_data[robot_variant]["real"][seed] = metrics[
                        "real_time_to_goal"
                    ]
                    approach_time_data[robot_variant]["sim"][seed] = metrics[
                        "sim_approach_time"
                    ]
                    approach_time_data[robot_variant]["real"][seed] = metrics[
                        "real_approach_time"
                    ]

        self._plotter.plot_combined_time_metrics(
            time_to_goal_data,
            approach_time_data,
            time_metrics_output_path,
        )
        self._plotter.plot_gap_lines(gaps, gap_output_path)

    def _calculate_metrics_for_run(self, seed: int, robot_variant: str) -> dict | None:
        """calculate time to goal, approach time, and gap for a specific
        seed and robot variant, compared against the sim variant resolved
        for it"""
        sim_variant = self._sim_variant_resolver(robot_variant)
        sim_path = os.path.join(
            self._base_dir,
            f"seed_{seed}",
            "sim",
            sim_variant,
            "reach_policy_run_sim_0.mcap",
        )
        real_path = os.path.join(
            self._base_dir,
            f"seed_{seed}",
            "robot",
            robot_variant,
            "reach_policy_run_0.mcap",
        )

        if not os.path.exists(sim_path) or not os.path.exists(real_path):
            print(
                f"warning: missing data for seed {seed}, robot variant {robot_variant}"
            )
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
            print(
                f"warning: empty topic data for seed {seed}, robot variant {robot_variant}"
            )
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
                f"warning: skipping seed {seed} of robot variant '{robot_variant}' "
                f"since it could not be evaluated: {e}"
            )
            return None
