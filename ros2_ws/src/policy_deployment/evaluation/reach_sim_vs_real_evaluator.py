from reach_kpi_calculator import ReachKpiCalculator
from reach_plotter import ReachPlotter
from rosbag_pose_reader import RosbagPoseReader

TCP_POSE_TOPIC_NAME = "/current_pose"


class ReachSimVsRealEvaluator:
    """Compares a simulated and a real reach policy run recorded in ROS
    bags: reads TCP pose data from both bags, calculates KPIs, and plots
    the distance-to-target curves side by side."""

    def __init__(
        self,
        sim_bagfile: tuple[str, str],
        robot_bagfile: tuple[str, str],
        target_tcp_pose: list[float],
    ) -> None:
        self._sim_bagfile = sim_bagfile
        self._robot_bagfile = robot_bagfile
        self._kpi_calculator = ReachKpiCalculator(target_tcp_pose)
        self._plotter = ReachPlotter()

    def evaluate(self, output_path: str, x_limit: float | None = None) -> None:
        """run the full sim-vs-real comparison for this pair, write the plot
        to output_path, and print a KPI summary table to stdout. If
        `x_limit` is given, the plot's x-axis is fixed to it instead of this
        pair's own functional end time, allowing callers to align several
        plots to a shared scale"""
        plot_results, mean_squared_gap = self.compute()
        if x_limit is None:
            x_limit = self._determine_own_x_limit(plot_results)
        self.plot(plot_results, mean_squared_gap, output_path, x_limit)

    def _determine_own_x_limit(self, plot_results: dict) -> float | None:
        """return the longest functional end time (own_end_time) across this
        pair's results, so the plot's x-axis isn't stretched by an idle
        post-goal recording tail; returns None if there are no results"""
        if not plot_results:
            return None
        x_limit = max(r["own_end_time"] for r in plot_results.values()) + 0.5
        return x_limit

    def plot(
        self,
        plot_results: dict,
        mean_squared_gap: float | None,
        output_path: str,
        x_limit: float | None = None,
    ) -> None:
        """plot and print the summary table for already-computed results, so
        callers that need to inspect results (e.g. to align x-limits across
        several pairs) don't have to call compute() twice"""
        if not plot_results:
            print("warning: no data extracted for either bag, nothing to plot")
            return

        self._plotter.plot(plot_results, output_path, x_limit)
        self._plotter.print_summary_table(plot_results, mean_squared_gap)

    def compute(self) -> tuple[dict, float | None]:
        """read both bags and calculate KPIs, returning full (uncropped)
        per-bag results for plotting alongside the mean squared gap. The gap
        is calculated on a shared time window internally, but the returned
        plot_results retain each run's full duration so the plot is never
        truncated"""
        kpi_results = self._calculate_kpis_per_bag()
        if not kpi_results:
            return {}, None

        mean_squared_gap = self._calculate_mean_squared_gap(kpi_results)
        return kpi_results, mean_squared_gap

    def _calculate_kpis_per_bag(self) -> dict:
        """read each bag and calculate its KPIs, skipping bags with no data
        for the target topic"""
        kpi_results = {}
        for role, (path, label) in (
            ("real", self._robot_bagfile),
            ("sim", self._sim_bagfile),
        ):
            reader = RosbagPoseReader(path)
            timestamps, positions = reader.extract_pose_over_time(TCP_POSE_TOPIC_NAME)
            if timestamps.size == 0:
                print(f"warning: no data extracted for '{label}' ({path}), skipping")
                continue

            kpi_result = self._kpi_calculator.calculate(timestamps, positions)
            kpi_result["label"] = label
            kpi_results[role] = kpi_result
        return kpi_results

    def _calculate_mean_squared_gap(self, kpi_results: dict) -> float | None:
        """calculate the mean squared gap between sim and real over their
        shared time window, if both are present. This crops internally for
        the calculation only; it does not affect the (uncropped) data used
        for plotting"""
        if "sim" not in kpi_results or "real" not in kpi_results:
            return None

        common_end_time = max(r["own_end_time"] for r in kpi_results.values())
        cropped = self._crop_to_common_window(kpi_results, common_end_time)

        return self._kpi_calculator.calculate_mean_squared_gap(
            cropped["sim"]["timestamps"],
            cropped["sim"]["l2_distances"],
            cropped["real"]["timestamps"],
            cropped["real"]["l2_distances"],
        )

    def _crop_to_common_window(self, kpi_results: dict, common_end_time: float) -> dict:
        """crop every bag's cropped data to the same shared end time, used
        only for the gap calculation, so sim and real are directly
        comparable over an overlapping window"""
        cropped_results = {}
        for role, kpi_result in kpi_results.items():
            timestamps, positions, l2_distances = (
                self._kpi_calculator.crop_to_common_window(
                    kpi_result["timestamps"], kpi_result["positions"], common_end_time
                )
            )
            cropped_results[role] = {
                **kpi_result,
                "timestamps": timestamps,
                "positions": positions,
                "l2_distances": l2_distances,
            }
        return cropped_results
