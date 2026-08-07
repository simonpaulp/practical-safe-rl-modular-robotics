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
        real_bagfile: tuple[str, str],
        target_tcp_pose: list[float],
    ) -> None:
        self._sim_bagfile = sim_bagfile
        self._real_bagfile = real_bagfile
        self._kpi_calculator = ReachKpiCalculator(target_tcp_pose)
        self._plotter = ReachPlotter()

    def evaluate(self, output_path: str) -> None:
        """run the full sim-vs-real comparison and write the plot to
        output_path, printing a KPI summary table to stdout"""
        kpi_results = self._calculate_kpis_per_bag()
        if not kpi_results:
            print("warning: no data extracted for either bag, nothing to plot")
            return

        common_end_time = max(r["own_end_time"] for r in kpi_results.values())
        plot_results = self._crop_to_common_window(kpi_results, common_end_time)

        self._plotter.plot(plot_results, output_path)

        mean_squared_gap = self._calculate_mean_squared_gap(plot_results)
        self._plotter.print_summary_table(plot_results, mean_squared_gap)

    def _calculate_kpis_per_bag(self) -> dict:
        """read each bag and calculate its KPIs, skipping bags with no data
        for the target topic"""
        kpi_results = {}
        for role, (path, label) in (
            ("sim", self._sim_bagfile),
            ("real", self._real_bagfile),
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

    def _crop_to_common_window(self, kpi_results: dict, common_end_time: float) -> dict:
        """crop every bag's cropped data to the same shared end time, so
        sim and real are directly comparable in the plot and gap calculation"""
        plot_results = {}
        for role, kpi_result in kpi_results.items():
            timestamps, positions, l2_distances = (
                self._kpi_calculator.crop_to_common_window(
                    kpi_result["timestamps"], kpi_result["positions"], common_end_time
                )
            )
            plot_results[role] = {
                **kpi_result,
                "timestamps": timestamps,
                "positions": positions,
                "l2_distances": l2_distances,
            }
        return plot_results

    def _calculate_mean_squared_gap(self, plot_results: dict) -> float | None:
        """calculate the mean squared gap between sim and real, if both are
        present"""
        if "sim" not in plot_results or "real" not in plot_results:
            return None
        return self._kpi_calculator.calculate_mean_squared_gap(
            plot_results["sim"]["timestamps"],
            plot_results["sim"]["l2_distances"],
            plot_results["real"]["timestamps"],
            plot_results["real"]["l2_distances"],
        )
