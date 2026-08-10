import matplotlib.pyplot as plt
from prettytable import PrettyTable

from config import apply_plot_style

apply_plot_style()


class ReachPlotter:
    """Plots L2-distance-to-target curves for one or more labeled runs and
    prints a summary table of their KPIs."""

    def plot(
        self, results: dict, output_path: str, x_limit: float | None = None
    ) -> None:
        """Plot the L2 distance to target over time for each entry in
        `results` and save the figure to `output_path`. Each value in
        `results` must contain "label", "timestamps" and "l2_distances".
        If `x_limit` is given, the x-axis is fixed to [0, x_limit] instead
        of the plot's own end time, so multiple plots can share a scale.
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))

        own_end_time = max(r["timestamps"][-1] for r in results.values())
        for result in results.values():
            ax.plot(
                result["timestamps"],
                result["l2_distances"],
                label=result["label"],
                linewidth=2,
            )

        ax.set_xlim(0, x_limit if x_limit is not None else own_end_time)
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"distance [m]", labelpad=15)
        ax.tick_params(axis="both")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved plot to {output_path}")

    def print_summary_table(
        self, results: dict, mean_squared_gap: float | None = None
    ) -> None:
        """Print a table of time to goal, approach time, and (once) the
        mean squared gap between runs, if provided. Each value in `results`
        must contain "label", "time_to_goal" and "approach_time".
        """
        table = PrettyTable()
        table.field_names = [
            "Bag",
            "Time to Goal [s]",
            "Time to Goal Region [s]",
            "Mean Squared Gap [m^2]",
        ]
        gap_printed = False
        for result in results.values():
            if not gap_printed and mean_squared_gap is not None:
                gap_str = f"{mean_squared_gap:.6f}"
                gap_printed = True
            else:
                gap_str = ""
            table.add_row(
                [
                    result["label"],
                    f"{result['time_to_goal']:.3f}",
                    f"{result['approach_time']:.3f}",
                    gap_str,
                ]
            )
        print(table)
