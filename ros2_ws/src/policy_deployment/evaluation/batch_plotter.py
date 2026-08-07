import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 24,
    }
)

JITTER_STD_DEV = 0.01
SCATTER_ALPHA = 0.7


class BatchPlotter:
    """generates plots for batch-evaluated policies across multiple seeds"""

    def plot_gap_boxplot(
        self, policy_gaps: dict[str, list[float]], output_path: str
    ) -> None:
        """plot a box plot of the trajectory gaps with individual seeds overlaid as scatter points"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        policies = list(policy_gaps.keys())
        data = [policy_gaps[p] for p in policies]
        positions = np.arange(len(policies))

        for i, values in enumerate(data):
            jitter = np.random.normal(0, JITTER_STD_DEV, size=len(values))
            ax.scatter(
                positions[i] + jitter,
                values,
                color="black",
                zorder=3,
                alpha=SCATTER_ALPHA,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([self._format_policy_name(p) for p in policies])
        ax.set_ylabel(r"Mean Squared Gap [$m^2$]")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved trajectory gap plot to {output_path}")

    def _format_policy_name(self, raw_name: str) -> str:
        """convert raw directory names to display-friendly labels"""
        return raw_name.replace("_", " ").title()
