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

LINE_WIDTH = 2
MARKER_SIZE = 8
LINE_ALPHA = 0.8


class BatchPlotter:
    """generates plots for batch-evaluated policies across multiple seeds"""

    def plot_gap_lines(
        self, policy_gaps: dict[str, dict[int, float]], output_path: str
    ) -> None:
        """plot trajectory gaps connecting individual seeds across policies with lines"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        policies = list(policy_gaps.keys())
        positions = np.arange(len(policies))

        all_seeds = set()
        for gaps_by_seed in policy_gaps.values():
            all_seeds.update(gaps_by_seed.keys())

        sorted_seeds = sorted(list(all_seeds))

        for seed in sorted_seeds:
            seed_positions = []
            seed_values = []
            for i, policy in enumerate(policies):
                if seed in policy_gaps[policy]:
                    seed_positions.append(positions[i])
                    seed_values.append(policy_gaps[policy][seed])

            if seed_values:
                ax.plot(
                    seed_positions,
                    seed_values,
                    marker="o",
                    linewidth=LINE_WIDTH,
                    markersize=MARKER_SIZE,
                    alpha=LINE_ALPHA,
                    label=f"Seed {seed}",
                )

        ax.set_xticks(positions)
        ax.set_xticklabels([self._format_policy_name(p) for p in policies])
        ax.set_ylabel("Mean Squared Gap [m²]")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        ax.legend(title="Seeds", bbox_to_anchor=(1.05, 1), loc="upper left")

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved trajectory gap plot to {output_path}")

    def _format_policy_name(self, raw_name: str) -> str:
        """convert raw directory names to display-friendly labels"""
        return raw_name.replace("_", " ").title()
