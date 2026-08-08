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

SCATTER_ALPHA = 0.7
LINE_WIDTH = 2
THIN_LINE_WIDTH = 1
MARKER_SIZE = 8
LINE_ALPHA = 0.8
THIN_LINE_ALPHA = 0.4
GROUP_OFFSET = 0.2


class BatchPlotter:
    """generate plots for batch-evaluated policies across multiple seeds"""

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
        ax.set_ylabel(r"Mean Squared Gap [$m^2$]")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        ax.legend(title="Seeds", bbox_to_anchor=(1.05, 1), loc="upper left")

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved trajectory gap plot to {output_path}")

    def plot_grouped_scatter(
        self,
        data: dict[str, dict[str, dict[int, float]]],
        ylabel: str,
        output_path: str,
    ) -> None:
        """plot metrics with scattered seeds grouped by sim and real per policy and connected by thin lines"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        policies = list(data.keys())
        x_positions = np.arange(len(policies))

        roles = ["sim", "real"]
        colors = {"sim": "#1f77b4", "real": "#ff7f0e"}

        all_seeds = set()
        for policy_data in data.values():
            for role_data in policy_data.values():
                all_seeds.update(role_data.keys())
        sorted_seeds = sorted(list(all_seeds))

        labels_added = set()

        for role in roles:
            for seed in sorted_seeds:
                seed_x = []
                seed_y = []
                for i, policy in enumerate(policies):
                    if seed in data[policy][role]:
                        x_pos = (
                            x_positions[i] - GROUP_OFFSET / 2
                            if role == "sim"
                            else x_positions[i] + GROUP_OFFSET / 2
                        )
                        seed_x.append(x_pos)
                        seed_y.append(data[policy][role][seed])

                if seed_y:
                    ax.plot(
                        seed_x,
                        seed_y,
                        color=colors[role],
                        alpha=THIN_LINE_ALPHA,
                        linewidth=THIN_LINE_WIDTH,
                        zorder=2,
                    )

                    label = role.capitalize() if role not in labels_added else None
                    if label:
                        labels_added.add(role)

                    ax.scatter(
                        seed_x,
                        seed_y,
                        color=colors[role],
                        alpha=SCATTER_ALPHA,
                        label=label,
                        zorder=3,
                        s=50,
                    )

        ax.set_xticks(x_positions)
        ax.set_xticklabels([self._format_policy_name(p) for p in policies])
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        ax.legend(title="Domain", bbox_to_anchor=(1.05, 1), loc="upper left")

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved grouped scatter plot to {output_path}")

    def _format_policy_name(self, raw_name: str) -> str:
        """convert raw directory names to display-friendly labels"""
        return raw_name.replace("_", " ").title()
