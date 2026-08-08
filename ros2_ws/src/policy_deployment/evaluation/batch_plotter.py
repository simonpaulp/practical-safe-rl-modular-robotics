import matplotlib.pyplot as plt
import numpy as np

from config import apply_plot_style, format_policy_name, get_seed_marker

apply_plot_style()

SCATTER_ALPHA = 0.8
LINE_WIDTH = 1
MARKER_SIZE = 8
LINE_ALPHA = 0.4
GROUP_OFFSET = 0.0
LEGEND_HANDLE_TEXT_PAD = 0.0

ROLE_DISPLAY_NAMES = {"sim": "simulation", "real": "robot"}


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
                    linewidth=LINE_WIDTH,
                    alpha=LINE_ALPHA,
                    zorder=2,
                )

                ax.scatter(
                    seed_positions,
                    seed_values,
                    marker=get_seed_marker(seed),
                    s=MARKER_SIZE**2,
                    alpha=SCATTER_ALPHA,
                    zorder=3,
                    label=f"{seed}",
                )

        ax.set_xticks(positions)
        ax.set_xticklabels([format_policy_name(p) for p in policies])
        ax.set_ylabel(r"$C_{\mathrm{gap}}$ [$m^2$]")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        legend = ax.legend(
            title="Seeds",
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            handletextpad=LEGEND_HANDLE_TEXT_PAD,
        )

        fig.savefig(
            output_path, dpi=300, bbox_inches="tight", bbox_extra_artists=(legend,)
        )
        plt.close(fig)
        print(f"saved trajectory gap plot to {output_path}")

    def plot_grouped_scatter(
        self,
        data: dict[str, dict[str, dict[int, float]]],
        ylabel: str,
        output_path: str,
        y_limits: tuple[float, float] | None = None,
    ) -> None:
        """plot metrics with scattered seeds grouped by sim and real per policy and connected by thin lines;
        seed identity is encoded by marker shape, sim/real by color. If
        `y_limits` is given, the y-axis is fixed to it instead of being
        auto-scaled, so multiple plots can share the same y-axis"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        policies = list(data.keys())
        x_positions = np.arange(len(policies))

        roles = ["real", "sim"]
        colors = {"real": "#1f77b4", "sim": "#ff7f0e"}

        all_seeds = set()
        for policy_data in data.values():
            for role_data in policy_data.values():
                all_seeds.update(role_data.keys())
        sorted_seeds = sorted(list(all_seeds))

        role_legend_handles = []
        seed_legend_handles = []

        for role in roles:
            role_added_to_legend = False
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

                if not seed_y:
                    continue

                ax.plot(
                    seed_x,
                    seed_y,
                    color=colors[role],
                    alpha=LINE_ALPHA,
                    linewidth=LINE_WIDTH,
                    zorder=2,
                )

                ax.scatter(
                    seed_x,
                    seed_y,
                    color=colors[role],
                    marker=get_seed_marker(seed),
                    alpha=SCATTER_ALPHA,
                    zorder=3,
                    s=50,
                )

                if not role_added_to_legend:
                    role_legend_handles.append(
                        plt.Line2D(
                            [0],
                            [0],
                            color=colors[role],
                            marker="o",
                            linestyle="",
                            label=ROLE_DISPLAY_NAMES[role],
                        )
                    )
                    role_added_to_legend = True

        for seed in sorted_seeds:
            seed_legend_handles.append(
                plt.Line2D(
                    [0],
                    [0],
                    color="gray",
                    marker=get_seed_marker(seed),
                    linestyle="",
                    label=f"{seed}",
                )
            )

        ax.set_xticks(x_positions)
        ax.set_xticklabels([format_policy_name(p) for p in policies])
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)
        if y_limits is not None:
            ax.set_ylim(*y_limits)

        domain_legend = ax.legend(
            handles=role_legend_handles,
            title="Domain",
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            handletextpad=LEGEND_HANDLE_TEXT_PAD,
        )
        ax.add_artist(domain_legend)
        seed_legend = ax.legend(
            handles=seed_legend_handles,
            title="Seeds",
            bbox_to_anchor=(1.05, 0.6),
            loc="upper left",
            handletextpad=LEGEND_HANDLE_TEXT_PAD,
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            bbox_extra_artists=(domain_legend, seed_legend),
        )
        plt.close(fig)
        print(f"saved grouped scatter plot to {output_path}")
