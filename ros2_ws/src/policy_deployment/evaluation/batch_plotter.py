import matplotlib.pyplot as plt
import numpy as np

from config import apply_plot_style, format_policy_name, get_seed_marker

apply_plot_style()

SCATTER_ALPHA = 0.8
LINE_WIDTH = 1.5
MARKER_SIZE = 8
LINE_ALPHA = 0.4
LEGEND_HANDLE_TEXT_PAD = 0.0

# horizontal half-width of the whisker cap marking t_B, in x-axis units
WHISKER_CAP_HALF_WIDTH = 0.04
WHISKER_LINE_WIDTH = 1

# total horizontal width, centered on each policy's tick, that the
# (role, seed) slots are spread across, so scatter/whisker pairs at the same
# policy don't overlap
SLOT_CLUSTER_WIDTH = 0.3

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

    def plot_combined_time_metrics(
        self,
        time_to_goal_data: dict[str, dict[str, dict[int, float]]],
        approach_time_data: dict[str, dict[str, dict[int, float]]],
        output_path: str,
    ) -> None:
        """plot time-to-goal (t_c) as the backbone scatter, grouped and
        connected by policy and seed exactly like the former grouped
        scatter plot; below every t_c marker, draw a thin whisker line down
        to the matching approach-time (t_B) value, capped with a short
        horizontal tick, so t_B is visualized as a boxplot-style lower
        whisker rather than as its own scatter series. `time_to_goal_data`
        and `approach_time_data` must share the same policy/role/seed keys.
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        policies = list(time_to_goal_data.keys())
        x_positions = np.arange(len(policies))

        roles = ["real", "sim"]
        colors = {"real": "#1f77b4", "sim": "#ff7f0e"}

        all_seeds = set()
        for policy_data in time_to_goal_data.values():
            for role_data in policy_data.values():
                all_seeds.update(role_data.keys())
        sorted_seeds = sorted(list(all_seeds))

        slots = [(role, seed) for role in roles for seed in sorted_seeds]
        slot_offsets = self._compute_slot_offsets(len(slots))

        role_legend_handles = []
        seed_legend_handles = []

        for role in roles:
            role_added_to_legend = False
            for seed in sorted_seeds:
                slot_offset = slot_offsets[slots.index((role, seed))]
                seed_x = []
                seed_y = []
                for i, policy in enumerate(policies):
                    if seed in time_to_goal_data[policy][role]:
                        x_pos = x_positions[i] + slot_offset
                        seed_x.append(x_pos)
                        seed_y.append(time_to_goal_data[policy][role][seed])
                        self._draw_whisker_to_approach_time(
                            ax,
                            x_pos,
                            time_to_goal_data[policy][role][seed],
                            approach_time_data[policy][role][seed],
                            colors[role],
                        )

                if not seed_y:
                    continue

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
        ax.set_ylabel(r"$t_{\mathrm{c}}$ [s] (whisker to $t_{\mathrm{B}}$)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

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
        print(f"saved combined time metrics plot to {output_path}")

    def _compute_slot_offsets(self, slot_count: int) -> list[float]:
        """return `slot_count` evenly spaced x-offsets centered on 0 and
        spread across SLOT_CLUSTER_WIDTH, one per (role, seed) combination,
        so every combination gets its own x position within a policy's
        cluster and none of them overlap"""
        if slot_count == 1:
            return [0.0]
        return list(
            np.linspace(-SLOT_CLUSTER_WIDTH / 2, SLOT_CLUSTER_WIDTH / 2, slot_count)
        )

    def _draw_whisker_to_approach_time(
        self,
        ax: plt.Axes,
        x_pos: float,
        t_c_value: float,
        t_b_value: float,
        color: str,
    ) -> None:
        """draw a thin vertical line from (x_pos, t_c_value) down to
        (x_pos, t_b_value), capped with a short horizontal tick at
        t_b_value, mimicking the lower whisker of a boxplot. `x_pos` is the
        same x position as the t_c marker it belongs to, so the pairing
        between a scatter marker and its whisker stays unambiguous"""
        ax.plot(
            [x_pos, x_pos],
            [t_c_value, t_b_value],
            color="grey",
            linewidth=WHISKER_LINE_WIDTH,
            alpha=LINE_ALPHA,
            zorder=1,
        )
        ax.plot(
            [x_pos - WHISKER_CAP_HALF_WIDTH, x_pos + WHISKER_CAP_HALF_WIDTH],
            [t_b_value, t_b_value],
            color="grey",
            linewidth=WHISKER_LINE_WIDTH,
            alpha=LINE_ALPHA,
            zorder=1,
        )
