import matplotlib.pyplot as plt
import numpy as np

from config import apply_plot_style, format_policy_name, get_seed_color, get_seed_marker

apply_plot_style()

SCATTER_ALPHA = 0.8
LINE_WIDTH = 1.5
DUMBBELL_LINE_WIDTH = 1
MARKER_SIZE = 8
LINE_ALPHA = 0.4
LEGEND_HANDLE_TEXT_PAD = 0.2
BAR_ALPHA = 0.85
BAR_EDGE_COLOR = "black"
BAR_EDGE_WIDTH = 0.6

# total horizontal width, centered on each policy's tick, that the seed
# slots are spread across, so dumbbells (or bars) at the same policy don't overlap
SLOT_CLUSTER_WIDTH = 0.15

# fraction of SLOT_CLUSTER_WIDTH's per-seed slot spacing used as each bar's
# width, leaving a visible gap between adjacent seed bars within a group
BAR_WIDTH_FRACTION = 0.8

ROLE_DISPLAY_NAMES = {"sim": "simulation", "real": "robot"}
ROLE_COLORS = {"real": "#1f77b4", "sim": "#ff7f0e"}

# fraction of the combined data range added as padding above/below the
# shared y-limits of the two dumbbell subplots
Y_LIMIT_TOLERANCE_FRACTION = 0.05

# vertical gap (in axes-fraction units, relative to t_c_ax) between the top
# of the domain legend and the top of the seed legend below it, sized to
# clear the domain legend's title + two entries
SEED_LEGEND_Y_GAP = 0.5


class BatchPlotter:
    """generate plots for batch-evaluated policies across multiple seeds"""

    def plot_gap_lines(
        self, policy_gaps: dict[str, dict[int, float]], output_path: str
    ) -> None:
        """plot trajectory gaps as grouped bars, one group per policy (or
        controller-gain variant) and one bar per seed within each group;
        policies/variants are categorical, so bars avoid implying an
        ordinal or linear relationship between them, unlike connecting
        lines would"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        policies = list(policy_gaps.keys())
        group_positions = np.arange(len(policies))

        all_seeds = set()
        for gaps_by_seed in policy_gaps.values():
            all_seeds.update(gaps_by_seed.keys())
        sorted_seeds = sorted(list(all_seeds))

        slot_offsets = self._compute_slot_offsets(len(sorted_seeds))
        bar_width = self._compute_bar_width(len(sorted_seeds))

        for seed, slot_offset in zip(sorted_seeds, slot_offsets):
            bar_positions = []
            bar_values = []
            for i, policy in enumerate(policies):
                if seed in policy_gaps[policy]:
                    bar_positions.append(group_positions[i] + slot_offset)
                    bar_values.append(policy_gaps[policy][seed])

            if bar_values:
                ax.bar(
                    bar_positions,
                    bar_values,
                    width=bar_width,
                    color=get_seed_color(seed),
                    alpha=BAR_ALPHA,
                    edgecolor=BAR_EDGE_COLOR,
                    linewidth=BAR_EDGE_WIDTH,
                    zorder=2,
                    label=f"{seed}",
                )

        ax.set_xticks(group_positions)
        ax.set_xticklabels([format_policy_name(p) for p in policies])
        ax.set_ylabel(r"$C_{\mathrm{gap}}$ [$m^2$]")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)
        ax.set_axisbelow(True)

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
        """plot time-to-goal (t_c) and approach-time (t_B) as two vertically
        stacked dumbbell-plot subplots sharing a policy x-axis; each
        dumbbell connects the sim and real value of a single seed at a
        given policy, so the sim-to-real gap for that seed is visible
        directly as the dumbbell's length. `time_to_goal_data` and
        `approach_time_data` must share the same policy/role/seed keys.
        """
        fig, (t_c_ax, t_b_ax) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        policies = list(time_to_goal_data.keys())

        all_seeds = set()
        for policy_data in time_to_goal_data.values():
            for role_data in policy_data.values():
                all_seeds.update(role_data.keys())
        sorted_seeds = sorted(list(all_seeds))

        role_legend_handles, seed_legend_handles = self._plot_dumbbells(
            t_c_ax, time_to_goal_data, policies, sorted_seeds
        )
        self._plot_dumbbells(t_b_ax, approach_time_data, policies, sorted_seeds)

        shared_y_limits = self._determine_shared_y_limits(
            time_to_goal_data, approach_time_data
        )
        if shared_y_limits is not None:
            t_c_ax.set_ylim(*shared_y_limits)
            t_b_ax.set_ylim(*shared_y_limits)

        t_c_ax.set_ylabel(r"$t_{\mathrm{c}}$ [s]")
        t_b_ax.set_ylabel(r"$t_{\mathrm{B}}$ [s]")
        t_b_ax.set_xticks(np.arange(len(policies)))
        t_b_ax.set_xticklabels([format_policy_name(p) for p in policies])

        domain_legend = t_c_ax.legend(
            handles=role_legend_handles,
            title="Domain",
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            handletextpad=LEGEND_HANDLE_TEXT_PAD,
        )
        t_c_ax.add_artist(domain_legend)
        seed_legend = t_c_ax.legend(
            handles=seed_legend_handles,
            title="Seeds",
            bbox_to_anchor=(1.05, 1 - SEED_LEGEND_Y_GAP),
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

    def _determine_shared_y_limits(
        self,
        time_to_goal_data: dict[str, dict[str, dict[int, float]]],
        approach_time_data: dict[str, dict[str, dict[int, float]]],
    ) -> tuple[float, float] | None:
        """determine the (min, max) y-limits spanning both timing datasets,
        padded by Y_LIMIT_TOLERANCE_FRACTION of their combined range, so the
        t_c and t_B subplots share the same y-axis scale; returns None if
        neither dataset contains any values"""
        all_values = [
            value
            for dataset in (time_to_goal_data, approach_time_data)
            for policy_data in dataset.values()
            for role_data in policy_data.values()
            for value in role_data.values()
        ]
        if not all_values:
            return None

        lower_bound, upper_bound = min(all_values), max(all_values)
        tolerance = (upper_bound - lower_bound) * Y_LIMIT_TOLERANCE_FRACTION
        return lower_bound - tolerance, upper_bound + tolerance

    def _plot_dumbbells(
        self,
        ax: plt.Axes,
        data: dict[str, dict[str, dict[int, float]]],
        policies: list[str],
        sorted_seeds: list[int],
    ) -> tuple[list[plt.Line2D], list[plt.Line2D]]:
        """draw one dumbbell per (policy, seed) pair onto `ax`, connecting
        the sim and real value with a thin line and marking each end with a
        role-colored, seed-shaped marker; returns the (role, seed) legend
        handles so the caller can build shared legends once"""
        x_positions = np.arange(len(policies))
        slot_offsets = self._compute_slot_offsets(len(sorted_seeds))

        role_legend_handles = [
            plt.Line2D(
                [0],
                [0],
                color=ROLE_COLORS[role],
                marker="o",
                linestyle="",
                label=ROLE_DISPLAY_NAMES[role],
            )
            for role in ("real", "sim")
        ]
        seed_legend_handles = [
            plt.Line2D(
                [0],
                [0],
                color="gray",
                marker=get_seed_marker(seed),
                linestyle="",
                label=f"{seed}",
            )
            for seed in sorted_seeds
        ]

        for seed, slot_offset in zip(sorted_seeds, slot_offsets):
            for i, policy in enumerate(policies):
                if seed not in data[policy]["sim"] or seed not in data[policy]["real"]:
                    continue

                x_pos = x_positions[i] + slot_offset
                sim_value = data[policy]["sim"][seed]
                real_value = data[policy]["real"][seed]

                ax.plot(
                    [x_pos, x_pos],
                    [sim_value, real_value],
                    color="grey",
                    linewidth=DUMBBELL_LINE_WIDTH,
                    alpha=LINE_ALPHA,
                    zorder=1,
                )
                ax.scatter(
                    [x_pos, x_pos],
                    [sim_value, real_value],
                    color=[ROLE_COLORS["sim"], ROLE_COLORS["real"]],
                    marker=get_seed_marker(seed),
                    alpha=SCATTER_ALPHA,
                    zorder=2,
                    s=50,
                )

        ax.set_xticks(x_positions)
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        return role_legend_handles, seed_legend_handles

    def _compute_slot_offsets(self, slot_count: int) -> list[float]:
        """return `slot_count` evenly spaced x-offsets centered on 0 and
        spread across SLOT_CLUSTER_WIDTH, one per seed, so every seed's
        dumbbell or bar gets its own x position within a policy's cluster
        and none of them overlap"""
        if slot_count == 1:
            return [0.0]
        return list(
            np.linspace(-SLOT_CLUSTER_WIDTH / 2, SLOT_CLUSTER_WIDTH / 2, slot_count)
        )

    def _compute_bar_width(self, slot_count: int) -> float:
        """return the bar width for a group of `slot_count` seed bars, sized
        as a fraction of the spacing between adjacent seed slots so bars
        within a group have a visible gap between them"""
        if slot_count == 1:
            return SLOT_CLUSTER_WIDTH * BAR_WIDTH_FRACTION
        slot_spacing = SLOT_CLUSTER_WIDTH / (slot_count - 1)
        return slot_spacing * BAR_WIDTH_FRACTION
